"""Model ladder for 24-hour M-class flare forecasting.

Four rungs, trained only on 2012–2014 decision hours:
  1. Climatology   - constant training base rate (no training signal).
  2. Persistence   - recent 24 h maximum log10 XRSB flux (no fitted parameters).
  3. HistGradientBoosting on 39 causal features.
  4. A compact 1D CNN on the raw (4 channels x 48 half-hour bins) input window.

The validation year (2015) selects the decision threshold and the CNN stopping
epoch; 2016 is scored once by ``scripts/train_models.py``.
"""

from __future__ import annotations

import copy
import os
import random
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from solarflare.config import CHANNELS, SEED

MODEL_ORDER = ("climatology", "persistence", "hist_gradient_boosting", "cnn_1d")
PERSISTENCE_FEATURE = "max_24h"

HGB_PARAMS: dict = {
    "max_iter": 250,
    "learning_rate": 0.06,
    "max_leaf_nodes": 31,
    "min_samples_leaf": 40,
    "l2_regularization": 1.0,
    "early_stopping": False,
    "random_state": SEED,
}

CNN_DEFAULTS: dict = {
    "in_channels": len(CHANNELS),
    "channels": [32, 64, 64],
    "kernel_sizes": [5, 5, 3],
    "dropout": 0.3,
    "head_hidden": 64,
}

TRAIN_DEFAULTS: dict = {
    "epochs": 40,
    "patience": 8,
    "batch_size": 256,
    "learning_rate": 1e-3,
    "weight_decay": 1e-4,
}


# --------------------------------------------------------------------------- simple rungs
def climatology_scores(n_rows: int, y_train: np.ndarray) -> np.ndarray:
    """Constant training positive rate for every row."""
    rate = float(np.asarray(y_train, dtype=float).mean())
    return np.full(n_rows, rate, dtype=np.float32)


def persistence_scores(features: pd.DataFrame) -> np.ndarray:
    """No-training rung: the recent 24 h maximum log10 flux itself is the score."""
    return features[PERSISTENCE_FEATURE].to_numpy(dtype=np.float32)


def make_hgb() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(**HGB_PARAMS)


def fit_hgb(X_train: pd.DataFrame, y_train: np.ndarray) -> HistGradientBoostingClassifier:
    model = make_hgb()
    model.fit(X_train, np.asarray(y_train, dtype=int))
    return model


def hgb_scores(model: HistGradientBoostingClassifier, X: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(X)[:, 1].astype(np.float32)


# --------------------------------------------------------------------------- 1D CNN
class FlareCNN(nn.Module):
    """Small 1D convolutional network over a 24 h, 4-channel, 48-bin window."""

    def __init__(
        self,
        in_channels: int = 4,
        channels: list[int] | tuple[int, int, int] = (32, 64, 64),
        kernel_sizes: list[int] | tuple[int, int, int] = (5, 5, 3),
        dropout: float = 0.3,
        head_hidden: int = 64,
    ) -> None:
        super().__init__()
        c1, c2, c3 = (int(value) for value in channels)
        k1, k2, k3 = (int(value) for value in kernel_sizes)
        self.config = {
            "in_channels": int(in_channels),
            "channels": [c1, c2, c3],
            "kernel_sizes": [k1, k2, k3],
            "dropout": float(dropout),
            "head_hidden": int(head_hidden),
        }
        self.conv1 = nn.Conv1d(in_channels, c1, kernel_size=k1, padding=k1 // 2)
        self.bn1 = nn.BatchNorm1d(c1)
        self.conv2 = nn.Conv1d(c1, c2, kernel_size=k2, padding=k2 // 2)
        self.bn2 = nn.BatchNorm1d(c2)
        self.conv3 = nn.Conv1d(c2, c3, kernel_size=k3, padding=k3 // 2)
        self.bn3 = nn.BatchNorm1d(c3)
        self.pool = nn.MaxPool1d(2)
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)
        self.drop = nn.Dropout(dropout)
        self.fc1 = nn.Linear(c3 * 2, head_hidden)
        self.fc2 = nn.Linear(head_hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.bn1(self.conv1(x)))
        x = torch.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)
        x = torch.relu(self.bn3(self.conv3(x)))
        pooled = torch.cat([self.avg_pool(x).squeeze(-1), self.max_pool(x).squeeze(-1)], dim=1)
        hidden = torch.relu(self.fc1(self.drop(pooled)))
        return self.fc2(self.drop(hidden)).squeeze(-1)


def count_parameters(model: nn.Module) -> int:
    return int(
        sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    )


def window_channel_stats(windows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel mean and standard deviation over training windows only."""
    array = np.asarray(windows, dtype=np.float32)
    mean = array.mean(axis=(0, 2), dtype=np.float64).astype(np.float32)
    std = array.std(axis=(0, 2), dtype=np.float64).astype(np.float32)
    return mean, std + 1e-6


def normalize_windows(windows: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    array = np.asarray(windows, dtype=np.float32)
    return ((array - mean[None, :, None]) / std[None, :, None]).astype(np.float32)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@dataclass
class CNNTrainResult:
    model: FlareCNN
    history: pd.DataFrame
    best_epoch: int
    epochs_run: int
    window_mean: np.ndarray
    window_std: np.ndarray
    parameters: int
    train_seconds: float = 0.0
    config: dict = field(default_factory=dict)


@torch.no_grad()
def predict_cnn(
    model: FlareCNN,
    windows: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    batch_size: int = 2048,
) -> np.ndarray:
    """Probability of an M1.0+ flare in the next 24 h for each window."""
    model.eval()
    normalized = normalize_windows(windows, mean, std)
    outputs: list[np.ndarray] = []
    for start in range(0, len(normalized), batch_size):
        batch = torch.from_numpy(normalized[start : start + batch_size])
        logits = model(batch)
        outputs.append(torch.sigmoid(logits).cpu().numpy().astype(np.float32))
    if not outputs:
        return np.zeros((0,), dtype=np.float32)
    return np.concatenate(outputs)


def train_cnn(
    windows_train: np.ndarray,
    y_train: np.ndarray,
    windows_val: np.ndarray,
    y_val: np.ndarray,
    *,
    seed: int = SEED,
    epochs: int = TRAIN_DEFAULTS["epochs"],
    patience: int = TRAIN_DEFAULTS["patience"],
    batch_size: int = TRAIN_DEFAULTS["batch_size"],
    learning_rate: float = TRAIN_DEFAULTS["learning_rate"],
    weight_decay: float = TRAIN_DEFAULTS["weight_decay"],
    model_config: dict | None = None,
    max_epochs: int | None = None,
) -> CNNTrainResult:
    """Train the 1D CNN with early stopping on validation ROC-AUC (higher is better)."""
    _seed_everything(seed)
    threads = max(1, min(8, os.cpu_count() or 1))
    torch.set_num_threads(threads)
    config = dict(CNN_DEFAULTS if model_config is None else model_config)
    mean, std = window_channel_stats(windows_train)
    x_train = torch.from_numpy(normalize_windows(windows_train, mean, std))
    y_train_t = torch.from_numpy(np.asarray(y_train, dtype=np.float32))
    model = FlareCNN(**config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()
    generator = torch.Generator().manual_seed(seed)
    dataset = torch.utils.data.TensorDataset(x_train, y_train_t)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=True, generator=generator, num_workers=0
    )
    limit = int(epochs if max_epochs is None else min(epochs, max_epochs))
    history_rows: list[dict] = []
    best_auc = -np.inf
    best_epoch = 0
    best_state: dict | None = None
    bad_epochs = 0
    started = time.perf_counter()
    for epoch in range(1, limit + 1):
        model.train()
        total_loss = 0.0
        seen = 0
        for xb, yb in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(xb)
            seen += len(xb)
        train_loss = total_loss / max(seen, 1)
        val_prob = predict_cnn(model, windows_val, mean, std)
        val_auc = float(roc_auc_score(y_val, val_prob))
        val_loss = float(
            -np.mean(
                y_val * np.log(np.clip(val_prob, 1e-6, 1.0))
                + (1 - y_val) * np.log(np.clip(1 - val_prob, 1e-6, 1.0))
            )
        )
        improved = val_auc > best_auc + 1e-9
        if improved:
            best_auc = val_auc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
        history_rows.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_roc_auc": val_auc,
                "is_best": improved,
            }
        )
        if bad_epochs >= patience:
            break
    train_seconds = time.perf_counter() - started
    if best_state is not None:
        model.load_state_dict(best_state)
    history = pd.DataFrame(history_rows)
    return CNNTrainResult(
        model=model,
        history=history,
        best_epoch=best_epoch,
        epochs_run=len(history_rows),
        window_mean=mean,
        window_std=std,
        parameters=count_parameters(model),
        train_seconds=float(train_seconds),
        config=config,
    )


def cnn_checkpoint(result: CNNTrainResult, seed: int) -> dict:
    """Serialisable checkpoint for torch.save (weights + normalisation + config)."""
    return {
        "state_dict": result.model.state_dict(),
        "config": result.config,
        "window_mean": torch.as_tensor(result.window_mean, dtype=torch.float32),
        "window_std": torch.as_tensor(result.window_std, dtype=torch.float32),
        "best_epoch": int(result.best_epoch),
        "epochs_run": int(result.epochs_run),
        "seed": int(seed),
    }


def load_cnn_checkpoint(path) -> FlareCNN:
    """Rebuild a FlareCNN from a checkpoint saved by ``torch.save``."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model = FlareCNN(**payload["config"])
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model
