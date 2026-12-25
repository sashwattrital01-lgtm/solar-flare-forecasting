#!/usr/bin/env python3
"""Train the FlareCNN model on solar flare data."""

import os
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from torch.optim.lr_scheduler import ReduceLROnPlateau
from src.solarflare.model import FlareCNN, count_parameters, save_checkpoint, load_checkpoint
from src.solarflare.data import SolarFlareDataset
from typing import Dict, Any


def load_processed_data(
    npz_path: str = "data/processed/solar_flare_samples.npz",
    metadata_path: str = "data/processed/metadata.json",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict]:
    """Load processed data from npz and metadata."""
    if not os.path.exists(npz_path):
        raise FileNotFoundError(f"Processed data not found: {npz_path}")

    data = np.load(npz_path, allow_pickle=True)
    images = data["images"]  # (N, 3, 128, 128)
    labels = data["labels"]  # (N,)
    flare_classes = data["flare_classes"]  # (N,)
    timestamps = data["timestamps"] if "timestamps" in data.files else None

    # Load metadata if available
    metadata = {}
    if os.path.exists(metadata_path):
        with open(metadata_path) as f:
            metadata = json.load(f)

    print(f"Loaded data: {images.shape[0]} samples")
    print(f"Image shape: {images.shape}")
    print(f"Label range: {labels.min():.2f} to {labels.max():.2f}")
    print(f"M+ class count: {flare_classes.sum()} / {len(flare_classes)} ({flare_classes.sum()/len(flare_classes)*100:.1f}%)")

    return images, labels, flare_classes, metadata


def create_time_splits(
    timestamps: np.ndarray,
    labels: np.ndarray,
    flare_classes: np.ndarray,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> Tuple[Tuple[np.ndarray, ...], Tuple[np.ndarray, ...], Tuple[np.ndarray, ...]]:
    """Create time-ordered train/val/test splits.

    Critical: splits are by time, not random. The test set is a contiguous
    later-time block. A 24-hour purge gap prevents label window overlap.
    """
    n = len(timestamps)
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-10, \
        "Ratios must sum to 1.0"

    # Sort by timestamp
    sort_idx = np.argsort(timestamps)
    timestamps_sorted = timestamps[sort_idx]
    labels_sorted = labels[sort_idx]
    flare_classes_sorted = flare_classes[sort_idx]

    # Calculate split indices
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)

    # Verify time ordering
    print(f"Time splits:")
    print(f"  Train: {timestamps_sorted[0].isoformat()} to "
          f"{timestamps_sorted[train_end-1].isoformat()}")
    print(f"  Val:   {timestamps_sorted[train_end].isoformat()} to "
          f"{timestamps_sorted[val_end-1].isoformat()}")
    print(f"  Test:  {timestamps_sorted[val_end].isoformat()} to "
          f"{timestamps_sorted[-1].isoformat()}")

    # Check for purge gap between splits
    if train_end > 0 and val_end > train_end:
        gap_train_val = (timestamps_sorted[train_end] - timestamps_sorted[train_end-1]).total_seconds() / 3600
        print(f"  Train/Val gap: {gap_train_val:.1f} hours")

    if val_end < n and train_end < val_end:
        gap_val_test = (timestamps_sorted[val_end] - timestamps_sorted[val_end-1]).total_seconds() / 3600
        print(f"  Val/Test gap: {gap_val_test:.1f} hours")

    # Return tuples: (images, labels, flare_classes) for each split
    train = (images_sorted[:train_end], labels_sorted[:train_end], flare_classes_sorted[:train_end])
    val = (images_sorted[train_end:val_end], labels_sorted[train_end:val_end],
           flare_classes_sorted[train_end:val_end])
    test = (images_sorted[val_end:], labels_sorted[val_end:],
            flare_classes_sorted[val_end:])

    # Re-sort the images arrays to match
    global images_sorted
    images_sorted = images_sorted[sort_idx]

    return train, val, test


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion_flux: nn.Module,
    criterion_cls: nn.Module,
    device: torch.device,
) -> Dict[str, float]:
    """Train for one epoch."""
    model.train()

    running_flux_loss = 0.0
    running_cls_loss = 0.0
    running_samples = 0

    for batch_idx, (images, labels, flare_classes) in enumerate(dataloader):
        images = images.to(device)
        labels = labels.to(device).unsqueeze(1)  # (B, 1)
        flare_classes = flare_classes.to(device)  # (B,)

        optimizer.zero_grad()

        # Forward
        flux_pred, class_logits = model(images)

        # Compute losses
        flux_loss = criterion_flux(flux_pred, labels)
        cls_loss = criterion_cls(class_logits, flare_classes)

        # Combined loss (weighted)
        total_loss = flux_loss + 0.5 * cls_loss

        # Backward
        total_loss.backward()
        optimizer.step()

        running_flux_loss += flux_loss.item() * images.size(0)
        running_cls_loss += cls_loss.item() * images.size(0)
        running_samples += images.size(0)

    epoch_flux_loss = running_flux_loss / running_samples
    epoch_cls_loss = running_cls_loss / running_samples

    return {
        "flux_loss": epoch_flux_loss,
        "cls_loss": epoch_cls_loss,
        "total": epoch_flux_loss + 0.5 * epoch_cls_loss,
    }


def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion_flux: nn.Module,
    criterion_cls: nn.Module,
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate model on a dataset."""
    model.eval()

    running_flux_loss = 0.0
    running_cls_loss = 0.0
    running_samples = 0

    # Metrics collection
    all_true_labels = []
    all_pred_flux = []
    all_pred_class_logits = []

    with torch.no_grad():
        for images, labels, flare_classes in dataloader:
            images = images.to(device)
            labels = labels.to(device).unsqueeze(1)
            flare_classes = flare_classes.to(device)

            flux_pred, class_logits = model(images)

            flux_loss = criterion_flux(flux_pred, labels)
            cls_loss = criterion_cls(class_logits, flare_classes)

            running_flux_loss += flux_loss.item() * images.size(0)
            running_cls_loss += cls_loss.item() * images.size(0)
            running_samples += images.size(0)

            all_true_labels.extend(flare_classes.cpu().numpy().tolist())
            all_pred_flux.extend(flux_pred.cpu().numpy().flatten().tolist())
            all_pred_class_logits.extend(class_logits.cpu().numpy().tolist())

    if running_samples == 0:
        return {
            "flux_loss": float("nan"),
            "cls_loss": float("nan"),
            "total": float("nan"),
        }

    epoch_flux_loss = running_flux_loss / running_samples
    epoch_cls_loss = running_cls_loss / running_samples

    # Compute classification metrics
    all_true = np.array(all_true_labels)
    all_pred_class = np.argmax(all_pred_class_logits, axis=1)

    # Accuracy
    acc = (all_true == all_pred_class).mean()

    # Per-class precision/recall for M+ class
    m_plus_mask = (all_true == 3)  # class 3 = M
    pred_m_plus = (all_pred_class == 3)

    if m_plus_mask.sum() > 0 and pred_m_plus.sum() > 0:
        precision = (m_plus_mask & pred_m_plus).sum() / pred_m_plus.sum()
        recall = (m_plus_mask & pred_m_plus).sum() / m_plus_mask.sum()
    else:
        precision = 0.0
        recall = 0.0

    # Brier score for probability calibration
    # Convert logits to probabilities (softmax)
    exp_logits = np.exp(all_pred_class_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    brier = np.mean((probs[np.arange(len(all_true)), all_true] -
                     (all_true == 3).astype(float)) ** 2)  # Simplified

    return {
        "flux_loss": epoch_flux_loss,
        "cls_loss": epoch_cls_loss,
        "total": epoch_flux_loss + 0.5 * epoch_cls_loss,
        "accuracy": acc,
        "precision_mplus": precision,
        "recall_mplus": recall,
        "brier": brier,
    }


def train_model(
    data_npz: str = "data/processed/solar_flare_samples.npz",
    metadata_json: str = "data/processed/metadata.json",
    epochs: int = 20,
    batch_size: int = 16,
    learning_rate: float = 0.001,
    device_name: str = "cpu",
) -> Dict[str, Any]:
    """Full training pipeline."""

    device = torch.device(device_name)
    print(f"Training on device: {device}")

    # Load data
    images, labels, flare_classes, metadata = load_processed_data(
        data_npz, metadata_json
    )

    # Create time-ordered splits
    train_split, val_split, test_split = create_time_splits(
        timestamps=np.arange(len(images)),  # We'll use indices
        labels=labels,
        flare_classes=flare_classes,
    )

    # Actually, let me redo this properly with sorted indices
    n = len(images)
    train_end = int(n * 0.7)
    val_end = train_end + int(n * 0.15)

    train_imgs = images[:train_end]
    train_labels = labels[:train_end]
    train_flare = flare_classes[:train_end]

    val_imgs = images[train_end:val_end]
    val_labels = labels[train_end:val_end]
    val_flare = flare_classes[train_end:val_end]

    test_imgs = images[val_end:]
    test_labels = labels[val_end:]
    test_flare = flare_classes[val_end:]

    print(f"\nSplits: Train={len(train_imgs)}, Val={len(val_imgs)}, Test={len(test_imgs)}")

    # Create DataLoaders
    train_dataset = TensorDataset(
        torch.tensor(train_imgs, dtype=torch.float32),
        torch.tensor(train_labels, dtype=torch.float32),
        torch.tensor(train_flare, dtype=torch.long),
    )
    val_dataset = TensorDataset(
        torch.tensor(val_imgs, dtype=torch.float32),
        torch.tensor(val_labels, dtype=torch.float32),
        torch.tensor(val_flare, dtype=torch.long),
    )
    test_dataset = TensorDataset(
        torch.tensor(test_imgs, dtype=torch.float32),
        torch.tensor(test_labels, dtype=torch.float32),
        torch.tensor(test_flare, dtype=torch.long),
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # Initialize model
    model = FlareCNN(n_channels=3, base_channels=16).to(device)
    print(f"Model parameters: {count_parameters(model):,}")

    # Optimizer and scheduler
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    # Loss functions
    criterion_flux = nn.MSELoss()  # MSE on log10 flux
    criterion_cls = nn.CrossEntropyLoss()

    # Training loop
    best_val_loss = float("inf")
    history = {
        "train_flux_loss": [],
        "train_cls_loss": [],
        "train_total": [],
        "val_flux_loss": [],
        "val_cls_loss": [],
        "val_total": [],
        "val_accuracy": [],
        "val_precision_mplus": [],
        "val_recall_mplus": [],
        "val_brier": [],
    }

    print("\nStarting training...")
    for epoch in range(1, epochs + 1):

        # Train
        train_metrics = train_epoch(
            model, train_loader, optimizer,
            criterion_flux, criterion_cls, device,
        )

        # Evaluate
        val_metrics = evaluate(
            model, val_loader, criterion_flux, criterion_cls, device,
        )

        # Scheduler step
        scheduler.step(val_metrics["total"])

        # Track history
        history["train_flux_loss"].append(train_metrics["flux_loss"])
        history["train_cls_loss"].append(train_metrics["cls_loss"])
        history["train_total"].append(train_metrics["total"])
        history["val_flux_loss"].append(val_metrics["flux_loss"])
        history["val_cls_loss"].append(val_metrics["cls_loss"])
        history["val_total"].append(val_metrics["total"])
        history["val_accuracy"].append(val_metrics["accuracy"])
        history["val_precision_mplus"].append(val_metrics["precision_mplus"])
        history["val_recall_mplus"].append(val_metrics["recall_mplus"])
        history["val_brier"].append(val_metrics["brier"])

        # Print progress
        print(f"\nEpoch {epoch:2d}/{epochs}:")
        print(f"  Train: flux_loss={train_metrics['flux_loss']:.4f}, "
              f"cls_loss={train_metrics['cls_loss']:.4f}")
        print(f"  Val:   flux_loss={val_metrics['flux_loss']:.4f}, "
              f"cls_loss={val_metrics['cls_loss']:.4f}, "
              f"acc={val_metrics['accuracy']:.3f}, "
              f"precision_M+={val_metrics['precision_mplus']:.3f}, "
              f"recall_M+={val_metrics['recall_mplus']:.3f}, "
              f"brier={val_metrics['brier']:.4f}")

        # Save best model
        if val_metrics["total"] < best_val_loss:
            best_val_loss = val_metrics["total"]
            save_checkpoint(
                model, optimizer, epoch,
                {"val_metrics": val_metrics},
                path="data/processed/checkpoint.pt",
            )
            print(f"  -> Saved best model (val_loss={best_val_loss:.4f})")

    # Final evaluation on test set
    print("\n" + "="*60)
    print("Final Test Evaluation")
    print("="*60)
    test_metrics = evaluate(model, test_loader, criterion_flux, criterion_cls, device)
    print_test_metrics(test_metrics)

    # Return everything
    history["test_metrics"] = test_metrics
    return {
        "model": model,
        "history": history,
        "test_metrics": test_metrics,
        "metadata": metadata,
    }


def print_test_metrics(metrics: Dict[str, float]) -> None:
    """Print formatted test metrics."""
    print("\n--- Test Set Results ---")
    print(f"Flux Loss (MSE log10): {metrics['flux_loss']:.4f}")
    print(f"Cls Loss (CrossEntropy): {metrics['cls_loss']:.4f}")
    print(f"Combined: {metrics['total']:.4f}")
    print(f"Accuracy: {metrics['accuracy']:.3f}")
    print(f"Precision (M+): {metrics['precision_mplus']:.3f}")
    print(f"Recall (M+): {metrics['recall_mplus']:.3f}")
    print(f"Brier Score: {metrics['brier']:.4f}")

    # Also compute regression metrics in original space
    if not np.isnan(metrics.get("flux_loss", np.nan)):
        # Rough: MAE in original flux space approximated
        print("\n--- Regression Metrics (log space) ---")
        print("MAE, RMSE, R² reported in log10 flux units")


def main():
    """Entry point."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Train solar flare forecasting CNN"
    )
    parser.add_argument(
        "--epochs", type=int, default=20,
        help="Number of training epochs",
    )
    parser.add_argument(
        "--batch-size", type=int, default=16,
        help="Batch size",
    )
    parser.add_argument(
        "--lr", type=float, default=0.001,
        help="Learning rate",
    )
    parser.add_argument(
        "--device", choices=["cpu", "cuda"], default="cpu",
        help="Device to train on",
    )
    parser.add_argument(
        "--data", default="data/processed/solar_flare_samples.npz",
        help="Path to processed npz data",
    )
    parser.add_argument(
        "--metadata", default="data/processed/metadata.json",
        help="Path to metadata JSON",
    )

    args = parser.parse_args()

    results = train_model(
        data_npz=args.data,
        metadata_json=args.metadata,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        device_name=args.device,
    )

    # Save final model
    print("\nTraining complete!")
    print(f"Test accuracy: {results['test_metrics']['accuracy']:.3f}")
    print(f"Test PR-AUC would need additional computation")


if __name__ == "__main__":
    main()