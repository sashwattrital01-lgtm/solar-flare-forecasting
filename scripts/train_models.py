"""Train the four-rung flare-forecast ladder and write committed artifacts.

Run from the project root::

    uv run --locked python scripts/train_models.py

Outputs
-------
models/hist_gradient_boosting.joblib   fitted gradient-boosting model
models/cnn_1d.pt                       CNN weights + train-only normalisation stats
models/thresholds.json                 validation-selected thresholds per rung
reports/predictions.npz                scores for every decision hour
reports/metrics.json                   all validation/test metrics, subgroups, coverage
reports/feature_importance.csv         validation permutation importance (HGB)
reports/cnn_training_history.csv       per-epoch loss and validation ROC-AUC
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.inspection import permutation_importance

from solarflare import metrics as M
from solarflare import models as MD
from solarflare.config import (
    MODELS,
    REPORTS,
    SCORE_UNITS,
    SEED,
    TEST_START,
    VAL_START,
    VERSION,
)
from solarflare.data import SPLIT_CODES, load_processed, to_epoch_seconds

PROBABILITIES = {
    "climatology": True,
    "persistence": False,
    "hist_gradient_boosting": True,
    "cnn_1d": True,
}
LABELS = {
    "climatology": {
        "label": "Climatology base rate",
        "short": "Climatology",
        "description": "Constant training-year M1.0+ rate (train split); no information.",
        "color": "#7f8ba3",
    },
    "persistence": {
        "label": "Persistence · 24 h max flux",
        "short": "Persistence",
        "description": "Recent 24 h maximum log10 XRSB flux; no fitted parameters.",
        "color": "#6aa9ff",
    },
    "hist_gradient_boosting": {
        "label": "39 features + gradient boosting",
        "short": "HGB",
        "description": "Histogram gradient boosting over 39 causal window summary features.",
        "color": "#ffb454",
    },
    "cnn_1d": {
        "label": "24 h window 1D CNN",
        "short": "1D CNN",
        "description": "Three-block 1D CNN on the raw 4-channel, 48-bin input window.",
        "color": "#5fd4ff",
    },
}


def main() -> None:
    started = time.perf_counter()
    REPORTS.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)

    ds = load_processed()
    times = pd.DatetimeIndex(ds["times"])
    features = ds["features"]
    windows = ds["windows"]
    y = ds["y"].astype(int)
    events = ds["events"]
    metadata = ds["metadata"]
    split = ds["split"]

    train_mask = split == "train"
    val_mask = split == "validation"
    test_mask = split == "test"
    print(
        f"rows: train {train_mask.sum()} | validation {val_mask.sum()} | test {test_mask.sum()} "
        f"| positives: {int(y[train_mask].sum())} / {int(y[val_mask].sum())} / {int(y[test_mask].sum())}"
    )

    # ------------------------------------------------------------------ rung 1: climatology
    base_rate = float(y[train_mask].mean())
    scores: dict[str, np.ndarray] = {
        "climatology": MD.climatology_scores(len(y), y[train_mask]),
    }

    # ------------------------------------------------------------------ rung 2: persistence
    scores["persistence"] = MD.persistence_scores(features)

    # ------------------------------------------------------------------ rung 3: HGB
    hgb_started = time.perf_counter()
    hgb = MD.fit_hgb(features.loc[train_mask], y[train_mask])
    hgb_seconds = time.perf_counter() - hgb_started
    scores["hist_gradient_boosting"] = MD.hgb_scores(hgb, features)
    print(
        f"HGB fit {hgb_seconds:.1f} s | iterations {int(hgb.n_iter_)} | "
        f"validation ROC-AUC {M.binary_metrics(y[val_mask], scores['hist_gradient_boosting'][val_mask], 0.5)['roc_auc']:.4f}"
    )

    # ------------------------------------------------------------------ rung 4: 1D CNN
    cnn_result = MD.train_cnn(
        windows[train_mask],
        y[train_mask],
        windows[val_mask],
        y[val_mask],
        seed=SEED,
    )
    scores["cnn_1d"] = MD.predict_cnn(
        cnn_result.model, windows, cnn_result.window_mean, cnn_result.window_std
    )
    print(
        f"CNN trained {cnn_result.epochs_run} epochs in {cnn_result.train_seconds:.1f} s | "
        f"best epoch {cnn_result.best_epoch} | params {cnn_result.parameters} | "
        f"validation ROC-AUC {M.binary_metrics(y[val_mask], scores['cnn_1d'][val_mask], 0.5)['roc_auc']:.4f}"
    )

    # ------------------------------------------------------------------ thresholds on validation
    thresholds: dict[str, float] = {}
    for key in MD.MODEL_ORDER:
        thresholds[key] = M.select_threshold(y[val_mask], scores[key][val_mask])
    thresholds_payload = {
        "rule": (
            "Threshold maximising balanced accuracy on the 2015 validation year; ties by higher "
            "F1, then the median of the winning threshold interval. A constant score selects the "
            "threshold below the constant (all-positive)."
        ),
        "score_units": SCORE_UNITS,
        "climatology_train_positive_rate": base_rate,
        "thresholds": thresholds,
    }
    (MODELS / "thresholds.json").write_text(
        json.dumps(thresholds_payload, indent=2), encoding="utf-8"
    )

    # ------------------------------------------------------------------ metrics per rung
    prior_m_minutes = features["minutes_ge_M_24h"].to_numpy(dtype=float)
    dataset_meta = {
        key: metadata[key]
        for key in (
            "version",
            "source",
            "study_years",
            "decision_cadence",
            "label_definition",
            "input_window",
            "window_spec",
            "feature_count",
            "thresholds_wm2",
            "future_coverage_rule",
            "splits",
            "cleaning",
            "build_drops",
            "summary",
            "events",
        )
    }
    model_metrics: dict[str, dict] = {}
    for key in MD.MODEL_ORDER:
        score = scores[key].astype(float)
        thr = thresholds[key]
        prob = PROBABILITIES[key]
        entry = {
            **LABELS[key],
            "probabilities": prob,
            "score_key": key,
            "threshold": float(thr),
            "validation": M.binary_metrics(y[val_mask], score[val_mask], thr, probabilities=prob),
            "test": M.binary_metrics(y[test_mask], score[test_mask], thr, probabilities=prob),
            "validation_subgroups": M.solar_subgroups(
                times[val_mask], y[val_mask], score[val_mask], thr, prior_m_minutes[val_mask]
            ),
            "test_subgroups": M.solar_subgroups(
                times[test_mask], y[test_mask], score[test_mask], thr, prior_m_minutes[test_mask]
            ),
            "event_coverage": {
                "validation": M.event_coverage(
                    times[val_mask],
                    (score[val_mask] >= thr).astype(int),
                    events,
                    VAL_START,
                    TEST_START,
                ),
                "test": M.event_coverage(
                    times[test_mask],
                    (score[test_mask] >= thr).astype(int),
                    events,
                    TEST_START,
                    "2017-01-01 00:00:00",
                ),
            },
        }
        if prob:
            entry["calibration"] = {
                "bins": 10,
                "validation": M.calibration_table(y[val_mask], score[val_mask], n_bins=10),
                "test": M.calibration_table(y[test_mask], score[test_mask], n_bins=10),
            }
        model_metrics[key] = entry
        cov = entry["event_coverage"]["test"]
        print(
            f"{key:22s} thr {thr:8.4f} | val AUC {entry['validation']['roc_auc']:.3f} "
            f"bal {entry['validation']['balanced_accuracy']:.3f} | "
            f"test AUC {entry['test']['roc_auc']:.3f} PR {entry['test']['pr_auc']:.3f} "
            f"bal {entry['test']['balanced_accuracy']:.3f} F1 {entry['test']['f1']:.3f} "
            f"P {entry['test']['precision']:.3f} R {entry['test']['recall']:.3f} | "
            f"events {cov['episodes_covered']}/{cov['episodes_total']} "
            f"false runs {cov['false_alert_runs']}"
        )

    # ------------------------------------------------------------------ permutation importance
    imp_started = time.perf_counter()
    perm = permutation_importance(
        hgb,
        features.loc[val_mask],
        y[val_mask],
        scoring="roc_auc",
        n_repeats=5,
        random_state=SEED,
        n_jobs=1,
    )
    importance = pd.DataFrame(
        {
            "feature": list(features.columns),
            "importance_mean": perm.importances_mean.astype(float),
            "importance_std": perm.importances_std.astype(float),
        }
    ).sort_values("importance_mean", ascending=False)
    importance.insert(0, "rank", np.arange(1, len(importance) + 1))
    importance.to_csv(REPORTS / "feature_importance.csv", index=False)
    imp_seconds = time.perf_counter() - imp_started
    print(
        f"Permutation importance in {imp_seconds:.1f} s | top: "
        + ", ".join(importance["feature"].head(6))
    )

    # ------------------------------------------------------------------ artifacts
    joblib.dump(hgb, MODELS / "hist_gradient_boosting.joblib")
    torch.save(MD.cnn_checkpoint(cnn_result, SEED), MODELS / "cnn_1d.pt")
    cnn_result.history.to_csv(REPORTS / "cnn_training_history.csv", index=False)

    epoch_seconds = to_epoch_seconds(times)
    np.savez_compressed(
        REPORTS / "predictions.npz",
        times=epoch_seconds,
        split=np.array([SPLIT_CODES[s] for s in split], dtype=np.int8),
        y=y.astype(np.int8),
        climatology=scores["climatology"].astype(np.float32),
        persistence=scores["persistence"].astype(np.float32),
        hist_gradient_boosting=scores["hist_gradient_boosting"].astype(np.float32),
        cnn_1d=scores["cnn_1d"].astype(np.float32),
    )

    total = int(len(y))
    pos_total = int(y.sum())
    prevalence = {
        "overall_positive_rate": float(pos_total / total),
        "train_positive_rate": float(y[train_mask].mean()),
        "validation_positive_rate": float(y[val_mask].mean()),
        "test_positive_rate": float(y[test_mask].mean()),
        "test_events_m1_plus": int(len(events[(events["start_utc"] >= pd.Timestamp(TEST_START))])),
    }
    metrics_payload = {
        "version": VERSION,
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset": dataset_meta,
        "prevalence_shift": prevalence,
        "threshold_rule": thresholds_payload["rule"],
        "model_order": list(MD.MODEL_ORDER),
        "models": model_metrics,
        "hgb_training": {
            "params": MD.HGB_PARAMS,
            "fit_seconds": float(hgb_seconds),
            "iterations": int(hgb.n_iter_),
        },
        "cnn_training": {
            "config": cnn_result.config,
            "parameters": int(cnn_result.parameters),
            "best_epoch": int(cnn_result.best_epoch),
            "epochs_run": int(cnn_result.epochs_run),
            "early_stopping_metric": "validation ROC-AUC (higher is better)",
            "patience": int(MD.TRAIN_DEFAULTS["patience"]),
            "max_epochs": int(MD.TRAIN_DEFAULTS["epochs"]),
            "batch_size": int(MD.TRAIN_DEFAULTS["batch_size"]),
            "learning_rate": float(MD.TRAIN_DEFAULTS["learning_rate"]),
            "weight_decay": float(MD.TRAIN_DEFAULTS["weight_decay"]),
            "window_mean": [float(v) for v in cnn_result.window_mean],
            "window_std": [float(v) for v in cnn_result.window_std],
            "train_seconds": float(cnn_result.train_seconds),
            "seed": SEED,
            "history_file": "reports/cnn_training_history.csv",
            "checkpoint": "models/cnn_1d.pt",
        },
        "permutation_importance": {
            "method": "sklearn.inspection.permutation_importance",
            "model": "hist_gradient_boosting",
            "split": "validation",
            "scoring": "roc_auc",
            "n_repeats": 5,
            "seed": SEED,
            "seconds": float(imp_seconds),
            "file": "reports/feature_importance.csv",
            "top_features": importance.head(10)[
                ["rank", "feature", "importance_mean", "importance_std"]
            ].to_dict(orient="records"),
        },
        "event_coverage_definition": (
            "An M1.0+ episode is covered when at least one hourly alert falls inside the "
            "24 h before its start. Alert runs are contiguous positive hours; runs that overlap "
            "no episode's pre-window are false-alarm runs. Episodes with fewer than 12 available "
            "pre-window decision hours in the split are excluded."
        ),
        "files": {
            "predictions": "reports/predictions.npz",
            "feature_importance": "reports/feature_importance.csv",
            "cnn_history": "reports/cnn_training_history.csv",
            "models": [
                "models/hist_gradient_boosting.joblib",
                "models/cnn_1d.pt",
                "models/thresholds.json",
            ],
        },
    }
    (REPORTS / "metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    print("\nTest event coverage (2016):")
    for key in MD.MODEL_ORDER:
        cov = model_metrics[key]["event_coverage"]["test"]
        lead = (
            f"{cov['median_lead_hours']:.1f} h" if cov["median_lead_hours"] is not None else "n/a"
        )
        print(
            f"  {LABELS[key]['short']:12s} covered {cov['episodes_covered']:2d}/{cov['episodes_total']} "
            f"| median lead {lead:>6s} | alerts {cov['alert_hours']:4d} h | "
            f"true run {cov['true_alert_runs']:2d} / false run {cov['false_alert_runs']:3d}"
        )
    print(f"\nWrote reports and models in {time.perf_counter() - started:.1f} s")


if __name__ == "__main__":
    main()
