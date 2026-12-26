"""Binary classification metrics, threshold selection, calibration and event coverage."""

from __future__ import annotations

from itertools import combinations
from math import comb

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    log_loss,
    roc_auc_score,
)

QUARTERS = {1: "Q1 (Jan–Mar)", 2: "Q2 (Apr–Jun)", 3: "Q3 (Jul–Sep)", 4: "Q4 (Oct–Dec)"}
QUARTER_ORDER = (1, 2, 3, 4)
ACTIVITY_GROUPS = ("Quiet prior 24 h", "Active prior 24 h")
EVENT_HORIZON = pd.Timedelta(hours=24)
HOUR = pd.Timedelta(hours=1)


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 5) -> float:
    """Equal-width-binned expected calibration error."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for low, high in zip(edges[:-1], edges[1:], strict=True):
        if high == 1.0:
            mask = (y_prob >= low) & (y_prob <= high)
        else:
            mask = (y_prob >= low) & (y_prob < high)
        if not mask.any():
            continue
        ece += mask.sum() / n * abs(y_true[mask].mean() - y_prob[mask].mean())
    return float(ece)


def calibration_table(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> list[dict]:
    """Per-bin counts and mean predicted/observed frequencies for a reliability plot."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows: list[dict] = []
    for low, high in zip(edges[:-1], edges[1:], strict=True):
        if high == 1.0:
            mask = (y_prob >= low) & (y_prob <= high)
        else:
            mask = (y_prob >= low) & (y_prob < high)
        if not mask.any():
            continue
        rows.append(
            {
                "low": round(float(low), 2),
                "high": round(float(high), 2),
                "count": int(mask.sum()),
                "mean_predicted": float(y_prob[mask].mean()),
                "observed_positive_rate": float(y_true[mask].mean()),
            }
        )
    return rows


def threshold_grid(scores: np.ndarray) -> np.ndarray:
    """Candidate thresholds including below-min (all positive) and above-max (all negative)."""
    scores = np.asarray(scores, dtype=float)
    unique = np.unique(scores)
    if len(unique) == 1:
        return np.array([unique[0] + 1.0, unique[0] - 1.0])
    mids = (unique[:-1] + unique[1:]) / 2.0
    return np.concatenate([[unique[0] - 1e-9], mids, [unique[-1] + 1e-9]])


def select_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Pick the threshold that maximises validation balanced accuracy.

    Ties are broken by higher F1, then by the median of the thresholds that
    achieve the winning (balanced accuracy, F1) pair, which places the cut near
    the middle of a separating gap instead of on its edge. The candidate grid is
    identical to :func:`threshold_grid`; the sweep below evaluates every cut in
    O(n log n) instead of O(n^2).
    """
    y = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    n = len(y)
    positives = int(y.sum())
    negatives = n - positives
    unique, inverse = np.unique(scores, return_inverse=True)
    k = len(unique)
    pos_per_value = np.bincount(inverse, weights=y, minlength=k).astype(np.float64)
    neg_per_value = np.bincount(inverse, weights=1 - y, minlength=k).astype(np.float64)
    # Candidate j predicts positive for unique indices >= j (j = 0..k).
    tp = np.concatenate([np.cumsum(pos_per_value[::-1])[::-1], [0.0]])
    fp = np.concatenate([np.cumsum(neg_per_value[::-1])[::-1], [0.0]])
    fn = positives - tp
    tn = negatives - fp
    recall = np.divide(tp, positives, out=np.zeros_like(tp), where=positives > 0)
    specificity = np.divide(tn, negatives, out=np.zeros_like(tn), where=negatives > 0)
    balanced = 0.5 * (recall + specificity)
    denom_f1 = 2.0 * tp + fp + fn
    f1 = np.divide(2.0 * tp, denom_f1, out=np.zeros_like(tp), where=denom_f1 > 0)
    if k == 1:
        thresholds = np.array([unique[0] - 1.0, unique[0] + 1.0])
    else:
        mids = (unique[:-1] + unique[1:]) / 2.0
        thresholds = np.concatenate([[unique[0] - 1e-9], mids, [unique[-1] + 1e-9]])
    best_bal = float(balanced.max())
    candidates = balanced >= best_bal - 1e-12
    best_f1 = float(f1[candidates].max())
    winners = thresholds[candidates & (f1 >= best_f1 - 1e-12)]
    return float(np.median(winners))


def _safe_auc(metric, y_true: np.ndarray, scores: np.ndarray) -> float | None:
    if len(np.unique(y_true)) < 2:
        return None
    return float(metric(y_true, scores))


def permutation_auc_p_value(
    y_true: np.ndarray,
    scores: np.ndarray,
    *,
    n_resamples: int = 2000,
    seed: int = 42,
    exact_limit: int = 5000,
) -> float | None:
    """One-sided permutation test of ROC-AUC against random label assignment.

    Uses exact enumeration of every label assignment when the number of
    combinations is small enough, otherwise a fixed-seed Monte Carlo sample.
    Returns ``(1 + #{null >= observed}) / (1 + B)``; ``None`` if only one class is
    present or the observed AUC is undefined.
    """
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    n = len(y_true)
    n_pos = int(y_true.sum())
    if n == 0 or n_pos in (0, n):
        return None
    observed = float(roc_auc_score(y_true, scores))
    total = comb(n, n_pos)
    tolerance = 1e-12
    if total <= exact_limit:
        count = 0
        null_labels = np.zeros(n, dtype=int)
        for positive in combinations(range(n), n_pos):
            null_labels[list(positive)] = 1
            if float(roc_auc_score(null_labels, scores)) >= observed - tolerance:
                count += 1
            null_labels[list(positive)] = 0
        return float(count / total)
    rng = np.random.default_rng(seed)
    # A null permutation keeps the positive count P fixed, so the AUC of a
    # permuted label vector is a function of the sum of P ranks drawn without
    # replacement: AUC = (sum_ranks - P(P+1)/2) / (P * N). This is exactly
    # roc_auc_score on the permuted labels (average ranks resolve ties) and is
    # orders of magnitude faster than re-sorting 8,000 scores 2,000 times.
    ranks = rankdata(scores, method="average")
    n_neg = n - n_pos
    offset = n_pos * (n_pos + 1) / 2.0
    count = 0
    for _ in range(n_resamples):
        draw = rng.choice(n, size=n_pos, replace=False)
        null_auc = (float(ranks[draw].sum()) - offset) / (n_pos * n_neg)
        if null_auc >= observed - tolerance:
            count += 1
    return float((1 + count) / (1 + n_resamples))


def binary_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    *,
    probabilities: bool = True,
) -> dict:
    """Discrimination, thresholded and (optionally) calibration metrics.

    ``scores`` may be uncalibrated statistics (``probabilities=False``), in
    which case Brier score, log loss and ECE are ``None``.
    """
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y_true, pred, labels=[0, 1]).ravel())
    result: dict = {
        "n": int(len(y_true)),
        "positives": int((y_true == 1).sum()),
        "negatives": int((y_true == 0).sum()),
        "positive_rate": float(y_true.mean()) if len(y_true) else 0.0,
        "threshold": float(threshold),
        "roc_auc": _safe_auc(roc_auc_score, y_true, scores),
        "pr_auc": _safe_auc(average_precision_score, y_true, scores),
        "accuracy": float((pred == y_true).mean()),
        "precision": float(tp / (tp + fp)) if (tp + fp) else 0.0,
        "recall": float(tp / (tp + fn)) if (tp + fn) else 0.0,
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "f1": float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0,
        "balanced_accuracy": float(0.5 * (tp / (tp + fn) + tn / (tn + fp)))
        if (tp + fn) and (tn + fp)
        else 0.5,
        "alert_rate": float(pred.mean()) if len(pred) else 0.0,
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "roc_auc_permutation_p": permutation_auc_p_value(y_true, scores),
        "brier": None,
        "log_loss": None,
        "ece": None,
    }
    if probabilities:
        clipped = np.clip(scores, 1e-6, 1 - 1e-6)
        result["brier"] = float(brier_score_loss(y_true, clipped))
        result["log_loss"] = float(log_loss(y_true, clipped, labels=[0, 1]))
        result["ece"] = expected_calibration_error(y_true, clipped, n_bins=10)
    return result


def _group_summary(y: np.ndarray, pred: np.ndarray, scores: np.ndarray) -> dict:
    n = int(len(y))
    pos = int(y.sum())
    neg = n - pos
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    return {
        "n": n,
        "positives": pos,
        "positive_rate": float(pos / n) if n else None,
        "alert_rate": float(pred.mean()) if n else None,
        "recall": float(tp / pos) if pos else None,
        "false_positive_rate": float(fp / neg) if neg else None,
        "precision": float(tp / (tp + fp)) if (tp + fp) else None,
        "mean_score": float(scores.mean()) if n else None,
    }


def solar_subgroups(
    times: pd.DatetimeIndex,
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    prior_m_minutes: np.ndarray,
) -> dict:
    """Error rates by calendar quarter and by prior-24 h M-class activity."""
    y = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    pred = (scores >= threshold).astype(int)
    prior_active = np.asarray(prior_m_minutes, dtype=float) > 0
    quarters = []
    for quarter in QUARTER_ORDER:
        mask = pd.DatetimeIndex(times).quarter == quarter
        entry = {"quarter": QUARTERS[quarter]}
        entry.update(_group_summary(y[mask], pred[mask], scores[mask]))
        quarters.append(entry)
    activity = []
    for label, mask in (
        (ACTIVITY_GROUPS[0], ~prior_active),
        (ACTIVITY_GROUPS[1], prior_active),
    ):
        entry = {"group": label}
        entry.update(_group_summary(y[mask], pred[mask], scores[mask]))
        activity.append(entry)
    return {"by_quarter": quarters, "by_prior_activity": activity}


def _alert_runs(
    times: pd.DatetimeIndex, pred: np.ndarray
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Contiguous runs of hourly alerts; a time gap longer than 1 h ends a run."""
    runs: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    start: pd.Timestamp | None = None
    previous: pd.Timestamp | None = None
    for time, flag in zip(times, pred, strict=True):
        if flag == 1:
            if start is None or previous is None or (time - previous) > HOUR:
                if start is not None and previous is not None:
                    runs.append((start, previous))
                start = time
            previous = time
        else:
            if start is not None and previous is not None:
                runs.append((start, previous))
            start = None
            previous = None
    if start is not None and previous is not None:
        runs.append((start, previous))
    return runs


def event_coverage(
    times: pd.DatetimeIndex,
    pred: np.ndarray,
    events: pd.DataFrame,
    split_start: str,
    split_end: str,
    min_window_rows: int = 12,
) -> dict:
    """Episode-level warning coverage for one split.

    An episode (start ``s``) is covered if the model raised at least one alert
    at a decision hour ``t`` with ``s - 24 h <= t < s``. Alert runs that overlap
    no such pre-episode window are counted as false-alarm runs. Episodes whose
    pre-episode window has fewer than ``min_window_rows`` available decision
    hours in this split (e.g. boundary or long data gap) are excluded.
    """
    times = pd.DatetimeIndex(times)
    pred = np.asarray(pred, dtype=int)
    start_ts = pd.Timestamp(split_start)
    end_ts = pd.Timestamp(split_end)
    candidates = events[(events["start_utc"] >= start_ts) & (events["start_utc"] < end_ts)]
    details: list[dict] = []
    excluded = 0
    for row in candidates.itertuples(index=False):
        episode_start = pd.Timestamp(row.start_utc)
        mask = (times >= episode_start - EVENT_HORIZON) & (times < episode_start)
        window_rows = int(mask.sum())
        if window_rows < min_window_rows:
            excluded += 1
            continue
        window_times = times[mask]
        window_pred = pred[mask]
        alert_idx = np.flatnonzero(window_pred == 1)
        covered = bool(len(alert_idx))
        first_alert = window_times[alert_idx[0]] if covered else None
        lead = float((episode_start - first_alert) / HOUR) if covered else None
        details.append(
            {
                "episode_id": str(row.episode_id),
                "start_utc": str(episode_start),
                "peak_class": str(row.peak_class),
                "coarse_class": str(row.coarse_class),
                "covered": covered,
                "lead_hours": round(lead, 2) if lead is not None else None,
                "first_alert_utc": str(first_alert) if first_alert is not None else None,
                "alert_hours_in_window": int(len(alert_idx)),
                "window_hours_available": window_rows,
            }
        )
    runs = _alert_runs(times, pred)
    windows = [
        (pd.Timestamp(row["start_utc"]) - EVENT_HORIZON, pd.Timestamp(row["start_utc"]))
        for row in details
    ]
    true_runs = 0
    for run_start, run_end in runs:
        if any(run_start < w_end and run_end >= w_start for w_start, w_end in windows):
            true_runs += 1
    covered_rows = [row for row in details if row["covered"]]
    leads = [row["lead_hours"] for row in covered_rows if row["lead_hours"] is not None]
    alert_hours = int((pred == 1).sum())
    true_alert_mask = np.zeros(len(times), dtype=bool)
    for w_start, w_end in windows:
        true_alert_mask |= (times >= w_start) & (times < w_end)
    true_alert_hours = int(((pred == 1) & true_alert_mask).sum())
    return {
        "episodes_total": len(details),
        "episodes_excluded_insufficient_window": excluded,
        "episodes_covered": len(covered_rows),
        "coverage_rate": float(len(covered_rows) / len(details)) if details else None,
        "median_lead_hours": float(np.median(leads)) if leads else None,
        "min_lead_hours": float(min(leads)) if leads else None,
        "max_lead_hours": float(max(leads)) if leads else None,
        "alert_runs": len(runs),
        "true_alert_runs": true_runs,
        "false_alert_runs": len(runs) - true_runs,
        "alert_hours": alert_hours,
        "true_alert_hours": true_alert_hours,
        "false_alert_hours": alert_hours - true_alert_hours,
        "episodes": details,
    }
