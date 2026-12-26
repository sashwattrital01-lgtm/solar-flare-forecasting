"""Causal 24-hour GOES/XRS feature and window construction.

All features at decision time ``t`` use only 1-minute samples in ``[t - 24 h, t)``.
Windows are 48 half-hour bins (mean and max of log10 flux per channel). Missing
bins are forward-filled from the most recent observed bin only (up to 3 hours)
so no future observation can enter an input.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from solarflare.config import (
    BINS,
    C_THRESHOLD,
    CHANNELS,
    LOG_CEIL,
    LOG_FLOOR,
    M_THRESHOLD,
    MAX_CAUSAL_FILL_BINS,
    WINDOW_HOURS,
    X_THRESHOLD,
)

MINUTE = pd.Timedelta(minutes=1)
BIN = pd.Timedelta(minutes=30)
WINDOW_MINUTES = WINDOW_HOURS * 60

FEATURE_NAMES = [
    "cur_log_flux_5m",
    "log_flux_30m_ago",
    "log_flux_1h_ago",
    "log_flux_3h_ago",
    "log_flux_6h_ago",
    "log_flux_12h_ago",
    "mean_1h",
    "mean_3h",
    "mean_6h",
    "mean_12h",
    "mean_24h",
    "max_1h",
    "max_3h",
    "max_6h",
    "max_24h",
    "min_24h",
    "std_24h",
    "slope_30m_per_h",
    "slope_1h_per_h",
    "slope_3h_per_h",
    "slope_6h_per_h",
    "slope_12h_per_h",
    "decay_from_peak",
    "minutes_ge_C_1h",
    "minutes_ge_C_3h",
    "minutes_ge_C_24h",
    "minutes_ge_M_1h",
    "minutes_ge_M_24h",
    "minutes_ge_X_24h",
    "minutes_since_C",
    "minutes_since_M",
    "hard_current",
    "hard_1h",
    "hard_6h",
    "hard_24h",
    "hard_change_1h_vs_6h",
    "abs_diff_1h",
    "abs_diff_6h",
    "abs_diff_24h",
]


def log_flux(series: pd.Series) -> pd.Series:
    """log10 flux clipped to [1e-9, 1e-2] W/m^2; NaN stays NaN."""
    return np.log10(series).clip(LOG_FLOOR, LOG_CEIL)


def _rolling(series: pd.Series, minutes: int, min_frac: float = 0.8) -> pd.Series:
    min_periods = max(1, int(round(minutes * min_frac)))
    return series.rolling(minutes, min_periods=min_periods)


def _sample(series: pd.Series, index: pd.DatetimeIndex) -> np.ndarray:
    """Sample a rolling series at explicit times as a positional float array."""
    return series.reindex(index).to_numpy(dtype=np.float64)


def future_window_stats(
    flux: pd.Series,
    times: pd.DatetimeIndex,
    window_minutes: int = WINDOW_MINUTES,
    min_coverage: float = 0.90,
) -> tuple[pd.Series, pd.Series]:
    """Max flux in ``[t, t + 24 h)`` and valid-minute fraction for each decision time.

    Reversing the series turns a forward rolling window into a standard trailing
    rolling window, so the value at ``t`` covers ``flux[t : t + window]``.
    """
    reversed_flux = flux[::-1]
    min_periods = int(round(window_minutes * min_coverage))
    future_max = reversed_flux.rolling(window_minutes, min_periods=min_periods).max()[::-1]
    valid = flux.notna().astype(float)
    future_valid = valid[::-1].rolling(window_minutes, min_periods=1).sum()[::-1]
    future_valid = future_valid / window_minutes
    return future_max.reindex(times), future_valid.reindex(times)


def _binned_logs(minute_df: pd.DataFrame) -> pd.DataFrame:
    """Half-hour bin mean/max of log10 XRSB and XRSA with causal forward fill."""
    logb = log_flux(minute_df["xrsb"])
    loga = log_flux(minute_df["xrsa"])
    out = pd.DataFrame(
        {
            "xrsb_mean": logb.resample(BIN).mean(),
            "xrsb_max": logb.resample(BIN).max(),
            "xrsa_mean": loga.resample(BIN).mean(),
            "xrsa_max": loga.resample(BIN).max(),
        }
    )
    counts = {
        "xrsb_mean": logb.resample(BIN).count(),
        "xrsb_max": logb.resample(BIN).count(),
        "xrsa_mean": loga.resample(BIN).count(),
        "xrsa_max": loga.resample(BIN).count(),
    }
    for name in out.columns:
        out.loc[counts[name] == 0, name] = np.nan
    # Causal-only fill: each missing bin copies the previous observed bin.
    out = out.ffill(limit=MAX_CAUSAL_FILL_BINS)
    return out[list(CHANNELS)]


def build_windows(minute_df: pd.DataFrame, times: pd.DatetimeIndex) -> np.ndarray:
    """Build (N, 4, 48) float32 windows for decision times; NaN where incomplete."""
    bins = _binned_logs(minute_df)
    arr = bins.to_numpy(dtype=np.float32)  # (n_bins, 4)
    n_bins = arr.shape[0]
    if n_bins < BINS:
        return np.full((len(times), len(CHANNELS), BINS), np.nan, dtype=np.float32)
    # sliding_view[t, c, k] = arr[t + k, c]; time is the first axis.
    sliding_view = np.lib.stride_tricks.sliding_window_view(arr, BINS, axis=0)
    starts = times - pd.Timedelta(hours=WINDOW_HOURS)
    positions = ((starts - bins.index[0]) // BIN).to_numpy(dtype=np.int64)
    valid = (positions >= 0) & (positions <= n_bins - BINS)
    out = np.full((len(times), len(CHANNELS), BINS), np.nan, dtype=np.float32)
    if valid.any():
        out[valid] = sliding_view[positions[valid]]
    return out


def engineer_features(minute_df: pd.DataFrame, times: pd.DatetimeIndex) -> pd.DataFrame:
    """Compute the 39 causal features at each decision time from 1-min history."""
    xrsb = minute_df["xrsb"]
    xrsa = minute_df["xrsa"]
    logb = log_flux(xrsb)
    loga = log_flux(xrsa)
    idx_last = times - MINUTE  # last input minute is t - 1 min

    mean5 = _rolling(logb, 5, 0.6).mean()
    out: dict[str, pd.Series] = {}
    out["cur_log_flux_5m"] = _sample(mean5, idx_last)
    for name, lag in (
        ("log_flux_30m_ago", 30),
        ("log_flux_1h_ago", 60),
        ("log_flux_3h_ago", 180),
        ("log_flux_6h_ago", 360),
        ("log_flux_12h_ago", 720),
    ):
        out[name] = _sample(mean5, idx_last - pd.Timedelta(minutes=lag))

    cur = out["cur_log_flux_5m"]
    for name, lag_key, hours in (
        ("slope_30m_per_h", "log_flux_30m_ago", 0.5),
        ("slope_1h_per_h", "log_flux_1h_ago", 1.0),
        ("slope_3h_per_h", "log_flux_3h_ago", 3.0),
        ("slope_6h_per_h", "log_flux_6h_ago", 6.0),
        ("slope_12h_per_h", "log_flux_12h_ago", 12.0),
    ):
        out[name] = (cur - out[lag_key]) / hours

    for name, minutes in (
        ("mean_1h", 60),
        ("mean_3h", 180),
        ("mean_6h", 360),
        ("mean_12h", 720),
        ("mean_24h", 1440),
    ):
        out[name] = _sample(_rolling(logb, minutes).mean(), idx_last)
    for name, minutes in (("max_1h", 60), ("max_3h", 180), ("max_6h", 360), ("max_24h", 1440)):
        out[name] = _sample(_rolling(logb, minutes).max(), idx_last)
    out["min_24h"] = _sample(_rolling(logb, 1440).min(), idx_last)
    out["std_24h"] = _sample(_rolling(logb, 1440).std(), idx_last)
    out["decay_from_peak"] = out["max_24h"] - cur

    for name, window_min, series in (
        ("minutes_ge_C_1h", 60, xrsb >= C_THRESHOLD),
        ("minutes_ge_C_3h", 180, xrsb >= C_THRESHOLD),
        ("minutes_ge_C_24h", 1440, xrsb >= C_THRESHOLD),
        ("minutes_ge_M_1h", 60, xrsb >= M_THRESHOLD),
        ("minutes_ge_M_24h", 1440, xrsb >= M_THRESHOLD),
        ("minutes_ge_X_24h", 1440, xrsb >= X_THRESHOLD),
    ):
        rolling = series.astype(float).rolling(window_min, min_periods=1).sum()
        out[name] = _sample(rolling, idx_last)

    minute_index = minute_df.index
    for name, series, threshold in (
        ("minutes_since_C", xrsb, C_THRESHOLD),
        ("minutes_since_M", xrsb, M_THRESHOLD),
    ):
        last_time = pd.Series(
            np.where(series.to_numpy() >= threshold, minute_index.to_numpy(), np.datetime64("NaT")),
            index=minute_index,
        ).ffill()
        elapsed_min = (
            (idx_last.to_numpy() - last_time.reindex(idx_last).to_numpy()) / np.timedelta64(1, "m")
        ).astype(float)
        elapsed_min = np.nan_to_num(elapsed_min, nan=1440.0)
        out[name] = np.clip(elapsed_min, 0.0, 1440.0)

    hard = loga - logb
    hard5 = _rolling(hard, 5, 0.6).mean()
    out["hard_current"] = _sample(hard5, idx_last)
    out["hard_1h"] = _sample(_rolling(hard, 60).mean(), idx_last)
    out["hard_6h"] = _sample(_rolling(hard, 360).mean(), idx_last)
    out["hard_24h"] = _sample(_rolling(hard, 1440).mean(), idx_last)
    out["hard_change_1h_vs_6h"] = out["hard_1h"] - out["hard_6h"]

    abs_diff = logb.diff().abs()
    for name, minutes in (("abs_diff_1h", 60), ("abs_diff_6h", 360), ("abs_diff_24h", 1440)):
        out[name] = _sample(_rolling(abs_diff, minutes - 1).mean(), idx_last)

    # Every entry above is a positional float array aligned to ``times``.
    frame = pd.DataFrame(out, index=times)[FEATURE_NAMES]
    return frame.astype(np.float32)


def flare_class(flux_wm2: float) -> str:
    """NOAA class string from peak 1-8 Angstrom flux in W/m^2."""
    if not np.isfinite(flux_wm2):
        return "NONE"
    if flux_wm2 >= X_THRESHOLD:
        return f"X{flux_wm2 / X_THRESHOLD:.1f}"
    if flux_wm2 >= M_THRESHOLD:
        return f"M{flux_wm2 / M_THRESHOLD:.1f}"
    if flux_wm2 >= C_THRESHOLD:
        return f"C{flux_wm2 / C_THRESHOLD:.1f}"
    return "NONE"


def coarse_class(flux_wm2: float) -> str:
    """Coarse NOAA class letter for a peak flux."""
    if not np.isfinite(flux_wm2):
        return "NONE"
    if flux_wm2 >= X_THRESHOLD:
        return "X"
    if flux_wm2 >= M_THRESHOLD:
        return "M"
    if flux_wm2 >= C_THRESHOLD:
        return "C"
    return "NONE"
