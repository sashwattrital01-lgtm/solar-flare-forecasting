"""GOES-15 XRS ingestion, dataset assembly, flare episodes and processed artifacts."""

from __future__ import annotations

import calendar
import hashlib
import json
import urllib.request
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import netCDF4 as nc
import numpy as np
import pandas as pd

from solarflare.config import (
    C_THRESHOLD,
    CHANNELS,
    GOES_BASE_URL,
    GOES_RAW,
    M_THRESHOLD,
    PROCESSED,
    PURGE_HOURS,
    STUDY_END,
    TEST_START,
    VAL_START,
    WINDOW_HOURS,
    X_THRESHOLD,
    YEARS,
)
from solarflare.features import (
    FEATURE_NAMES,
    build_windows,
    coarse_class,
    engineer_features,
    flare_class,
    future_window_stats,
)

SPLIT_CODES = {"train": 0, "validation": 1, "test": 2}
SPLIT_NAMES = {v: k for k, v in SPLIT_CODES.items()}
MINUTE = pd.Timedelta(minutes=1)
EVENT_MERGE_GAP = pd.Timedelta(hours=6)


# --------------------------------------------------------------------------- download
def goes_filename(year: int, month: int) -> str:
    last = calendar.monthrange(year, month)[1]
    return f"g15_xrs_1m_{year:04d}{month:02d}01_{year:04d}{month:02d}{last:02d}.nc"


def goes_url(year: int, month: int) -> str:
    return f"{GOES_BASE_URL}/{year:04d}/{month:02d}/goes15/netcdf/{goes_filename(year, month)}"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_goes(years: tuple[int, ...] = YEARS, dest: Path = GOES_RAW, workers: int = 6) -> list:
    """Download monthly GOES-15 XRS 1-minute netCDF files (idempotent)."""
    dest.mkdir(parents=True, exist_ok=True)

    def fetch(year: int, month: int) -> dict:
        name = goes_filename(year, month)
        path = dest / name
        url = goes_url(year, month)
        if not path.exists() or path.stat().st_size < 500_000:
            data = urllib.request.urlopen(url, timeout=120).read()
            path.write_bytes(data)
            status = "downloaded"
        else:
            status = "cached"
        return {
            "file": name,
            "url": url,
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
            "status": status,
        }

    jobs = [(year, month) for year in years for month in range(1, 13)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda job: fetch(*job), jobs))
    return results


# --------------------------------------------------------------------------- loading
def load_month(path: Path) -> pd.DataFrame:
    """Read one monthly GOES-15 XRS netCDF file into a minute-indexed frame."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with nc.Dataset(path) as data:
            time_ms = np.asarray(data.variables["time_tag"][:], dtype=np.int64)
            xrsa = np.asarray(data.variables["A_AVG"][:], dtype=np.float64)
            xrsb = np.asarray(data.variables["B_AVG"][:], dtype=np.float64)
            qa = np.asarray(data.variables["A_QUAL_FLAG"][:], dtype=np.float64)
            qb = np.asarray(data.variables["B_QUAL_FLAG"][:], dtype=np.float64)
    # Non-positive values or flagged samples are treated as missing.
    xrsa[(xrsa <= 0) | (qa != 0)] = np.nan
    xrsb[(xrsb <= 0) | (qb != 0)] = np.nan
    index = pd.to_datetime(time_ms, unit="ms")
    frame = pd.DataFrame({"xrsa": xrsa, "xrsb": xrsb}, index=index)
    frame = frame[~frame.index.duplicated(keep="first")].sort_index()
    return frame


def load_goes_minute(
    years: tuple[int, ...] = YEARS, raw_dir: Path = GOES_RAW
) -> tuple[pd.DataFrame, dict]:
    """Load and clean a continuous 1-minute XRSB/XRSA series for the study years."""
    frames = []
    for year in years:
        for month in range(1, 13):
            path = raw_dir / goes_filename(year, month)
            if not path.exists():
                raise FileNotFoundError(
                    f"Missing raw GOES file: {path}. Run scripts/download_data.py"
                )
            frames.append(load_month(path))
    raw = pd.concat(frames).sort_index()
    raw = raw[~raw.index.duplicated(keep="first")]
    start = pd.Timestamp(f"{years[0]}-01-01 00:00:00")
    end = pd.Timestamp(f"{years[-1]}-12-31 23:59:00")
    full = pd.date_range(start, end, freq="1min")
    frame = raw.reindex(full)
    frame.index.name = "time"
    missing_raw = frame.isna().sum()
    # Never interpolate across a decision boundary. Future peaks and coverage
    # use observed minutes only. Only the CNN bins allow a bounded forward fill.
    stats = {
        "minutes_expected": int(len(full)),
        "raw_missing_xrsa": int(missing_raw["xrsa"]),
        "raw_missing_xrsb": int(missing_raw["xrsb"]),
        "minute_imputation": "none",
    }
    return frame, stats


# --------------------------------------------------------------------------- events
def extract_m_flare_events(
    flux: pd.Series, threshold: float = M_THRESHOLD, merge_gap: pd.Timedelta = EVENT_MERGE_GAP
) -> pd.DataFrame:
    """Extract M1.0+ flare episodes; runs separated by less than 6 h are merged."""
    above = flux.to_numpy() >= threshold
    if not above.any():
        return pd.DataFrame(
            columns=[
                "episode_id",
                "start_utc",
                "end_utc",
                "peak_utc",
                "peak_flux_wm2",
                "peak_class",
                "coarse_class",
                "duration_min",
                "year",
            ]
        )
    flags = above.astype(np.int8)
    edges = np.diff(flags, prepend=0, append=0)
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1) - 1
    merged: list[list[int]] = []
    for s_idx, e_idx in zip(starts, ends, strict=True):
        if merged and (flux.index[s_idx] - flux.index[merged[-1][1]]) < merge_gap:
            merged[-1][1] = int(e_idx)
        else:
            merged.append([int(s_idx), int(e_idx)])
    values = flux.to_numpy(dtype=float)
    rows = []
    for number, (s_idx, e_idx) in enumerate(merged, start=1):
        segment = values[s_idx : e_idx + 1]
        peak_offset = int(np.nanargmax(segment))
        peak_flux = float(segment[peak_offset])
        start_time = flux.index[s_idx]
        end_time = flux.index[e_idx]
        rows.append(
            {
                "episode_id": f"FL-{start_time.year}-{number:03d}",
                "start_utc": start_time,
                "end_utc": end_time,
                "peak_utc": flux.index[s_idx + peak_offset],
                "peak_flux_wm2": peak_flux,
                "peak_class": flare_class(peak_flux),
                "coarse_class": coarse_class(peak_flux),
                "duration_min": float((end_time - start_time) / MINUTE),
                "year": int(start_time.year),
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- dataset
def assign_splits(times: pd.DatetimeIndex) -> np.ndarray:
    """Chronological 3-way split with a 24-hour purge before each boundary."""
    val_start = pd.Timestamp(VAL_START)
    test_start = pd.Timestamp(TEST_START)
    study_end = pd.Timestamp(STUDY_END)
    gap = pd.Timedelta(hours=PURGE_HOURS + 1)
    horizon = pd.Timedelta(hours=WINDOW_HOURS)
    split = np.full(len(times), "", dtype=object)
    split[np.asarray(times <= val_start - gap)] = "train"
    split[np.asarray((times >= val_start) & (times <= test_start - gap))] = "validation"
    split[np.asarray((times >= test_start) & (times + horizon <= study_end))] = "test"
    return split


def build_dataset(minute_df: pd.DataFrame) -> dict:
    """Build hourly decision rows, windows, engineered features and labels."""
    study_start = minute_df.index[0]
    all_hours = pd.date_range(study_start, minute_df.index[-1], freq="1h")
    warmup_end = study_start + pd.Timedelta(hours=WINDOW_HOURS)
    candidate_times = all_hours[all_hours >= warmup_end]

    future_max, future_coverage = future_window_stats(minute_df["xrsb"], candidate_times)
    windows = build_windows(minute_df, candidate_times)
    features = engineer_features(minute_df, candidate_times)

    label = future_max >= M_THRESHOLD
    has_future = future_max.notna() & future_coverage.notna()
    windows_ok = np.isfinite(windows).all(axis=(1, 2))
    features_ok = np.isfinite(features.to_numpy(dtype=np.float32)).all(axis=1)

    keep = has_future.to_numpy() & windows_ok & features_ok
    drop_stats = {
        "candidate_hourly_rows": int(len(candidate_times)),
        "dropped_future_coverage": int((~has_future.to_numpy()).sum()),
        "dropped_incomplete_windows": int((~windows_ok).sum()),
        "dropped_nonfinite_features": int((~features_ok).sum()),
    }

    times = candidate_times[keep]
    split = assign_splits(times)
    in_split = split != ""
    drop_stats["dropped_outside_splits_or_purge"] = int((~in_split).sum())
    times = times[in_split]
    split = split[in_split]
    features = features.loc[times].reset_index(drop=True)
    windows = windows[keep][in_split]
    labels = label.to_numpy()[keep][in_split].astype(np.int8)
    target_max = future_max.to_numpy(dtype=float)[keep][in_split].astype(np.float32)
    coverage = future_coverage.to_numpy(dtype=float)[keep][in_split].astype(np.float32)

    dataset = {
        "times": times,
        "features": features,
        "windows": windows.astype(np.float32),
        "y": labels,
        "target_max_flux": target_max,
        "future_coverage": coverage,
        "split": split,
        "stats": drop_stats,
    }
    return dataset


def summarize_dataset(ds: dict, minute_df: pd.DataFrame) -> dict:
    """Split-level counts and target summaries for metadata and docs."""
    split = ds["split"]
    target = ds["target_max_flux"]
    rows = {}
    for name in ("train", "validation", "test"):
        mask = split == name
        n = int(mask.sum())
        pos = int(ds["y"][mask].sum())
        times = ds["times"][mask]
        rows[name] = {
            "rows": n,
            "positives": pos,
            "negatives": n - pos,
            "positive_rate": round(pos / n, 6) if n else None,
            "start_utc": str(times.min()) if n else None,
            "end_utc": str(times.max()) if n else None,
            "positive_rows_in_strongest_class": {
                "M": int(((target[mask] >= M_THRESHOLD) & (target[mask] < 1e-4)).sum()),
                "X": int((target[mask] >= 1e-4).sum()),
            },
        }
    total = int(len(ds["y"]))
    pos_total = int(ds["y"].sum())
    return {
        "total_rows": total,
        "total_positives": pos_total,
        "total_negatives": total - pos_total,
        "splits": rows,
    }


def daily_summary(minute_df: pd.DataFrame) -> pd.DataFrame:
    """Daily max/mean XRS flux, class-exceedance minutes and valid count."""
    xrsb = minute_df["xrsb"]
    xrsa = minute_df["xrsa"]

    def per_day(series: pd.Series, how: str) -> pd.Series:
        return getattr(series.resample("1D"), how)()

    daily = pd.DataFrame(
        {
            "date": xrsb.resample("1D").size().index.strftime("%Y-%m-%d"),
            "xrsb_max": per_day(xrsb, "max").to_numpy(),
            "xrsb_mean": per_day(xrsb, "mean").to_numpy(),
            "xrsa_max": per_day(xrsa, "max").to_numpy(),
            "xrsa_mean": per_day(xrsa, "mean").to_numpy(),
            "minutes_ge_C": (xrsb >= C_THRESHOLD).resample("1D").sum().to_numpy(),
            "minutes_ge_M": (xrsb >= M_THRESHOLD).resample("1D").sum().to_numpy(),
            "minutes_ge_X": (xrsb >= X_THRESHOLD).resample("1D").sum().to_numpy(),
            "valid_minutes": per_day(xrsb, "count").to_numpy(),
        }
    )
    return daily


# --------------------------------------------------------------------------- processed I/O
def to_epoch_seconds(times: pd.DatetimeIndex) -> np.ndarray:
    """UTC epoch seconds for a DatetimeIndex, independent of pandas unit resolution."""
    delta = pd.DatetimeIndex(times) - pd.Timestamp("1970-01-01")
    return (delta // pd.Timedelta(seconds=1)).to_numpy(dtype=np.int64)


def save_processed(
    ds: dict,
    events: pd.DataFrame,
    metadata: dict,
    processed_dir: Path = PROCESSED,
) -> None:
    processed_dir.mkdir(parents=True, exist_ok=True)
    times = pd.DatetimeIndex(ds["times"])
    epoch_seconds = to_epoch_seconds(times)
    split_codes = np.array([SPLIT_CODES[s] for s in ds["split"]], dtype=np.int8)
    np.savez_compressed(
        processed_dir / "dataset.npz",
        times=epoch_seconds,
        features=ds["features"].to_numpy(dtype=np.float32),
        windows=ds["windows"].astype(np.float16),
        y=ds["y"].astype(np.int8),
        target_max_flux=ds["target_max_flux"].astype(np.float32),
        future_coverage=ds["future_coverage"].astype(np.float32),
        split=split_codes,
        feature_names=np.array(FEATURE_NAMES, dtype="U64"),
        channels=np.array(CHANNELS, dtype="U16"),
    )
    events.to_csv(processed_dir / "events.csv", index=False)
    (processed_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
    )


def load_processed(processed_dir: Path = PROCESSED) -> dict:
    """Load the committed processed snapshot into memory."""
    with np.load(processed_dir / "dataset.npz", allow_pickle=False) as data:
        times = pd.to_datetime(data["times"].astype("int64"), unit="s")
        feature_names = [str(name) for name in data["feature_names"]]
        features = pd.DataFrame(data["features"].astype(np.float32), columns=feature_names)
        split = np.array([SPLIT_NAMES[int(code)] for code in data["split"]], dtype=object)
        dataset = {
            "times": pd.DatetimeIndex(times),
            "features": features,
            "windows": data["windows"].astype(np.float32),
            "y": data["y"].astype(np.int8),
            "target_max_flux": data["target_max_flux"].astype(np.float32),
            "future_coverage": data["future_coverage"].astype(np.float32),
            "split": split,
            "feature_names": feature_names,
            "channels": [str(name) for name in data["channels"]],
        }
    events = pd.read_csv(
        processed_dir / "events.csv", parse_dates=["start_utc", "end_utc", "peak_utc"]
    )
    metadata = json.loads((processed_dir / "metadata.json").read_text(encoding="utf-8"))
    dataset["events"] = events
    dataset["metadata"] = metadata
    return dataset
