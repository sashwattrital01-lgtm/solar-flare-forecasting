"""Build the committed processed snapshot from raw GOES-15 XRS netCDF files."""

from __future__ import annotations

import hashlib
import json
import time
from datetime import UTC, datetime

from solarflare import data as sfdata
from solarflare.config import (
    BINS,
    C_THRESHOLD,
    CHANNELS,
    GOES_RAW,
    LOG_CEIL,
    LOG_FLOOR,
    M_THRESHOLD,
    MIN_FUTURE_COVERAGE,
    PROCESSED,
    PURGE_HOURS,
    STUDY_END,
    TEST_START,
    VAL_START,
    VERSION,
    WINDOW_HOURS,
    X_THRESHOLD,
    YEARS,
)
from solarflare.features import FEATURE_NAMES


def build_source_manifest() -> list[dict]:
    rows = []
    for year in YEARS:
        for month in range(1, 13):
            path = GOES_RAW / sfdata.goes_filename(year, month)
            if not path.exists():
                raise FileNotFoundError(f"Missing raw GOES file: {path}")
            rows.append(
                {
                    "file": path.name,
                    "url": sfdata.goes_url(year, month),
                    "bytes": path.stat().st_size,
                    "sha256": sfdata.sha256_file(path),
                }
            )
    return rows


def main() -> None:
    started = time.time()
    minute_df, clean_stats = sfdata.load_goes_minute()
    dataset = sfdata.build_dataset(minute_df)
    events = sfdata.extract_m_flare_events(minute_df["xrsb"])
    summary = sfdata.summarize_dataset(dataset, minute_df)
    manifest = build_source_manifest()
    digest = hashlib.sha256(
        "\n".join(f"{row['file']} {row['sha256']}" for row in manifest).encode()
    ).hexdigest()

    by_year = {
        str(year): {
            "episodes_m1_plus": int(len(events[events["year"] == year])),
            "x_class": int((events[events["year"] == year]["coarse_class"] == "X").sum()),
        }
        for year in YEARS
    }
    metadata = {
        "version": VERSION,
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": "NOAA NCEI GOES-15 XRS 1-minute average (netCDF), 2012-2016",
        "study_years": list(YEARS),
        "decision_cadence": "1 hour at :00 UTC",
        "label_definition": "max XRSB (1-8 A) in [t, t + 24 h) >= 1e-5 W/m^2 (M1.0+)",
        "input_window": "[t - 24 h, t) 1-minute XRSA/XRSB",
        "window_spec": {
            "hours": WINDOW_HOURS,
            "bins": BINS,
            "bin_minutes": 30,
            "channels": list(CHANNELS),
            "log_floor": LOG_FLOOR,
            "log_ceil": LOG_CEIL,
            "missing_bin_policy": "causal forward fill only, limit 6 bins (3 h)",
            "stored_dtype": "float16 in dataset.npz",
        },
        "feature_count": len(FEATURE_NAMES),
        "feature_names": FEATURE_NAMES,
        "thresholds_wm2": {"C": C_THRESHOLD, "M": M_THRESHOLD, "X": X_THRESHOLD},
        "future_coverage_rule": {
            "min_valid_fraction": MIN_FUTURE_COVERAGE,
            "min_valid_minutes": int(1440 * MIN_FUTURE_COVERAGE),
        },
        "splits": {
            "train": f"<= {VAL_START} minus {PURGE_HOURS + 1} h (purge)",
            "validation": f"{VAL_START} to {TEST_START} minus {PURGE_HOURS + 1} h (purge)",
            "test": f"{TEST_START} to {STUDY_END} minus forecast horizon",
            "purge_hours": PURGE_HOURS,
            "boundary_val_start": VAL_START,
            "boundary_test_start": TEST_START,
        },
        "cleaning": clean_stats,
        "build_drops": dataset["stats"],
        "summary": summary,
        "events": {
            "total": int(len(events)),
            "by_year": by_year,
            "merge_gap_hours": 6,
            "definition": "contiguous XRSB >= 1e-5 W/m^2 runs merged when separated by < 6 h",
        },
        "source_files": {
            "count": len(manifest),
            "total_bytes": int(sum(row["bytes"] for row in manifest)),
            "manifest_sha256": digest,
        },
    }
    sfdata.save_processed(dataset, events, metadata)
    sfdata.daily_summary(minute_df).to_csv(
        PROCESSED / "daily_summary.csv", index=False, float_format="%.6g"
    )
    (PROCESSED / "source_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    print(json.dumps(dataset["stats"], indent=2))
    print(json.dumps(metadata["cleaning"], indent=2))
    print(f"events: {len(events)} (X-class: {int((events['coarse_class'] == 'X').sum())})")
    for year, info in by_year.items():
        print(f"  {year}: {info['episodes_m1_plus']} M1+ episodes, {info['x_class']} X-class")
    dataset_size = (PROCESSED / "dataset.npz").stat().st_size
    print(f"dataset.npz: {dataset_size / 1e6:.2f} MB; built in {time.time() - started:.1f} s")


if __name__ == "__main__":
    main()
