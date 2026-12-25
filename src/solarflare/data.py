"""Data module for solar flare forecasting."""

import os
import glob
import json
import hashlib
import numpy as np
import requests
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional, Tuple, List, Dict

# Constants
AIA_CHANNELS = {
    "171": 1,  # Fe IX, quiet corona
    "193": 2,  # Fe XVIII, active regions
    "211": 3,  # Fe XIV, active regions
    "304": 4,  # He II, prominences
    "335": 5,  # Fe XII, quiet corona
    "1600": 6, # UV continuum
}

SDO_API_BASE = "https://api.helioviewer.org/v2/takeScreenshot/"
NOAA_JSON_BASE = "https://services.swpc.noaa.gov/json/goes/primary/"

FLARE_THRESHOLDS = {
    "A": 1e-7,  # W/m^2
    "B": 1e-6,
    "C": 1e-5,
    "M": 1e-4,
    "X": 1e-3,
}


class SolarFlareDataset:
    """Dataset class combining SDO AIA images with NOAA GOES X-ray labels."""

    def __init__(
        self,
        data_dir: str = "data/processed",
        label_horizon_hours: int = 24,
        min_quiet_samples: int = 50,
    ):
        """
        Initialize dataset.

        Args:
            data_dir: Directory with processed .npz arrays (images + labels)
            label_horizon_hours: Hours into future for label (default 24)
            min_quiet_samples: Minimum quiet-Sun samples to include
        """
        self.data_dir = Path(data_dir)
        self.label_horizon_hours = label_horizon_hours
        self.min_quiet_samples = min_quiet_samples
        self.samples = []  # List of dicts with 'image', 'label', 'timestamp'

    def download_goes_labels(
        self,
        start_date: str,
        end_date: str,
        output_dir: str = "data",
    ) -> Tuple[int, int]:
        """
        Download NOAA GOES X-ray flux labels.

        Returns:
            (total_records, date_range_days)
        """
        print(f"Downloading GOES labels from {start_date} to {end_date}")

        start_dt = datetime.strptime(start_date, "%Y-%m-%d")
        end_dt = datetime.strptime(end_date, "%Y-%m-%d")
        delta_days = (end_dt - start_dt).days + 1

        all_records = []
        current = start_dt

        while current <= end_dt:
            # Format: xrays-1-day.json for daily, xrays-7-day.json for 7-day
            date_str = current.strftime("%Y-%m-%d")
            url = f"{NOAA_JSON_BASE}xrays-1-day.json"

            try:
                resp = requests.get(url, timeout=30)
                if resp.status_code == 200:
                    data = resp.json()
                    # Filter to date range
                    for record in data:
                        rec_time = record.get("time_tag", "")
                        if rec_time:
                            rec_dt = datetime.strptime(rec_time, "%Y-%m-%dT%H:%M:%S.%fZ")
                            if start_dt <= rec_dt <= end_dt:
                                all_records.append(record)
            except Exception as e:
                print(f"  Warning: Error fetching from {current}: {e}")

            # Move to next day, but avoid hitting rate limits
            current += timedelta(days=1)
            import time
            time.sleep(0.3)  # Polite: ~1 req/sec

        print(f"  Collected {len(all_records)} GOES records")

        # Save raw labels
        labels_path = Path(output_dir) / "goes_labels.json"
        with open(labels_path, "w") as f:
            json.dump(all_records, f, indent=2)

        return len(all_records), delta_days

    def extract_flare_labels(
        self,
        label_json_path: str = "data/goes_labels.json",
        flare_threshold: str = "M",
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extract log10-transformed flare peak flux labels from GOES data.

        Returns:
            (timestamps, log10_flux) arrays
        """
        with open(label_json_path) as f:
            records = json.load(f)

        # Sort by time
        records.sort(key=lambda r: r.get("time_tag", ""))

        timestamps = []
        fluxes = []

        for i, rec in enumerate(records):
            # For each timestamp, label = max flux in next 24 hours
            rec_time = rec.get("time_tag", "")
            if not rec_time:
                continue

            rec_dt = datetime.strptime(rec_time, "%Y-%m-%dT%H:%M:%S.%fZ")

            # Look ahead 24 hours
            future_end = rec_dt + timedelta(hours=self.label_horizon_hours)

            # Get all records in the future window
            future_fluxes = []
            for later_rec in records[i:]:
                later_time = later_rec.get("time_tag", "")
                if not later_time:
                    continue
                later_dt = datetime.strptime(later_time, "%Y-%m-%dT%H:%M:%S.%fZ")
                if rec_dt <= later_dt <= future_end:
                    try:
                        flux = float(later_rec.get("flux", 0))
                        future_fluxes.append(flux)
                    except (ValueError, TypeError):
                        continue
                elif later_dt > future_end:
                    break

            if future_fluxes:
                max_flux = max(future_fluxes)
                # Log10 transform (flux spans 5 orders of magnitude)
                log10_flux = np.log10(max(flux, 1e-10))  # Avoid log(0)
            else:
                max_flux = 0.0
                log10_flux = np.log10(1e-10)

            timestamps.append(rec_dt)
            fluxes.append(log10_flux)

        return np.array(timestamps), np.array(fluxes)

    def get_flare_class(
        self,
        log10_flux: float,
    ) -> str:
        """Convert log10 flux to flare class."""
        flux = 10 ** log10_flux
        for cls in ["X", "M", "C", "B", "A"]:
            if flux >= FLARE_THRESHOLDS[cls]:
                return cls
        return "A"

    def to_flare_class(
        self,
        log10_flux: float,
    ) -> int:
        """Convert log10 flare class to integer label (0=A, 1=B, 2=C, 3=M, 4=X)."""
        return self.get_flare_class(log10_flux)

    def persist_metadata(self, output_path: str = "data/processed/metadata.json") -> None:
        """Save dataset metadata for reproducibility."""
        metadata = {
            "version": __version__,
            "label_horizon_hours": self.label_horizon_hours,
            "min_quiet_samples": self.min_quiet_samples,
            "aia_channels": AIA_CHANNELS,
            "flare_thresholds": {k: str(v) for k, v in FLARE_THRESHOLDS.items()},
        }
        with open(output_path, "w") as f:
            json.dump(metadata, f, indent=2)
        print(f"Metadata saved to {output_path}")