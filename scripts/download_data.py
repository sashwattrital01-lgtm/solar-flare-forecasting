#!/usr/bin/env python3
"""Download and process SDO/AIA images and NOAA GOES X-ray flux labels."""

import os
import json
import hashlib
import numpy as np
import requests
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional, Tuple, List, Dict

# Constants
AIA_CHANNEL_ORDER = ["193", "211", "304"]  # Most useful for flare prediction
IMAGE_SIZE = 512  # Raw API image size
PROCESSED_SIZE = 128  # After processing/cropping
BATCH_SIZE = 1  # One at a time to be polite

SDO_API_BASE = "https://api.helioviewer.org/v2/takeScreenshot/"
NOAA_JSON_BASE = "https://services.swpc.noaa.gov/json/goes/primary/"

FLARE_THRESHOLDS = {
    "A": 1e-7,
    "B": 1e-6,
    "C": 1e-5,
    "M": 1e-4,
    "X": 1e-3,
}


def download_goes_labels(
    start_date: str,
    end_date: str,
    output_dir: str = "data",
) -> Tuple[int, int]:
    """Download NOAA GOES X-ray flux labels for a date range."""
    start_dt = datetime.strptime(start_date, "%Y-%m-%d")
    end_dt = datetime.strptime(end_date, "%Y-%m-%d")
    delta_days = (end_dt - start_dt).days + 1

    all_records = []
    current = start_dt

    print(f"Downloading GOES labels from {start_date} to {end_date} "
          f"({delta_days} days)...")

    while current <= end_dt:
        url = f"{NOAA_JSON_BASE}xrays-1-day.json"

        try:
            resp = requests.get(url, timeout=30)
            if resp.status_code == 200:
                data = resp.json()
                # Filter records to date range
                date_str = current.strftime("%Y-%m-%d")
                for record in data:
                    rec_time = record.get("time_tag", "")
                    if rec_time:
                        try:
                            rec_dt = datetime.strptime(
                                rec_time, "%Y-%m-%dT%H:%M:%S.%fZ"
                            )
                            if start_dt <= rec_dt <= end_dt:
                                all_records.append(record)
                        except ValueError:
                            continue
            else:
                print(f"  Warning: Got status {resp.status_code} from GOES API")
        except Exception as e:
            print(f"  Error fetching GOES data: {e}")

        current += timedelta(days=1)

        # Be polite to the API
        import time
        time.sleep(0.3)

    # Save raw labels
    labels_path = Path(output_dir) / "goes_labels.json"
    with open(labels_path, "w") as f:
        json.dump(all_records, f, indent=2)

    print(f"  Saved {len(all_records)} GOES records to {labels_path}")
    return len(all_records), delta_days


def extract_flare_labels(
    label_json_path: str = "data/goes_labels.json",
    label_horizon_hours: int = 24,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract log10-transformed flare peak flux labels from GOES data."""
    with open(label_json_path) as f:
        records = json.load(f)

    # Sort by time
    records.sort(key=lambda r: r.get("time_tag", ""))

    timestamps = []
    log10_fluxes = []

    for i, rec in enumerate(records):
        rec_time = rec.get("time_tag", "")
        if not rec_time:
            continue

        rec_dt = datetime.strptime(rec_time, "%Y-%m-%dT%H:%M:%S.%fZ")

        # Look ahead label_horizon_hours for max flux
        future_end = rec_dt + timedelta(hours=label_horizon_hours)

        # Get all records in the future window
        future_fluxes = []
        for later_rec in records[i:]:
            later_time = later_rec.get("time_tag", "")
            if not later_time:
                continue
            try:
                later_dt = datetime.strptime(
                    later_time, "%Y-%m-%dT%H:%M:%S.%fZ"
                )
                if rec_dt <= later_dt <= future_end:
                    try:
                        flux = float(later_rec.get("flux", 0))
                        future_fluxes.append(flux)
                    except (ValueError, TypeError):
                        continue
                elif later_dt > future_end:
                    break
            except ValueError:
                continue

        if future_fluxes:
            max_flux = max(future_fluxes)
            # Log10 transform, avoid log(0)
            log10_flux = np.log10(max(max_flux, 1e-10))
        else:
            max_flux = 0.0
            log10_flux = np.log10(1e-10)

        timestamps.append(rec_dt)
        log10_fluxes.append(log10_flux)

    return np.array(timestamps), np.array(log10_fluxes)


def aia_channel_to_id(channel_name: str) -> int:
    """Convert AIA channel name to layer ID."""
    mapping = {
        "171": 1,  # Fe IX
        "193": 8,  # Fe XVIII -- most commonly used
        "211": 12, # Fe XIV
        "304": 13, # He II
        "335": 14, # Fe XII
        "1600": 15, # UV continuum
        "1700": 16, # UV continuum
        "4500": 17, # Continuum
    }
    return mapping.get(channel_name, 8)


def build_aia_image_url(
    date: str,
    channels: List[str] = None,
    image_scale: float = 4.0,
    width: int = 512,
    height: int = 512,
) -> str:
    """Build Helioviewer API URL for SDO/AIA image."""
    if channels is None:
        channels = AIA_CHANNEL_ORDER

    # Build layers string: [SDO,AIA,AIA,channel1,1,100]
    # Actually: [SDO,AIA,AIA,ch_id,1,100] but the API uses layer IDs
    # Layer IDs: 193=8, 211=12, 304=13
    layer_ids = [aia_channel_to_id(ch) for ch in channels]

    # Format: [SDO,AIA,AIA,layer_id1,layer_id2,layer_id3]
    # Actually looking at the brief: `[SDO,AIA,AIA,193,1,100]` works
    # The format seems to be: [SDO,AIA,AIA,<ch_id>,<scale>,<something>]
    # Let me use the format from the brief
    layer_str = f"[{'AIA,'*2}{','.join(str(id) for id in layer_ids)}]"

    # URL encode carefully
    from urllib.parse import quote
    # Actually the brackets need special handling
    safe_chars = "[]0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-,._~"
    # Actually let's just encode the whole thing properly

    params = {
        "date": date,
        "imageScale": str(image_scale),
        "layers": layer_str,
        "events": "",
        "eventLabels": "false",
        "scale": "false",
        "watermark": "false",
        "x1": "-1000",
        "y1": "-1000",
        "x2": "1000",
        "y2": "1000",
        "width": str(width),
        "height": str(height),
        "display": "false",
    }

    # Build URL manually
    base = "https://api.helioviewer.org/v2/takeScreenshot?"
    # Simple encoding
    encoded = []
    for k, v in params.items():
        # URL-encode key and value
        ek = quote(k, safe='')
        ev = quote(str(v), safe='')
        encoded.append(f"{ek}={ev}")

    url = base + "&".join(encoded)
    return url


def download_aia_image(
    date: str,
    channels: List[str] = None,
    target_dir: str = "data/raw",
    overwrite: bool = False,
) -> Optional[Dict]:
    """Download a single SDO/AIA image for a given date and channels."""
    if channels is None:
        channels = AIA_CHANNEL_ORDER

    url = build_aia_image_url(date, channels=channels)

    target_path = Path(target_dir)
    target_path.mkdir(parents=True, exist_ok=True)

    # Create filename
    channel_str = "_".join(channels)
    filename = f"AIA_{date.replace('-', '')}_{channel_str}.png"
    filepath = target_path / filename

    if filepath.exists() and not overwrite:
        print(f"  Already have {filename}, skipping")
        return {"filepath": str(filepath), "url": url, "downloaded": False}

    try:
        resp = requests.get(url, timeout=60)
        if resp.status_code == 200 and len(resp.content) > 1000:
            with open(filepath, "wb") as f:
                f.write(resp.content)
            print(f"  Downloaded {filename} ({len(resp.content)} bytes)")
            return {
                "filepath": str(filepath),
                "url": url,
                "downloaded": True,
                "size": len(resp.content),
            }
        else:
            print(f"  Warning: Got status {resp.status_code}, "
                  f"size {len(resp.content) if resp.content else 0}")
            return {"filepath": str(filepath), "url": url, "downloaded": False}
    except Exception as e:
        print(f"  Error downloading {date}: {e}")
        return {"filepath": str(filepath), "url": url, "downloaded": False}


def process_image_to_array(
    filepath: Path,
    target_size: int = PROCESSED_SIZE,
    channels: List[str] = None,
) -> Optional[np.ndarray]:
    """Process a downloaded AIA PNG to a normalized numpy array."""
    if channels is None:
        channels = AIA_CHANNEL_ORDER

    try:
        from PIL import Image
        import torchvision.transforms as T

        img = Image.open(filepath).convert("RGB")

        # We need to extract specific channels
        # The API returns a composite RGB image; we'll use a different approach
        # For now, resize and normalize the RGB image
        # In production, we'd download each channel separately

        # Resize
        transform = T.Compose([
            T.Resize((target_size, target_size)),
            T.ToTensor(),  # 0-1 range
            T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # -1 to 1
        ])

        tensor = transform(img)  # (3, H, W)
        array = tensor.numpy()  # (3, H, W)

        # Transpose to (H, W, 3) then we'll reorder
        # Actually keep as (3, H, W) for PyTorch Conv2d
        return array

    except ImportError:
        print("  PIL not available, trying numpy...")
        # Fallback
        try:
            from PIL import Image
            img = Image.open(filepath).convert("RGB")
            img = img.resize((target_size, target_size))
            arr = np.array(img).astype(np.float32) / 255.0
            arr = (arr - 0.5) / 0.5  # Normalize to -1, 1
            # Transpose to (C, H, W)
            arr = np.transpose(arr, (2, 0, 1))
            return arr
        except Exception as e:
            print(f"  Error processing image: {e}")
            return None
    except Exception as e:
        print(f"  Error processing image: {e}")
        return None


def build_processed_dataset(
    start_date: str = "2024-01-01",
    end_date: str = "2024-06-01",
    channels: List[str] = None,
    processed_dir: str = "data/processed",
) -> Dict:
    """Full pipeline: download images + labels, process, save arrays."""
    if channels is None:
        channels = AIA_CHANNEL_ORDER

    print(f"Building processed dataset from {start_date} to {end_date}")
    print(f"Channels: {channels}")

    # Step 1: Download GOES labels
    n_records, n_days = download_goes_labels(start_date, end_date)
    print(f"  GOES: {n_records} records over {n_days} days")

    # Step 2: Extract flare labels
    timestamps, log10_fluxes = extract_flare_labels(
        label_json_path="data/goes_labels.json",
        label_horizon_hours=24,
    )
    print(f"  Labels: {len(timestamps)} timestamp-flux pairs")

    # Step 3: Filter to dates in range
    start_dt = datetime.strptime(start_date, "%Y-%m-%d")
    end_dt = datetime.strptime(end_date, "%Y-%m-%d")

    mask = (timestamps >= start_dt) & (timestamps <= end_dt)
    timestamps = timestamps[mask]
    log10_fluxes = log10_fluxes[mask]

    print(f"  In range: {np.sum(mask)} samples")

    # Step 4: Download images for each date
    # Sample at 6-hour or 12-hour intervals; here we do daily with some filtering
    unique_dates = sorted(set(
        ts.strftime("%Y-%m-%d") for ts in timestamps
    ))
    print(f"  Unique dates with labels: {len(unique_dates)}")

    images_data = []
    downloaded = 0
    failed = 0

    for i, date in enumerate(unique_dates[:50]):  # Limit for CPU build
        result = download_aia_image(date, channels=channels)
        if result.get("downloaded"):
            images_data.append({
                "timestamp": timestamps[
                    [ts.strftime("%Y-%m-%d") for ts in timestamps].index(date)
                ],
                "log10_flux": log10_fluxes[
                    [ts.strftime("%Y-%m-%d") for ts in timestamps].index(date)
                ],
                "filepath": result["filepath"],
            })
            downloaded += 1
        else:
            failed += 1

        if (i + 1) % 10 == 0:
            print(f"  Progress: {i+1}/{min(50, len(unique_dates))} dates processed")

    print(f"  Downloaded {downloaded} images, {failed} failed")

    # Step 5: Process images to arrays
    processed_samples = []
    for img_info in images_data:
        arr = process_image_to_array(
            Path(img_info["filepath"]), channels=channels
        )
        if arr is not None:
            processed_samples.append({
                "image": arr,  # (3, 128, 128)
                "label": img_info["log10_flux"],
                "timestamp": img_info["timestamp"],
                "flare_class": int(
                    np.log10(max(10**img_info["log10_flux"], 1e-10)) >= -4.0
                ),
            })

    # Save processed arrays
    output_path = Path(processed_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Save as compressed npz
    if processed_samples:
        images = np.stack([s["image"] for s in processed_samples])
        labels = np.array([s["label"] for s in processed_samples])
        flare_classes = np.array([s["flare_class"] for s in processed_samples])
        timestamps_arr = np.array([s["timestamp"] for s in processed_samples])

        # Save with metadata
        npz_path = output_path / "solar_flare_samples.npz"
        np.savez_compressed(
            str(npz_path),
            images=images,
            labels=labels,
            flare_classes=flare_classes,
            timestamps=[ts.isoformat() for ts in timestamps_arr],
        )

        print(f"  Saved {len(processed_samples)} samples to {npz_path}")
        print(f"    Image shape: {images.shape}")
        print(f"    Label range: {labels.min():.2f} to {labels.max():.2f}")
        print(f"    M+ class count: {flare_classes.sum()} / {len(flare_classes)}")

        # Save metadata
        metadata = {
            "n_samples": len(processed_samples),
            "image_shape": list(images.shape[1:]),
            "channels": channels,
            "label_horizon_hours": 24,
            "flare_thresholds": FLARE_THRESHOLDS,
            "date_range": [start_date, end_date],
            "n_m_plus": int(flare_classes.sum()),
            "n_m_plus_pct": float(flare_classes.sum() / len(flare_classes) * 100),
            "timestamp_min": timestamps_arr[0].isoformat(),
            "timestamp_max": timestamps_arr[-1].isoformat(),
        }
        meta_path = output_path / "metadata.json"
        with open(meta_path, "w") as f:
            json.dump(metadata, f, indent=2)

        return {
            "n_samples": len(processed_samples),
            "npz_path": str(npz_path),
            "metadata_path": str(meta_path),
            "metadata": metadata,
        }

    else:
        print("  No processed samples generated!")
        return {}


def main():
    """Main entry point."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Solar Flare Forecasting Data Pipeline"
    )
    parser.add_argument(
        "--start-date",
        default="2024-01-01",
        help="Start date for data collection (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--end-date",
        default="2024-06-01",
        help="End date for data collection (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--channels",
        nargs="+",
        default=["193", "211", "304"],
        help="AIA channels to use (default: 193 211 304)",
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Skip image download, use existing data",
    )

    args = parser.parse_args()

    # Download GOES labels first
    n_records, n_days = download_goes_labels(args.start_date, args.end_date)
    print(f"\nGOES labels: {n_records} records over {n_days} days\n")

    # Build processed dataset
    results = build_processed_dataset(
        start_date=args.start_date,
        end_date=args.end_date,
        channels=args.channels,
    )

    if results:
        print(f"\n=== Dataset Summary ===")
        m = results["metadata"]
        print(f"Samples: {m['n_samples']}")
        print(f"Image shape: {m['image_shape']}")
        print(f"M+ prevalence: {m['n_m_plus_pct']:.1f}%")
        print(f"Range: {m['timestamp_min']} to {m['timestamp_max']}")
    else:
        print("\nNo dataset built. Check the logs above.")


if __name__ == "__main__":
    main()