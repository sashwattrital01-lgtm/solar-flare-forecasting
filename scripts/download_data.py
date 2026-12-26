"""Download raw GOES-15 XRS netCDF files and SDO/AIA gallery images.

Run from the project root::

    uv run --locked python scripts/download_data.py

GOES files go to ``data/raw/goes`` (gitignored); gallery PNGs go to
``data/raw/images`` and are converted to committed JPEGs in
``data/processed/images`` with a manifest. Both steps are idempotent.
"""

from __future__ import annotations

import argparse
import json
import time

from solarflare.config import GOES_RAW, IMAGES_RAW
from solarflare.data import download_goes
from solarflare.gallery import ensure_gallery


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-goes", action="store_true", help="Do not download GOES files")
    parser.add_argument("--skip-images", action="store_true", help="Do not download AIA images")
    parser.add_argument("--force-images", action="store_true", help="Re-fetch all AIA images")
    args = parser.parse_args()

    started = time.time()
    if not args.skip_goes:
        rows = download_goes()
        manifest_path = GOES_RAW / "goes_manifest.json"
        manifest_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        total_mb = sum(row["bytes"] for row in rows) / 1e6
        fresh = sum(1 for row in rows if row["status"] == "downloaded")
        print(f"GOES-15 XRS: {len(rows)} monthly files, {total_mb:.1f} MB ({fresh} downloaded)")

    if not args.skip_images:
        manifest = ensure_gallery(force=args.force_images)
        events = manifest["events"]
        n_images = sum(len(event["images"]) for event in events)
        processed = (
            sum(meta["bytes"] for event in events for meta in event["images"].values())
            + manifest["hero"]["bytes"]
        )
        print(
            f"SDO/AIA: {len(events)} gallery events, {n_images} channel JPEGs + hero composite, "
            f"{processed / 1e6:.2f} MB processed "
            f"({len(manifest['downloaded_raw'])} raw PNGs fetched)"
        )
        print(f"raw images directory: {IMAGES_RAW}")

    print(f"Done in {time.time() - started:.1f} s")


if __name__ == "__main__":
    main()
