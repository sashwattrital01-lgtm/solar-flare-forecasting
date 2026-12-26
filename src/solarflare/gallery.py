"""SDO/AIA full-disk gallery images fetched from the Helioviewer screenshot API.

Raw PNGs stay in the gitignored ``data/raw/images`` directory. Committed JPEGs
in ``data/processed/images`` are generated from them so the offline Streamlit
app, PDF and tests only read local files.
"""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from PIL import Image

from solarflare.config import (
    GALLERY_EVENTS,
    HELIOVIEWER_URL,
    HERO_CHANNELS,
    HERO_TIMESTAMP,
    IMAGE_ATTRIBUTION,
    IMAGE_EXTENT_ARCSEC,
    IMAGE_SCALE,
    IMAGES,
    IMAGES_RAW,
)

USER_AGENT = "solar-flare-forecasting/0.1 (offline portfolio research; Helioviewer API)"
JPEG_QUALITY = 90
HERO_QUALITY = 88


def screenshot_url(timestamp: str, channel: str) -> str:
    """Helioviewer screenshot URL for a single AIA channel, full-disk 1000 px frame."""
    layers = f"[SDO,AIA,AIA,{channel},1,100]"
    extent = IMAGE_EXTENT_ARCSEC
    raw = (
        f"{HELIOVIEWER_URL}?date={timestamp}&imageScale={IMAGE_SCALE}"
        f"&layers={layers}&x1=-{extent}&y1=-{extent}&x2={extent}&y2={extent}"
        "&display=true&watermark=false"
    )
    return urllib.parse.quote(raw, safe=":/?&=[],-")


def fetch_png(url: str, path: Path, retries: int = 3, timeout: int = 120) -> None:
    """Download a PNG to ``path`` with small retries; validates the PNG header."""
    path.parent.mkdir(parents=True, exist_ok=True)
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                data = response.read()
            if not data.startswith(b"\x89PNG\r\n\x1a\n"):
                raise ValueError(f"Helioviewer returned a non-PNG response ({len(data)} bytes)")
            path.write_bytes(data)
            return
        except Exception as exc:  # noqa: BLE001 - retry network/API failures
            last_error = exc
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Failed to download {url}: {last_error}")


def convert_to_jpeg(source: Path, dest: Path, quality: int = JPEG_QUALITY) -> dict:
    """Convert a raw RGBA PNG into an RGB JPEG; returns size and byte metadata."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(source) as image:
        rgb = image.convert("RGB")
        rgb.save(dest, format="JPEG", quality=quality, subsampling=1, optimize=True)
        width, height = rgb.size
    return {"file": dest.name, "width": width, "height": height, "bytes": dest.stat().st_size}


def _luminance(array: np.ndarray) -> np.ndarray:
    return 0.299 * array[..., 0] + 0.587 * array[..., 1] + 0.114 * array[..., 2]


def build_composite(raw_dir: Path, dest: Path, timestamp: str = HERO_TIMESTAMP) -> dict:
    """Load the four hero raw PNGs and write the blended multi-channel composite.

    Channel mix (luminance, clipped to [0, 1]):
      R = 0.95*304 + 0.45*193 + 0.25*171
      G = 0.85*171 + 0.40*193 + 0.15*304
      B = 0.85*211 + 0.25*193 + 0.20*171
    """
    arrays: dict[str, np.ndarray] = {}
    sources: dict[str, str] = {}
    for channel in HERO_CHANNELS:
        path = raw_dir / f"hero_{channel}.png"
        with Image.open(path) as image:
            arrays[channel] = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
        sources[channel] = screenshot_url(timestamp, channel)
    sha = {ch: _luminance(arr) for ch, arr in arrays.items()}
    rgb = np.stack(
        [
            np.clip(0.95 * sha["304"] + 0.45 * sha["193"] + 0.25 * sha["171"], 0.0, 1.0),
            np.clip(0.85 * sha["171"] + 0.40 * sha["193"] + 0.15 * sha["304"], 0.0, 1.0),
            np.clip(0.85 * sha["211"] + 0.25 * sha["193"] + 0.20 * sha["171"], 0.0, 1.0),
        ],
        axis=-1,
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    image = Image.fromarray((rgb * 255.0 + 0.5).astype(np.uint8), mode="RGB")
    image.save(dest, format="JPEG", quality=HERO_QUALITY, subsampling=1, optimize=True)
    return {
        "timestamp": timestamp,
        "channels": list(HERO_CHANNELS),
        "image": dest.name,
        "width": image.width,
        "height": image.height,
        "bytes": dest.stat().st_size,
        "blend": (
            "R=0.95*304+0.45*193+0.25*171; "
            "G=0.85*171+0.40*193+0.15*304; "
            "B=0.85*211+0.25*193+0.20*171 (per-channel luminance, clipped)"
        ),
        "sources": sources,
    }


def ensure_hero(force: bool = False, raw_dir: Path = IMAGES_RAW, out_dir: Path = IMAGES) -> dict:
    """Fetch (if needed) the four hero channels and rebuild the composite."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    downloaded = []
    for channel in HERO_CHANNELS:
        raw_path = raw_dir / f"hero_{channel}.png"
        if force or not raw_path.exists():
            fetch_png(screenshot_url(HERO_TIMESTAMP, channel), raw_path)
            downloaded.append(raw_path.name)
    hero = build_composite(raw_dir, out_dir / "hero_composite.jpg")
    hero["downloaded_raw"] = downloaded
    return hero


def ensure_gallery(
    events: list[dict] = GALLERY_EVENTS,
    force: bool = False,
    raw_dir: Path = IMAGES_RAW,
    out_dir: Path = IMAGES,
) -> dict:
    """Download all gallery full-disk snapshots, convert to JPEG and write manifest."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    downloaded: list[str] = []
    for event in events:
        images = {}
        for channel in event["channels"]:
            stem = f"{event['id']}_{channel}"
            raw_path = raw_dir / f"{stem}.png"
            url = screenshot_url(event["timestamp"], channel)
            if force or not raw_path.exists():
                fetch_png(url, raw_path)
                downloaded.append(raw_path.name)
            meta = convert_to_jpeg(raw_path, out_dir / f"{stem}.jpg")
            meta["source_url"] = url
            images[channel] = meta
        entries.append(
            {
                "id": event["id"],
                "episode_id": event.get("episode_id"),
                "timestamp": event["timestamp"],
                "title": event["title"],
                "description": event["description"],
                "channels": list(event["channels"]),
                "images": images,
            }
        )
    hero = ensure_hero(force=force, raw_dir=raw_dir, out_dir=out_dir)
    manifest = {
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": "NASA Solar Dynamics Observatory (SDO) Atmospheric Imaging Assembly (AIA)",
        "provider": "Helioviewer.org screenshot API v2 (single-channel full-disk frames)",
        "attribution": IMAGE_ATTRIBUTION,
        "hero": hero,
        "events": entries,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    manifest["downloaded_raw"] = downloaded
    return manifest


def load_gallery(images_dir: Path = IMAGES) -> dict:
    """Load the committed gallery manifest; returns empty structures if absent."""
    path = images_dir / "manifest.json"
    if not path.exists():
        return {"hero": None, "events": []}
    return json.loads(path.read_text(encoding="utf-8"))
