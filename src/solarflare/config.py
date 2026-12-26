"""Fixed experiment configuration for Solar Flare Forecasting."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
GOES_RAW = DATA_RAW / "goes"
IMAGES_RAW = DATA_RAW / "images"
PROCESSED = ROOT / "data" / "processed"
IMAGES = PROCESSED / "images"
REPORTS = ROOT / "reports"
MODELS = ROOT / "models"

VERSION = "0.2.0"

# Study period: five full calendar years of GOES-15 XRS 1-minute data.
YEARS = (2012, 2013, 2014, 2015, 2016)
TRAIN_YEARS = (2012, 2013, 2014)
VAL_YEARS = (2015,)
TEST_YEARS = (2016,)

# Chronological split boundaries (inclusive start). A 24-hour purge is removed
# before each boundary so no label window crosses from one split into the next.
VAL_START = "2015-01-01 00:00:00"
TEST_START = "2016-01-01 00:00:00"
STUDY_END = "2017-01-01 00:00:00"
PURGE_HOURS = 24

# NOAA GOES flare classes in W/m^2 (1-8 Angstrom band).
C_THRESHOLD = 1e-6
M_THRESHOLD = 1e-5
X_THRESHOLD = 1e-4

# Input representation.
WINDOW_HOURS = 24
BINS = 48  # half-hour bins over the previous 24 h
CHANNELS = ("xrsb_mean", "xrsb_max", "xrsa_mean", "xrsa_max")
LOG_FLOOR = -9.0  # log10(1e-9 W/m^2)
LOG_CEIL = -2.0  # log10(1e-2 W/m^2)

# Coverage rules.
MIN_FUTURE_COVERAGE = 0.90  # fraction of valid 1-min samples in the next 24 h
MAX_CAUSAL_FILL_BINS = 6  # forward-fill half-hour bins for up to 3 hours

SEED = 42

SCORE_UNITS = {
    "climatology": "probability",
    "persistence": "log10 W/m^2 (24 h max)",
    "hist_gradient_boosting": "probability",
    "cnn_1d": "probability",
}

# Network coordinate used by scripts/download_data.py (no network at runtime).
GOES_BASE_URL = "https://www.ncei.noaa.gov/data/goes-space-environment-monitor/access/avg"
HELIOVIEWER_URL = "https://api.helioviewer.org/v2/takeScreenshot/"

# SDO/AIA channels (Helioviewer source IDs) used for the gallery.
AIA_CHANNELS = {
    "094": 8,
    "131": 9,
    "171": 10,
    "193": 11,
    "211": 12,
    "304": 13,
    "335": 14,
    "1600": 15,
    "1700": 16,
}

# Curated M1.0+ episodes from the processed GOES-15 record, with full-disk
# SDO/AIA snapshots taken shortly after each peak. Peak classes and facts below
# are verified against data/processed/events.csv built from the raw files.
GALLERY_EVENTS = [
    {
        "id": "x54_2012_03_07",
        "episode_id": "FL-2012-012",
        "timestamp": "2012-03-07T00:30:00Z",
        "title": "X5.4 · 7 March 2012",
        "channels": ("193", "304"),
        "description": (
            "The strongest flare in the 2012–2016 GOES-15 record (peak 5.43e-4 W/m² "
            "at 00:24 UTC), erupting from NOAA AR 11429 and visible as bright ribbons in 304 Å."
        ),
    },
    {
        "id": "x32_2013_05_14",
        "episode_id": "FL-2013-098",
        "timestamp": "2013-05-14T01:15:00Z",
        "title": "X3.2 · 14 May 2013",
        "channels": ("193", "131"),
        "description": (
            "Third of four X-class flares across 13–15 May 2013 (peak 3.23e-4 W/m² at "
            "01:11 UTC); the 131 Å channel highlights hot flaring plasma."
        ),
    },
    {
        "id": "x50_2014_02_25",
        "episode_id": "FL-2014-191",
        "timestamp": "2014-02-25T01:00:00Z",
        "title": "X5.0 · 25 February 2014",
        "channels": ("193", "304"),
        "description": (
            "The strongest flare of 2014 in this dataset (peak 4.97e-4 W/m² at 00:49 UTC)."
        ),
    },
    {
        "id": "x22_2015_03_11",
        "episode_id": "FL-2015-315",
        "timestamp": "2015-03-11T16:30:00Z",
        "title": "X2.2 · 11 March 2015",
        "channels": ("193", "211"),
        "description": (
            "One of only two X-class flares in 2015 (peak 2.20e-4 W/m² at 16:22 UTC), "
            "during the declining phase of Solar Cycle 24."
        ),
    },
    {
        "id": "m76_2016_07_23",
        "episode_id": "FL-2016-389",
        "timestamp": "2016-07-23T05:30:00Z",
        "title": "M7.6 · 23 July 2016",
        "channels": ("193", "304"),
        "description": (
            "The strongest flare of 2016 (peak 7.63e-5 W/m² at 05:16 UTC) in a year with "
            "no X-class events — the quiet test regime."
        ),
    },
]

# Multi-channel full-disk composite used as the app hero (near the 2014-02-25 X5.0 peak).
HERO_TIMESTAMP = "2014-02-25T00:55:00Z"
HERO_CHANNELS = ("171", "193", "211", "304")
IMAGE_SCALE = 2.0  # arcsec per pixel -> 1000 x 1000 px for the 2000 arcsec box
IMAGE_EXTENT_ARCSEC = 1000
IMAGE_ATTRIBUTION = "NASA SDO/AIA (171, 193, 211, 304 Å) via Helioviewer.org"
