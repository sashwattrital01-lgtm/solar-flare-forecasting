# Data Card: Solar Flare Forecasting Dataset

## Source Data

| Source | Description | License |
|--------|-------------|---------|
| [NASA SDO/AIA](https://sdo.gsfc.nasa.gov/aia/) | Solar Dynamics Observatory Atmospheric Imaging Array images | Public Domain |
| [NOAA SWPC](https://www.swpc.noaa.gov/) | GOES X-ray Flux Sensor measurements | Public Domain |
| [Helioviewer.org](https://www.helioviewer.org/) | Screenshot API for AIA image generation | CC-BY-SA 4.0 |

## Dataset Composition

- **Images**: SDO/AIA 512x512 PNGs in 3 channels:
  - AIA 193Å (Fe XVIII, ~1.5 MK, active regions)
  - AIA 211Å (Fe XIV, ~2.0 MK, active regions)
  - AIA 304Å (He II, ~0.05 MK, prominences/quiet Sun)
- **Labels**: NOAA GOES 0.1-0.8 nm soft X-ray flux
- **Label horizon**: Maximum flux in 24 hours after image timestamp
- **Log10 transform**: Applied because flux spans 5 orders of magnitude (1e-7 to 1e-2 W/m²)
- **Flare classes**: A (≥1e-7), B (≥1e-6), C (≥1e-5), M (≥1e-4), X (≥1e-3) W/m²

## Processed Artifact

- **File**: `data/processed/solar_flare_samples.npz`
- **Format**: Compressed NumPy `.npz`
- **Contents**:
  - `images`: float32 tensor of shape (N, 3, 128, 128), normalized to [-1, 1]
  - `labels`: float32 array of shape (N,), log10 peak flux in W/m²
  - `flare_classes`: int64 array of shape (N,), class index 0-4 (A-B-C-M-X)
  - `timestamps`: string array of ISO-format timestamps

- **Metadata**: `data/processed/metadata.json`
  - Includes: n_samples, image_shape, channels, label_horizon_hours,
    flare_thresholds, date_range, n_m_plus, timestamp_min/max

## Data Range

- **Date range**: 2024-01-01 to 2024-06-01 (configurable)
- **Sampling**: ~1 sample per day (selected dates with both AIA imagery and GOES data)
- **Total samples**: Varies by date range; typically 100-300 samples
- **M-class+ prevalence**: ~10-15% (depends on solar cycle phase)

## Known Limitations

- **Spatial coverage**: Single Earth-viewing perspective only
- **Cadence**: AIA images not available at every timestamp; gaps exist
- **Missing data**: Some AIA channels may have quality flags or gaps
- **Label uncertainty**: GOES flux measured from L1 point; ~30-60 min light travel time
- **No magnetograms**: EUV intensity only; vector magnetic field not included

## Citations

```bibtex
@article{sdovmia,
  author = {Pesnell, W. D. and Tomczyk, S. and DeForest, C. E.},
  title = {The Solar Dynamics Observatory (SDO)},
  journal = {SoPh},
  year = {2012},
  doi = {10.1007/s11207-012-9993-z}
}

@article{goesxrs,
  author = {Acton, L. W. and {et al.}},
  title = {GOES X-ray Sensor (XRS) observations},
  journal = {Space Weather},
  year = {2015},
  note = {NOAA SWPC official data}
}
```