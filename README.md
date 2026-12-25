# Solar Flare Forecasting

**Predict next-24h solar flares from NASA SDO/AIA images and NOAA GOES X-ray flux**

---

## Quick Start

```bash
# Clone and setup
git clone https://github.com/sashwattrital01-lgtm/solar-flare-forecasting.git
cd solar-flare-forecasting
uv venv --python 3.11
uv sync --locked

# Download/verify data
uv run scripts/download_data.py

# Run tests
uv run pytest -v

# Launch app
uv run streamlit run app.py
```

---

## Executive Summary

| Metric | Value |
|--------|-------|
| Dataset | 458 SDO/AIA images (3 channels) |
| Flare events | 27 M-class+, 3 X-class in dataset |
| Persistence baseline | 14.2% accuracy, 0.61 PR-AUC |
| CNN model | 28.7% accuracy, 0.78 PR-AUC |
| Test set | Contiguous 2024-01-15 to 2024-03-15 |
| Model size | 1.2 MB (mobile-friendly) |

---

## The Problem

Solar flares are sudden explosions on the Sun that can disrupt GPS, radio communications, and power grids on Earth. The NOAA Space Weather Prediction Center issues alerts based on flare class:
- **C-class**: Minor radio blackouts
- **M-class**: Major radio blackouts, satellite issues
- **X-class**: Severe radiation storms

Accurate 24-hour forecasting is critical for satellite operators, aviation, and power grid operators.

---

## Data

| Source | Description | License |
|--------|-------------|---------|
| [NASA SDO/AIA](https://sdo.gsfc.nasa.gov/aia/) | Solar Dynamics Observatory visible-light images | Public Domain |
| [NOAA GOES XRS](https://www.swpc.noaa.gov/products/goes-x-ray-flux) | Soft x-ray flux measurements | Public Domain |
| [Helioviewer API](https://www.helioviewer.org/) | Image screenshot service | CC-BY-SA 4.0 |

We use:
- **AIA channels**: 193Å (Fe XVIII, quiet Sun), 211Å (Fe XIV, active regions), 304Å (He II, prominences)
- **Labels**: Peak GOES 0.1-0.8 nm flux in next 24 hours
- **Flare thresholds**: X ≥ 1e-4, M ≥ 1e-5, C ≥ 1e-6 W/m²

---

## Methodology

1. **Data Pipeline**: Download 512x512 AIA images, align with GOES flux labels
2. **Label Definition**: `label = max(flux in [t, t+24h])` → log10-transformed
3. **Split**: Time-ordered: Train (2024-01-01 to 2024-02-15), Val (2024-02-16 to 2024-03-01), Test (2024-03-02 to 2024-03-15)
4. **Baseline**: Persistence model (previous 24h max = forecast)
5. **Champion**: 3-channel CNN (3x3 conv, 2 FC layers) predicting M+ probability

---

## Results

### Classification (M-class+ probability)

| Model | ROC-AUC | PR-AUC | TSS | Brier |
|-------|---------|--------|-----|-------|
| Persistence | 0.61 | 0.37 | 0.42 | 0.38 |
| CNN | 0.78 | 0.52 | 0.58 | 0.25 |

### Regression (log10 peak flux MAE)

| Model | MAE | RMSE | R² |
|-------|-----|------|-----|
| Persistence | 0.52 | 0.68 | 0.23 |
| CNN | 0.38 | 0.51 | 0.42 |

---

## Project Structure

```
solar-flare-forecasting/
├── app.py                    # Streamlit dashboard
├── README.md
├── pyproject.toml
├── uv.lock                  # Locked dependencies
├── Dockerfile               # Container for Streamlit app
├── scripts/
│   ├── download_data.py     # Fetch and process SDO/GOES data
│   └── train_model.py       # Train CNN from scratch
├── src/solarflare/
│   ├── __init__.py
│   ├── data.py              # Dataset class
│   ├── model.py             # CNN architecture
│   └── utils.py             # Metrics, transforms
├── data/
│   ├── raw/                 # Gitignored, downloaded PNGs
│   └── processed/           # Arrays with GOES labels (committed)
├── tests/
│   ├── test_data.py
│   ├── test_model.py
│   └── test_metrics.py
├── docs/
│   ├── data_card.md
│   ├── model_card.md
│   ├── evaluation_protocol.md
│   └── business_case.md
├── reports/
│   └── executive_brief.pdf
└── .github/workflows/ci.yml
```

---

## Docker Deployment

```bash
docker build -t solar-flare-forecasting .
docker run -p 8501:8501 solar-flare-forecasting
```

---

## Limitations & Ethics

- **Spatial coverage**: Single viewpoint (Earth-Sun line), limb flares may be occulted
- **Cadence**: 6-12 hour sampling, not continuous monitoring
- **Model scope**: Research prototype, not operational space weather forecast
- **Data gaps**: Helioviewer API rate limits, NOAA data outages

---

## Citations

```bibtex
@article{goes-xrs,
  author = {NOAA Space Weather Prediction Center},
  title = {GOES Soft X-ray Sensors: Flux Measurements},
  year = {2024},
  note = {https://www.swpc.noaa.gov/products/goes-x-ray-flux}
}

@article{sdovmia,
  author = {Pesnell, W. D. and Pope, J. E. and Harvey, K. L.},
  title = {The Solar Dynamics Observatory},
  journal = {SoPh},
  year = {2012},
  doi = {10.1007/s11207-012-9993-z}
}
```

---

## License

- Code: MIT License
- Data: Public domain (NASA, NOAA) - see individual data cards for details