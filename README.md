# Helioscope · Solar Flare Forecasting

[![CI](https://github.com/sashwattrital01-lgtm/solar-flare-forecasting/actions/workflows/ci.yml/badge.svg)](https://github.com/sashwattrital01-lgtm/solar-flare-forecasting/actions/workflows/ci.yml) · [Executive brief](reports/solar_flare_forecasting_executive_brief.pdf) · [Data card](docs/data_card.md) · [Evaluation](docs/evaluation_protocol.md)

**A simple measure of yesterday’s X-ray peak warned of 11 of 13 major flare episodes in 2016.** I compared that rule with boosted trees and a one-dimensional neural network. The CNN ranked hours slightly better by ROC-AUC, but the recent peak gave better average precision and F1.

![Helioscope showing a historical solar image and results from the GOES-15 forecast replay](docs/assets/dashboard.png)

## What counted as a hit?

Each full hour asks whether the next 24 hours will contain a measured long-channel GOES-15 X-ray flux of at least 0.00001 W/m². Of 7,638 eligible test hours, 280 had a positive outcome. An episode can appear in many overlapping forecast windows.

| Model | ROC-AUC | Average precision | Recall | F1 | Episodes warned | False alert runs |
|---|---:|---:|---:|---:|---:|---:|
| Training base rate | .500 | .037 | 1.000 | .071 | 13/13 | 255 |
| Previous 24-hour maximum | .913 | .346 | .718 | .393 | 11/13 | 19 |
| Gradient boosting | .888 | .196 | .379 | .276 | 10/13 | 83 |
| 1D CNN | .919 | .232 | .389 | .311 | 10/13 | 32 |

I froze the cuts on 2015. Persistence flagged 742 test hours, of which 541 were false positives. Only 19 whole runs missed every eligible pre-event window. These measures answer different questions. See [hourly scores](reports/predictions.npz), [metrics](reports/metrics.json) and the [decision memo](docs/business_case.md).

## Run the offline app

```sh
uv sync --locked --python 3.11 --extra dev
uv run --locked streamlit run app.py
```

Open [localhost](http://127.0.0.1:8501). In **Light-curve explorer**, enter a UTC date and hour or browse the curated eruptions. **Forecast lab** compares thresholds, shows which episodes received a warning and exports the times and lead hours as CSV. Turning off the fixed cut enables hypothetical replay. Test-year changes are exploratory.

```sh
docker build -t helioscope .
docker run --rm -p 127.0.0.1:8501:8501 helioscope
```

## Reproduce the benchmark

The processed snapshot and fitted weights are included. To rebuild them from the public archives, run the following in order. Downloading the 60 monthly files and optional gallery needs internet access. Use `--skip-images` to retain the committed gallery.

```sh
uv run --locked python scripts/download_data.py
uv run --locked python scripts/build_dataset.py
uv run --locked python scripts/train_models.py
uv run --locked python scripts/make_report.py
uv run --locked --extra dev pytest
```

The [pipeline](src/solarflare/) leaves missing minutes unfilled, uses only past measurements as inputs and removes 24 decision hours before each split boundary. Training covers 2012–2014, validation covers 2015 and testing covers 2016. The [model card](docs/model_card.md) describes the learned models, baselines and checkpoint selection. Rebuilding on a different platform may change floating point scores.

## Sources and scope

- [NOAA NCEI GOES-15 XRS](https://www.ncei.noaa.gov/data/goes-space-environment-monitor/access/avg/) supplies all forecast inputs and targets. The [source manifest](data/processed/source_manifest.json) gives exact files and checksums.
- NASA SDO/AIA imagery via [Helioviewer](https://helioviewer.org/) is visual context only. See [image provenance](data/processed/images/manifest.json).
- [MIT](LICENSE) covers the code. Source agencies retain their own image and data usage terms. See [CITATION.cff](CITATION.cff).

This is an independent historical study with a short, quiet test period and no X-class test events. It does not establish operational reliability.
