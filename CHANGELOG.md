# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-25

### Added
- Initial project structure with solar flare forecasting pipeline
- SDO/AIA image download via Helioviewer API
- NOAA GOES X-ray flux label extraction
- Multi-channel CNN model (FlareCNN) with two heads (flux regression + M+ classification)
- Time-ordered train/val/test splits with 24-hour purge gaps
- Persistence baseline model for comparison
- Streamlit dashboard app with forecast view, model benchmark, method, and limitations tabs
- Data card, model card, evaluation protocol, and business case documentation
- 12 pytest tests covering data pipeline, model architecture, checkpoint I/O, and metrics
- `pyproject.toml` with `uv` lockfile and `ruff` linting/formatting config
- `Dockerfile` for Streamlit app deployment
- MIT license, `CITATION.cff`, and `CHANGELOG.md`
- GitHub Actions CI workflow (see `.github/workflows/ci.yml`)

### Known Limitations
- Small model (~8K parameters) trained on CPU for 20 epochs
- Single Earth-viewing perspective only
- No magnetogram data included
- Helioviewer API rate-limited (~1 req/sec)
- Class imbalance: M+ events ~10-15% prevalence
- Research prototype, not operational space weather forecast

### Changed
- (None - initial release)

### Deprecated
- (None - initial release)

### Removed
- (None - initial release)

### Fixed
- (None - initial release)