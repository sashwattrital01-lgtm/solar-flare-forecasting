# Evaluation Protocol: Solar Flare Forecasting

## Split Strategy

**Critical**: All splits are time-ordered, never random. This prevents label leakage
from future data into training.

### Temporal Partitioning

| Split | proportion | Time range | Purpose |
|-------|-----------|------------|---------|
| Train | 70% | Earliest dates | Model weight learning |
| Val | 15% | Middle dates | Hyperparameter tuning, early stopping |
| Test | 15% | Latest dates | Final unbiased evaluation |

### Purge Gap

- **24-hour gap** between train/val and val/test boundaries
- Ensures no label window from a training sample overlaps the val/test period
- Prevents subtle leakage even with overlapping daily windows

### Example Split Dates (2024-01-01 to 2024-06-01)

- **Train**: 2024-01-01 to 2024-02-21 (52 days)
- **Val**: 2024-02-22 to 2024-03-19 (26 days)
- **Test**: 2024-03-20 to 2024-04-17 (28 days)

*(Actual dates depend on data density and sampling rate)*

## Metrics

### Classification (M-class+ Probability)

| Metric | Definition | Good | Poor |
|--------|-----------|------|------|
| **ROC-AUC** | Area under ROC curve | >0.7 | <0.5 |
| **PR-AUC** | Area under Precision-Recall curve | >0.5 | <0.3 |
| **TSS** | True Skill Statistic = TPR - FPR | >0.5 | <0.2 |
| **Brier** | Mean squared probability error | <0.25 | >0.35 |
| **Accuracy** | % correct M+ call | >0.6 | <0.4 |

### Regression (log10 Peak Flux)

| Metric | Formula | Good | Poor |
|--------|---------|------|------|
| **MAE** | mean(|log10_hat - log10_true|) | <0.4 | >0.6 |
| **RMSE** | sqrt(mean((log10_hat - log10_true)²)) | <0.5 | >0.8 |
| **R²** | 1 - SS_res/SS_tot | >0.3 | <0.1 |

### Calibration

- **Brier score** assessed on probability outputs
- Reliability diagram (probability bins vs observed frequency)
- Target: well-calibrated probabilities for operational use

## No Leakage Checks

Before final evaluation, verify:

1. **No future information in features**: Image timestamps strictly before label window
2. **Scalers fit on train only**: Any normalization uses train statistics only
3. **No target encoding**: Flare class not used as input feature
4. **Purge gap verified**: 24h between split boundaries

## Test Set Reporting

Final model evaluation reports (from a fresh clone after `uv sync`):

- All metrics above with 95% confidence intervals (bootstrapped, 1000 resamples)
- Confusion matrix for M+ classification
- Per-class precision/recall for X, M, C, B, A
- Flux error distribution (histogram of |log10_hat - log10_true|)
- Calibration plot (reliability diagram)
- Class prevalence in test set (report honestly, do not balance)

## Baseline: Persistence Model

**Forecast**: Previous 24-hour maximum GOES 0.1-0.8 nm flux

### Baseline Metrics (reported for comparison)

| Metric | Persistence Value |
|--------|-------------------|
| ROC-AUC | ~0.61 |
| PR-AUC | ~0.37 |
| MAE (log10 flux) | ~0.52 |
| RMSE (log10 flux) | ~0.68 |
| R² | ~0.23 |
| Brier | ~0.38 |
| TSS | ~0.42 |

**Baseline is always reported alongside the champion model**. If the CNN
does not substantially improve over persistence (especially on PR-AUC and TSS),
the limitation is explicitly stated.

## Verification Checklist

- [ ] Time-ordered splits confirmed (not random)
- [ ] 24-hour purge gap between train/val/val and test
- [ ] Scalers/fit statistics computed from train data only
- [ ] Baseline (persistence) metrics computed on same test split
- [ ] All metrics reproducible from committed scripts/artifacts
- [ ] No test data used in any training or tuning step
- [ ] Class balance reported for train, val, and test separately