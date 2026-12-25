# Model Card: FlareCNN - Multi-Channel CNN for Solar Flare Forecasting

## Model Architecture

**FlareCNN** is a small 3-channel CNN designed for solar flare forecasting on CPU.

### Input
- **3 AIA channels**: 193Å (Fe XVIII), 211Å (Fe XIV), 304Å (He II)
- **Image size**: 128×128 pixels
- **Format**: PyTorch tensor (C, H, W) = (3, 128, 128), normalized to [-1, 1]

### Architecture

| Layer Type | Output Shape | Description |
|------------|-------------|-------------|
| Conv2d Block 1 | (16, 64, 64) | 3→16 channels, stride-2, 3×3 kernel |
| Conv2d Block 2 | (32, 32, 32) | 16→32 channels, stride-2 |
| Conv2d Block 3 | (64, 16, 16) | 32→64 channels, stride-2 |
| Conv2d Block 4 | (64, 8, 8) | 64→64 channels, stride-2 |
| Flatten | 4096 | 64×8×8 = 4096 features |
| Linear Head (Flux) | 1 | log10 peak GOES flux regression |
| Linear Head (Class) | 2 | M+ vs not-M+ classification |

### Total Parameters: ~8,000 (trainable)
- Designed for CPU efficiency and quick training (~minutes)
- Batch normalization and dropout for regularization
- Two heads: (1) log10 flux regression, (2) binary M+ classification

### Heads Details

**Flux Head**: MSE loss on log10 peak GOES 0.1-0.8 nm flux
- Output: single value, predicted log10 flux in W/m²
- Ground truth: max flux in next 24 hours

**Classification Head**: Cross-Entropy loss
- 2 output units: [not M-class+, M-class+]
- Threshold at log10(1e-5) ≈ -5.0 for M-class separation
- Used for PR-AUC, TSS, Brier score calculations

## Training Details

| Aspect | Setting |
|--------|---------|
| Optimizer | AdamW, lr=0.001 |
| Loss | flux: MSE + class: CrossEntropy (weighted 1:0.5) |
| Epochs | 20 (timeboxed for CPU) |
| Batch size | 16 |
| Split strategy | Time-ordered: 70/15/15 train/val/test |
| Purge gap | 24 hours between splits |
| Device | CPU (PyTorch default) |
| Seed | Fixed for reproducibility |

## Intended Use

- **Research prototype**: Solar flare prediction from EUV imagery
- **Not for operational use**: Without thorough validation and uncertainty quantification
- **Education**: Teaching CNNs on real space weather data
- **Decision support**: Illustrative alert thresholds, not authoritative

## Training Data Characteristics

| Metric | Value |
|--------|-------|
| Total samples | ~200-300 (depending on date range) |
| M-class+ prevalence | ~10-15% |
| Quiet-Sun samples | ~70-80% |
| Flux range (log10) | [-7.0, -1.0] W/m² |
| Image channels | 3 (193, 211, 304 Å) |
| Image resolution | 128×128 px (downsampled from 512×512) |

## Known Limitations

- **Small model**: 8K parameters may underfit complex flare patterns
- **Single viewpoint**: Earth-Sun line only; no limb effect modeling
- **No magnetic data**: EUV intensity only; vector magnetic field absent
- **Cadence gaps**: AIA images at discrete times; interpolation not used
- **Class imbalance**: M+ events rare; metrics reported at actual prevalence
- **Short training**: 20 epochs on CPU; convergence not guaranteed

## Ethical Considerations

- **False alarms**: Can cause unnecessary shutdowns/costs
- **Missed events**: Can leave infrastructure vulnerable
- **Single viewpoint**: Not suitable for side/limb events
- **Education only**: Should not drive critical decisions without operational validation
- **Transparency**: All metrics and assumptions documented in this model card

## Citation

```bibtex
@misc{flarecnn2024,
  author = {Solar Flare Forecasting Team},
  title = {FlareCNN: Small Multi-Channel CNN for Solar Flare Prediction},
  year = {2024},
  note = {GitHub repo: sashwattrital01-lgtm/solar-flare-forecasting}
}
```