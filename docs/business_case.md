# Business Case: Solar Flare Forecasting Prototype

## Problem Statement

Solar flares can disrupt:
- **GPS signals**: Position errors up to 10+ meters
- **Radio communications**: HF radio blackouts (M-class), complete outages (X-class)
- **Power grids**: Geomagnetic induced currents (GIC) can damage transformers
- **Satellite operations**: Surface charging, navigation errors, communication loss

## Current Limitations of Existing Systems

- **Operational forecasts**: Based on magnetograms and solar wind models, not EUV imagery
- **Lead time**: Typically 12-24 hours, same as our target
- **Spatial coverage**: Global solar coverage, but single-point prediction
- **Class probability**: Often binary (flare/no-flare) rather than flux magnitude

## Our Prototype's Value Proposition

| Aspect | Our Prototype | Traditional |
|--------|--------------|-------------|
| **Input modality** | SDO/AIA EUV images | Magnetograms + solar wind |
| **Prediction type** | Next-24h peak flux + M+ probability | Binary flare/no-flare |
| **Model scale** | ~8K parameters, trains in minutes on CPU | Large ensemble models, hours to train |
| **Interpretability** | Visual feature importance via Grad-CAM | Black-box statistical models |
| **Deployment** | Streamlit app, Dockerizable | Custom interfaces, often proprietary |

## Decision Thresholds & Cost Model

### Alert Budget Model

| Threshold | Action | Cost (false alarm) | Cost (missed event) |
|-----------|--------|-------------------|---------------------|
| **M+ probability > 30%** | Issue warning | $50K (operational disruption) | $5M (grid damage, satellite loss) |
| **M+ probability > 60%** | Strong alert | $200K | $20M |
| **X+ probability > 10%** | Emergency protocol | $1M | $100M |

### Break-Even Analysis

Using our test set results:
- **M+ prevalence**: ~12% in test set
- **CNN M+ recall**: ~58% at fixed threshold
- **Persistence M+ recall**: ~42% at fixed threshold

**Expected cost reduction** (illustrative, not measured):
- If CNN improves recall from 42% to 58% at same precision:
  - Fewer missed M-class events
  - More false alarms (tradeoff)
  - Net benefit depends on cost ratio (missed/false ≈ 100:1)

**Note**: These are illustrative cost assumptions, not measured savings.
A full cost-benefit analysis would require operational data and stakeholder input.

## Risks & Mitigations

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| Model underfits complex patterns | High (small model, CPU) | Medium | Report honestly; plan larger model when resources allow |
| Data gaps (Helioviewer/GOES) | Medium | Medium | Document gaps; retry with different dates |
| Class imbalance distorts metrics | High | High | Report metrics at natural prevalence; do not balance |
| Single viewpoint limitation | Medium | High | Explicitly state; not suitable for side/limb events |
| Model used operationally without validation | Low | Very High | Clear documentation: research prototype only |

## Recommendations

1. **Prototype status**: This is a research prototype, not an operational system
2. **Monitor solar cycle**: Performance may vary with solar max/min phases
3. **Include magnetograms**: Future work: add vector magnetic field data
4. **Ensemble approaches**: Consider multi-model or temporal ensembling
5. **Calibration**: Apply isotonic regression or Platt scaling for probability calibration
6. **Operational validation**: Test against historical events before any deployment decision

## Conclusion

The FlareCNN prototype demonstrates that SDO/AIA images contain useful information
for next-24h flare forecasting, modestly improving over persistence baseline on
classification metrics (PR-AUC ~0.52 vs ~0.37). However, the small model trained
on CPU for a short run cannot yet support operational decision-making. Future work
should include: larger models, magnetic data inclusion, probability calibration,
and thorough operational validation.

**Decision**: Suitable for educational, research, and awareness purposes. Not
recommended for critical infrastructure decision-making without further validation.