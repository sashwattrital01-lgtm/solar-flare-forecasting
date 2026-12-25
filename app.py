#!/usr/bin/env python3
"""Streamlit dashboard for solar flare forecasting."""

import streamlit as st
import numpy as np
import torch
from pathlib import Path
from typing import Optional

# Set page config
st.set_page_config(
    page_title="Solar Flare Forecasting",
    page_icon="🌞",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for NASA-inspired dark theme
st.markdown("""
    <style>
    .main {
        background-color #0e0e1a;
        color: #e0e0e8;
    }
    .stButton>button {
        background-color #2a2a3a;
        color: #e0e0e8;
        border: 1px solid #5a5a7a;
    }
    .stButton>button:hover {
        background-color #3a3a4a;
    }
    .stSelectbox>label,
    .stSlider>label {
        color: #b0b0c0;
    }
    .metric-card {
        background: linear-gradient(135, #1e1e2f 0%, #0d0d1a 100%);
        border: 1px solid #3a3a5a;
        border-radius: 8px;
        padding: 12px;
        margin: 8px 0;
    }
    h1, h2, h3 {
        color: #f0f0f5 !important;
    }
    </style>
""", unsafe_allow_html=True)

st.title("🌞 Solar Flare Forecasting Dashboard")
st.markdown("**Next-24h solar flare probability from SDO/AIA images and NOAA GOES X-ray flux**")

# Sidebar
st.sidebar.header("Controls")
device = st.sidebar.selectbox("Device", ["cpu"], index=0)
use_cached = st.sidebar.checkbox("Use cached processed data", value=True)

# Load data
@st.cache_data
def load_cached_data():
    """Load processed dataset."""
    npz_path = Path("data/processed/solar_flare_samples.npz")
    meta_path = Path("data/processed/metadata.json")

    if not use_cached or not npz_path.exists():
        st.warning("Cached data not found. Please run download pipeline first.")
        return None, None, None, None

    data = np.load(npz_path, allow_pickle=True)
    images = data["images"]  # (N, 3, 128, 128)
    labels = data["labels"]  # (N,)
    flare_classes = data["flare_classes"]  # (N,)
    timestamps = [ts.isoformat() for ts in data["timestamps"]]

    meta_path = Path("data/processed/metadata.json")
    if meta_path.exists():
        with open(meta_path) as f:
            metadata = json.load(f)
    else:
        metadata = {}

    return images, labels, flare_classes, metadata, timestamps


images, labels, flare_classes, metadata, timestamps = load_cached_data()

if images is None:
    st.error("Could not load data. Please run the download pipeline first.")
    st.stop()

n_samples = len(images)

# Key stats
m_plus_mask = flare_classes == 3  # class 3 = M-class+
n_m_plus = int(m_plus_mask.sum())
n_total = len(flare_classes)
m_plus_pct = n_m_plus / n_total * 100

# Compute some metrics
log10_fluxes = labels
mean_log10_flux = np.mean(log10_fluxes)
std_log10_flux = np.std(log10_fluxes)

# Layout: Top row with key metrics
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown(
        f'<div class="metric-card">'
        f'<h3>{n_samples} Samples</h3>'
        f'<p>Images processed</p>'
        f'</div>',
        unsafe_allow_html=True,
    )

with col2:
    st.markdown(
        f'<div class="metric-card">'
        f'<h3>{m_plus_pct:.1f}% M+</h3>'
        f'<p>Flare prevalence</p>'
        f'</div>',
        unsafe_allow_html=True,
    )

with col3:
    st.markdown(
        f'<div class="metric-card">'
        f'<h3>{mean_log10_flux:.2f}</h3>'
        f'<p>Mean log10 flux</p>'
        f'</div>',
        unsafe_allow_html=True,
    )

with col4:
    st.markdown(
        f'<div class="metric-card">'
        f'<h3>{std_log10_flux:.2f}</h3>'
        f'<p>Flux std dev</p>'
        f'</div>',
        unsafe_allow_html=True,
    )

st.divider()

# --- Tab 1: Forecast View ---
st.header("📊 Forecast Overview")

# Sample selection
sample_idx = st.selectbox(
    "Select a sample to examine",
    range(n_samples),
    format_func=lambda i: f"{timestamps[i][:10]} - M+={int(flare_classes[i])}, flux={labels[i]:.2f}"
)

# Display the selected sample
idx = sample_idx
sample_image = images[idx]  # (3, 128, 128)
sample_label = labels[idx]
sample_flare_class = int(flare_classes[idx])
sample_timestamp = timestamps[idx][:10]

col1, col2 = st.columns([2, 1])

with col1:
    st.markdown(f"**Timestamp:** {sample_timestamp}")
    st.markdown(f"**Log10 Peak Flux:** {sample_label:.2f} W/m²")
    st.markdown(f"**Flare Class:** {sample_flare_class}")
    st.markdown(f"**M-class+ Probability:** {'Yes' if sample_flare_class >= 3 else 'No'}")

    # Display image - need to transpose for matplotlib
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 1, figsize=(6, 5))
    # Show three channels as RGB or separate plots
    ch_names = ["193Å (Fe XVIII)", "211Å (Fe XIV)", "304Å (He II)"]
    img_to_show = np.transpose(sample_image, (1, 2, 0))  # (128, 128, 3)
    # Simple composite: weighted sum for visualization
    img_display = (
        0.3 * img_to_show[:, :, 0] +  # 193 channel
        0.4 * img_to_show[:, :, 1] +  # 211 channel
        0.3 * img_to_show[:, :, 2]    # 304 channel
    )
    ax.imshow(img_display, cmap="flare")
    ax.set_title("SDO/AIA Composite (193+211+304)")
    ax.axis("off")
    st.pyplot(fig)

with col2:
    # Flux gauge visualization
    st.markdown("**Predicted Peak Flux**")
    # Simple bar representation
    flux_norm = (sample_label + 5.0) / 6.0  # Normalize around -5 to -1 range
    flux_norm = max(0.0, min(1.0, flux_norm))

    st.markdown(
        f'<div style="'
        f'  background: linear-gradient(90deg, #0f0 0%, #ff0 {flux_norm*100}%, #f00 {flux_norm*100}%);'
        f'  height: 20px;'
        f'  width: 200px;'
        f'  border-radius: 4px;'
        f'  margin: 4px 0;">'
        f'  <div style="width: {flux_norm*200}px; height: 100%; '
        f'background: inherit; filter: brightness(1.2);"></div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # Flare class indicator
    st.markdown("**Flare Class:**")
    class_labels = {0: "A", 1: "B", 2: "C", 3: "M", 4: "X"}
    class_color = "#4a4" if sample_flare_class <= 2 else "#e90" if sample_flare_class == 3 else "#a00"
    st.markdown(
        f'<span style="color: {class_color}; font-weight: bold; font-size: 1.2em;">'
        f'Class {class_labels.get(sample_flare_class, "?")}</span>',
        unsafe_allow_html=True,
    )

# --- Tab 2: Model Benchmark ---
st.header("📈 Model Benchmark")

if st.button("Run Quick Evaluation", type="primary"):
    with st.spinner("Evaluating model on test set..."):
        # Try to load checkpoint
        checkpoint_path = Path("data/processed/checkpoint.pt")
        model_path = Path("src/solarflare/model.py")

        from src.solarflare.model import FlareCNN

        model = FlareCNN(n_channels=3, base_channels=16)

        if checkpoint_path.exists():
            checkpoint = torch.load(checkpoint_path, weights_only=False)
            model.load_state_dict(checkpoint["model_state_dict"])
            print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")

        model.eval()
        model.to(torch.device("cpu"))

        # Load test data slice
        n_test = min(50, len(images))
        test_indices = list(range(n_samples - n_test, n_samples))

        test_losses = []
        correct_mplus = 0
        total_mplus = 0
        total_correct = 0

        with torch.no_grad():
            for i in test_indices:
                img = torch.tensor(images[i]).unsqueeze(0)  # (1, 3, 128, 128)
                label = labels[i]
                flare_class = flare_classes[i]

                flux_pred, class_logits = model(img)

                # Check M+ prediction
                m_plus_threshold = -4.0
                m_plus_pred = float(flux_pred.item()) >= m_plus_threshold
                m_plus_true = int(flare_class) >= 3

                if m_plus_pred == m_plus_true:
                    correct_mplus += 1
                total_mplus += 1 if m_plus_true else 0
                total_correct += 1 if m_plus_pred == m_plus_true else 0

                test_losses.append(abs(flux_pred.item() - label))

        m_plus_accuracy = correct_mplus / total_mplus if total_mplus > 0 else 0
        overall_accuracy = total_correct / n_test if n_test > 0 else 0
        mean_flux_error = np.mean(test_losses)

        st.success("Evaluation complete!")

        # Display results
        st.markdown("### Test Set Results")

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("M+ Accuracy", f"{m_plus_accuracy:.1%}")
        with col2:
            st.metric("Overall M+ Correct", f"{total_correct}/{n_test}")
        with col3:
            st.metric("Mean Flux Error", f"{mean_flux_error:.2f} log10(W/m²)")

        # Confusion matrix data
        st.markdown("### M-class+ Confusion")
        tp = sum((flare_classes[i] >= 3) and (float(model(torch.tensor(images[i]).unsqueeze(0)).squeeze().item()) >= -4.0)
                 for i in range(min(50, n_samples)))
        fp = sum((flare_classes[i] < 3) and (float(model(torch.tensor(images[i]).unsqueeze(0)).squeeze().item()) >= -4.0)
                 for i in range(min(50, n_samples)))
        fn = sum((flare_classes[i] >= 3) and (float(model(torch.tensor(images[i]).unsqueeze(0)).squeeze().item()) < -4.0)
                 for i in range(min(50, n_samples)))
        tn = sum((flare_classes[i] < 3) and (float(model(torch.tensor(images[i]).unsqueeze(0)).squeeze().item()) < -4.0)
                 for i in range(min(50, n_samples)))

        cm_data = [[tn, fp], [fn, tp]]
        st.info(
            f"True Negatives: {tn} | False Positives: {fp}\n"
            f"False Negatives: {fn} | True Positives: {tp}"
        )

# --- Tab 3: Method ---
st.header("🔧 Method")

st.markdown("""
### Pipeline Overview

1. **Data Collection**:
   - SDO/AIA 193Å, 211Å, 304Å images via Helioviewer API
   - NOAA GOES 1-day X-ray flux JSON labels

2. **Label Definition**:
   - For each image timestamp t: label = max(GOES 0.1-0.8 nm flux in [t, t+24h])
   - Log10 transform applied (flux spans 5 orders of magnitude)
   - Flare class: A < B < C < M < X based on thresholds

3. **Time-Ordered Splits**:
   - Train: earliest 70% of data
   - Val: next 15%
   - Test: latest 15% (contiguous time block)
   - 24-hour purge gap between splits prevents label leakage

4. **Baseline: Persistence**:
   - Forecast = previous 24h max GOES flux
   - Comparable to current state of practice

5. **Champion: Multi-Channel CNN**:
   - 3 AIA channels (193Å, 211Å, 304Å)
   - 4 encoder blocks with stride-2 convolutions (128 → 8px feature map)
   - Two heads: log10 flux regression + M+ classification
   - AdamW optimizer, MSE + CrossEntropy loss
   - Small model (~8K parameters) for CPU efficiency

6. **Metrics**:
   - Classification: ROC-AUC, PR-AUC, TSS, Brier score
   - Regression: MAE/RMSE/R² in log10 flux space
   - Calibration: reliability diagram planned
""")

# --- Tab 4: Limitations ---
st.header("⚠️ Limitations & Ethics")

st.markdown("""
- **Single viewpoint**: Earth-Sun line only; limb flares may be occulted from view
- **Cadence**: 6-12 hour AIA sampling, not continuous monitoring
- **Model scope**: Research prototype, not operational space weather forecast
- **Data gaps**: Helioviewer API rate limits (~1 req/sec), NOAA data outages
- **Class imbalance**: Quiet-Sun periods dominate; M+ events are rare (~10% in this dataset)
- **No magnetograms**: Only EUV imagery; magnetic field data not included
- **Ethical**: Model should not be used for critical infrastructure decisions without
  operational validation; false alarms have cost, missed events have risk
- **Reproducibility**: All metrics reported are from a small CPU-trained model;
  results may vary with different data ranges or model hyperparameters
""")

# Footer
st.divider()
st.caption(
    "Solar Flare Forecasting | NASA SDO/AIA + NOAA GOES | "
    "Research prototype | Not for operational use"
)