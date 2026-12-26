"""Helioscope - Solar Flare Forecasting v0.2.0.

An offline Streamlit forecast desk for a five-year GOES-15 XRS benchmark
(2012-2016): 24-hour M1.0+ flare forecasting with a four-rung model ladder,
a causal (4 channels x 48 bins) input window and one validation threshold rule.
Every number shown is read from committed artifacts in reports/ and
data/processed/; nothing is simulated at display time.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from solarflare import __version__
from solarflare.benchmark import render_benchmark
from solarflare.data import load_processed
from solarflare.explorer import render_explorer
from solarflare.ui import (
    FEATURE_INFO,
    FEATURE_LABELS,
    FLARE,
    GOLD,
    MODEL_ORDER,
    MODELS,
    TEAL,
    VIOLET,
    base_figure,
    class_from_flux,
    esc,
    fmt,
    fmt_int,
    footer_html,
    hero_eyebrow,
    image_data_uri,
    inject_theme,
    md,
    section_head,
    show_chart,
    tag,
    topbar_html,
)

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"
PROCESSED = ROOT / "data" / "processed"
IMAGES_DIR = PROCESSED / "images"

st.set_page_config(
    page_title="Helioscope \u00b7 Solar Flare Forecasting",
    page_icon="\u2609",
    layout="wide",
    initial_sidebar_state="collapsed",
)
inject_theme()


@st.cache_data(show_spinner=False)
def load_bundle() -> dict:
    paths = {
        "metrics": REPORTS / "metrics.json",
        "metadata": PROCESSED / "metadata.json",
        "events": PROCESSED / "events.csv",
        "daily": PROCESSED / "daily_summary.csv",
        "manifest": IMAGES_DIR / "manifest.json",
        "predictions": REPORTS / "predictions.npz",
        "importance": REPORTS / "feature_importance.csv",
        "cnn_history": REPORTS / "cnn_training_history.csv",
        "hero": IMAGES_DIR / "hero_composite.jpg",
    }
    missing = [str(path.relative_to(ROOT)) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing processed artifacts: " + ", ".join(missing) + ". Run the pipeline first."
        )

    metrics = json.loads(paths["metrics"].read_text(encoding="utf-8"))
    metadata = json.loads(paths["metadata"].read_text(encoding="utf-8"))
    manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    events = pd.read_csv(paths["events"], parse_dates=["start_utc", "end_utc", "peak_utc"])
    daily = pd.read_csv(paths["daily"], parse_dates=["date"])

    ds = load_processed(PROCESSED)
    with np.load(paths["predictions"], allow_pickle=False) as archive:
        pred_times = pd.to_datetime(archive["times"].astype("int64"), unit="s")
        pred = {
            key: np.asarray(archive[key])
            for key in (
                "times",
                "split",
                "y",
                "climatology",
                "persistence",
                "hist_gradient_boosting",
                "cnn_1d",
            )
        }
    if len(pred_times) != len(ds["times"]) or not (pred_times == ds["times"]).all():
        raise ValueError("reports/predictions.npz is not aligned with data/processed/dataset.npz")
    if not (pred["y"] == ds["y"]).all():
        raise ValueError("reports/predictions.npz labels do not match data/processed/dataset.npz")

    return {
        "metrics": metrics,
        "metadata": metadata,
        "manifest": manifest,
        "gallery": manifest,
        "events": events,
        "daily": daily,
        "ds": ds,
        "pred": pred,
        "thresholds": {key: float(metrics["models"][key]["threshold"]) for key in MODEL_ORDER},
        "importance": pd.read_csv(paths["importance"]),
        "cnn_history": pd.read_csv(paths["cnn_history"]),
        "images_dir": IMAGES_DIR,
        "hero_uri": image_data_uri(paths["hero"]),
    }


try:
    BUNDLE = load_bundle()
except (FileNotFoundError, ValueError) as error:
    st.error(str(error))
    st.stop()

METRICS = BUNDLE["metrics"]
MODEL_METRICS = METRICS["models"]


# --------------------------------------------------------------------------- overview pieces
def _hero_html() -> str:
    manifest = BUNDLE["manifest"]
    episode = BUNDLE["events"].loc[BUNDLE["events"]["episode_id"] == "FL-2014-191"].iloc[0]
    peak = float(episode["peak_flux_wm2"])
    disk = (
        '<div class="disk-card">'
        '<div class="disk-frame">'
        f'<img src="{BUNDLE["hero_uri"]}" alt="NASA SDO/AIA four-channel composite of the '
        'full solar disk 55 minutes after the X5.0 flare peak on 25 February 2014">'
        '<span class="shade"></span>'
        '<div class="disk-tag">'
        '<span class="disk-chip">SDO/AIA blend</span>'
        '<span class="disk-chip">2014-02-25 &middot; 00:55 UTC</span>'
        "</div>"
        '<div class="disk-cap">'
        '<div><div class="dtitle">X5.0 &middot; 25 February 2014</div>'
        '<div class="dsub">Peak '
        + f"{peak:.2e} W/m&sup2; at 00:49 UTC &middot; 171 + 193 + 211 + 304 &Aring;</div></div>"
        f'<div class="dclass">{esc(str(episode["peak_class"]))}</div>'
        "</div>"
        "</div>"
        '<div class="disk-meta">'
        f"<span>{esc(manifest['attribution'])}</span>"
        "<span>composite: local luminance blend</span>"
        "</div>"
        "</div>"
    )
    return (
        '<section class="hero">'
        '<div class="hero-copy">'
        + hero_eyebrow("HELIOSCOPE · GOES-15 XRS · 2012–2016")
        + '<h1 class="display">Will the Sun flare<br><span>in the next 24 hours?</span></h1>'
        '<p class="lede">Replay five years of X-ray measurements. See which alerts came before a major flare, '
        "which ones arrived too late and how often the models sounded a false alarm. "
        "The solar images give context. Only GOES measurements enter the forecast.</p>"
        '<div class="chip-row">'
        '<span class="chip">NOAA NCEI GOES-15 XRS 1-min</span>'
        '<span class="chip">39 causal features + 4 &times; 48 windows</span>'
        '<span class="chip">Train 2012&ndash;14 &middot; val 2015 &middot; test 2016</span>'
        "</div>"
        "</div>" + disk + "</section>"
    )


def _stats_html() -> str:
    cnn, hgb, pers = (
        MODEL_METRICS[key] for key in ("cnn_1d", "hist_gradient_boosting", "persistence")
    )
    meta = BUNDLE["metadata"]
    summary = meta["summary"]
    splits = summary["splits"]
    stats = [
        (
            fmt_int(summary["total_rows"]),
            "",
            "hourly decision rows &middot; 2012&ndash;2016",
            f"{meta['events']['total']} M1.0+ episodes &middot; train {fmt_int(splits['train']['rows'])}"
            f" / val {fmt_int(splits['validation']['rows'])} / test {fmt_int(splits['test']['rows'])}",
        ),
        (
            fmt(cnn["test"]["roc_auc"]),
            " teal",
            "1D CNN test ROC-AUC",
            f"validation {fmt(cnn['validation']['roc_auc'])} &middot; HGB {fmt(hgb['test']['roc_auc'])} "
            f"&middot; persistence {fmt(pers['test']['roc_auc'])}",
        ),
        (
            f"{cnn['event_coverage']['test']['episodes_covered']}/"
            f"{cnn['event_coverage']['test']['episodes_total']}",
            " accent",
            "CNN test episodes warned",
            f"median lead {fmt(cnn['event_coverage']['test']['median_lead_hours'], 1)} h &middot; "
            f"persistence {pers['event_coverage']['test']['episodes_covered']}/"
            f"{pers['event_coverage']['test']['episodes_total']} &middot; HGB "
            f"{hgb['event_coverage']['test']['episodes_covered']}/"
            f"{hgb['event_coverage']['test']['episodes_total']}",
        ),
        (
            fmt(pers["test"]["f1"]),
            " accent",
            "persistence test F1 at its cut",
            f"CNN {fmt(cnn['test']['f1'])} &middot; HGB {fmt(hgb['test']['f1'])} &middot; "
            f"one threshold per rung, chosen on 2015 only",
        ),
    ]
    tiles = "".join(
        '<div class="stat">'
        f'<div class="stat-value{cls}">{value}</div>'
        f'<div class="stat-label">{label}</div>'
        f'<div class="stat-sub">{sub}</div>'
        "</div>"
        for value, cls, label, sub in stats
    )
    return f'<div class="stats">{tiles}</div>'


def _barcell(value: float | None, color: str) -> str:
    if value is None:
        return "\u2014"
    width = max(min(float(value), 1.0), 0.0) * 100.0
    return (
        f'<div class="barcell"><span>{fmt(value)}</span>'
        f'<span class="bar"><i style="width:{width:.1f}%;background:{color}"></i></span></div>'
    )


def _leaderboard_html() -> str:
    badges = {
        "climatology": tag("reference", "neutral"),
        "persistence": tag("best F1 & AP", "best"),
        "hist_gradient_boosting": tag("39 features", "neutral"),
        "cnn_1d": tag("best ROC-AUC", "teal"),
    }
    rows: list[str] = []
    for key in MODEL_ORDER:
        meta = MODELS[key]
        entry = MODEL_METRICS[key]
        val, test = entry["validation"], entry["test"]
        row_class = "best" if key == "persistence" else ("dim" if key == "climatology" else "")
        rows.append(
            f'<tr class="{row_class}">'
            f'<td><span class="model-name"><span class="swatch" style="background:{meta["color"]}">'
            f"</span>{esc(meta['label'])}</span> {badges[key]}"
            f'<div class="model-desc">{esc(meta["desc"])}</div></td>'
            f"<td>{_barcell(val['roc_auc'], meta['color'])}</td>"
            f"<td>{_barcell(test['roc_auc'], meta['color'])}</td>"
            f"<td>{fmt(test['pr_auc'])}</td>"
            f"<td>{fmt(test['balanced_accuracy'])}</td>"
            f"<td>{fmt(test['f1'])}</td>"
            f"<td>{fmt(test['brier'])}</td>"
            f"<td>{fmt(test['ece'])}</td>"
            "</tr>"
        )
    return (
        '<div class="table-wrap"><table class="rank">'
        "<thead><tr>"
        "<th>Rung</th><th>Val ROC-AUC</th><th>Test ROC-AUC</th><th>Test PR-AUC</th>"
        "<th>Test bal. acc.</th><th>Test F1</th><th>Test Brier</th><th>Test ECE</th>"
        "</tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )


def _lightcurve_figure() -> go.Figure:
    daily = BUNDLE["daily"]
    fig = base_figure(height=392, margin={"l": 6, "r": 16, "t": 46, "b": 6})
    splits = [
        ("2012-01-01", "2015-01-01", "TRAIN 2012\u20132014", "rgba(148,164,189,.045)", "#94a4bd"),
        ("2015-01-01", "2016-01-01", "VALIDATION 2015", "rgba(95,212,255,.06)", TEAL),
        ("2016-01-01", "2017-01-01", "TEST 2016", "rgba(255,180,84,.065)", GOLD),
    ]
    for x0, x1, label, fill, color in splits:
        fig.add_vrect(x0=x0, x1=x1, fillcolor=fill, line_width=0, layer="below")
        middle = pd.Timestamp(x0) + (pd.Timestamp(x1) - pd.Timestamp(x0)) / 2
        fig.add_annotation(
            x=middle,
            y=1.0,
            xref="x",
            yref="paper",
            yanchor="bottom",
            yshift=6,
            text=label,
            showarrow=False,
            font={"family": "'JetBrains Mono', monospace", "size": 9.5, "color": color},
        )
    classes = [str(c) for c in daily["xrsb_max"].map(class_from_flux)]
    fig.add_trace(
        go.Scatter(
            x=daily["date"],
            y=daily["xrsb_max"].to_numpy(dtype=float),
            mode="lines",
            line={"color": GOLD, "width": 1.5},
            name="Daily max XRSB",
            customdata=np.array(classes, dtype=object),
            hovertemplate="%{x|%d %b %Y}<br>daily max XRSB %{y:.2e} W/m\u00b2"
            " &middot; %{customdata}<extra></extra>",
        )
    )
    highlights = [
        ("2012-03-07", "X5.4", -36, "left"),
        ("2013-11-05", "X3.4", 40, "center"),
        ("2014-02-25", "X5.0", -40, "left"),
        ("2016-07-23", "M7.6", -32, "right"),
    ]
    for stamp, label, ay, xanchor in highlights:
        row = daily.loc[daily["date"] == pd.Timestamp(stamp)]
        if row.empty:
            continue
        value = float(row["xrsb_max"].iloc[0])
        fig.add_trace(
            go.Scatter(
                x=[pd.Timestamp(stamp)],
                y=[value],
                mode="markers",
                marker={
                    "size": 7,
                    "color": FLARE if label.startswith("X") else TEAL,
                    "line": {"width": 1.2, "color": "#05080f"},
                },
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig.add_annotation(
            x=pd.Timestamp(stamp),
            y=value,
            ay=ay,
            ax=0,
            xanchor=xanchor,
            text=f"<b>{label}</b> &middot; {pd.Timestamp(stamp):%d %b %Y}",
            showarrow=True,
            arrowhead=0,
            arrowwidth=1,
            arrowcolor="rgba(233,239,250,.4)",
            font={"family": "'JetBrains Mono', monospace", "size": 9.5, "color": "#e5edf9"},
            bgcolor="rgba(5,8,15,.72)",
            bordercolor="rgba(148,164,189,.25)",
            borderpad=3,
        )
    for value, label, color in (
        (1e-5, "M1.0  (1e\u22125 W/m\u00b2)", "rgba(255,180,84,.6)"),
        (1e-4, "X1.0  (1e\u22124 W/m\u00b2)", "rgba(255,122,69,.65)"),
    ):
        fig.add_hline(y=value, line_width=1, line_dash="dash", line_color=color)
        fig.add_annotation(
            x=1.0,
            xref="paper",
            xanchor="right",
            y=value,
            yshift=8,
            text=label,
            showarrow=False,
            font={"family": "'JetBrains Mono', monospace", "size": 9.5, "color": color},
        )
    fig.update_layout(showlegend=False, hovermode="closest")
    fig.update_xaxes(tickformat="%Y", dtick="M12", rangeslider_visible=False)
    fig.update_xaxes(range=[pd.Timestamp("2012-01-01"), pd.Timestamp("2017-01-01")])
    fig.update_yaxes(
        type="log",
        range=[np.log10(4e-8), np.log10(1.4e-3)],
        tickvals=[1e-7, 1e-6, 1e-5, 1e-4, 1e-3],
        ticktext=["1e\u22127", "1e\u22126", "1e\u22125", "1e\u22124", "1e\u22123"],
        title="daily max XRSB (W/m\u00b2, log scale)",
    )
    return fig


def _field_notes_html() -> str:
    shift = METRICS["prevalence_shift"]
    cnn, hgb, pers = (
        MODEL_METRICS[key] for key in ("cnn_1d", "hist_gradient_boosting", "persistence")
    )
    by_year = BUNDLE["metadata"]["events"]["by_year"]
    top = METRICS["permutation_importance"]["top_features"]
    top3 = ", ".join(f"{item['feature']} (+{item['importance_mean']:.3f})" for item in top[:3])
    cnn_meta = METRICS["cnn_training"]
    notes = [
        (
            "01 / Prevalence drift",
            "The Sun quieted faster than the thresholds",
            f"Positive hours fall from <b>{100.0 * shift['train_positive_rate']:.1f}%</b> in training "
            f"to <b>{100.0 * shift['validation_positive_rate']:.1f}%</b> in 2015 and "
            f"<b>{100.0 * shift['test_positive_rate']:.1f}%</b> in 2016 ({fmt_int(cnn['test']['positives'])} "
            f"positive hours). Episodes collapse from <b>{by_year['2014']['episodes_m1_plus']}</b> "
            f"in 2014 ({by_year['2014']['x_class']} X-class) to <b>{by_year['2016']['episodes_m1_plus']}</b> "
            f"in 2016 (none X-class). CNN calibration error was {fmt(cnn['test']['ece'])} on the test set.",
        ),
        (
            "02 / Ranking vs deciding",
            "The cost of a warning",
            f"The 1D CNN leads on ROC-AUC. test ROC-AUC <b>{fmt(cnn['test']['roc_auc'])}</b>, "
            f"PR-AUC {fmt(cnn['test']['pr_auc'])}. Yet at its validation-selected threshold "
            f"({fmt(MODEL_METRICS['cnn_1d']['threshold'], 4)}) it raises only "
            f"<b>{fmt_int(cnn['event_coverage']['test']['alert_hours'])}</b> alert hours and catches "
            f"{fmt(cnn['test']['recall'])} of positives (F1 <b>{fmt(cnn['test']['f1'])}</b>). "
            f"Persistence &mdash; the raw 24 h max flux, nothing fitted &mdash; holds F1 "
            f"<b>{fmt(pers['test']['f1'])}</b> and balanced accuracy {fmt(pers['test']['balanced_accuracy'])}. "
            f"HGB recorded F1 {fmt(hgb['test']['f1'])}.",
        ),
        (
            "03 / What the models key on",
            "The 24 h floor and spectral hardness lead",
            f"Shuffling one feature at a time on validation (HGB, ROC-AUC drop, 5 repeats) puts "
            f"<b>{top3}</b> first. The CNN reached its highest validation ROC-AUC "
            f"at epoch {cnn_meta['best_epoch']} of {cnn_meta['epochs_run']}.",
        ),
    ]
    cards = "".join(
        f'<div class="field-note"><div class="num">{num}</div><h4>{title}</h4><p>{body}</p></div>'
        for num, title, body in notes
    )
    return f'<div class="field-notes">{cards}</div>'


def _pipeline_html() -> str:
    meta = BUNDLE["metadata"]
    steps = [
        (
            "01",
            "Download &amp; clean GOES-15",
            f"{meta['source_files']['count']} monthly NOAA NCEI XRS netCDF files "
            f"({meta['source_files']['total_bytes'] / 1e6:.1f} MB, 2012&ndash;2016). Flagged or "
            "non-positive samples are missing; no minute values are interpolated.",
        ),
        (
            "02",
            "Cut causal windows",
            "Each decision hour at :00 UTC sees <b>[t &minus; 24 h, t)</b> as 48 half-hour bins "
            "&times; 4 channels (XRSB mean/max, XRSA mean/max, log10 flux) plus 39 summary features. "
            "The label is max XRSB in <b>[t, t + 24 h) &ge; 1e-5 W/m&sup2;</b>.",
        ),
        (
            "03",
            "Split chronologically",
            "Train 2012&ndash;2014, validation 2015, test 2016 with a 24-hour purge before each "
            "boundary, so training labels end before validation and validation labels end before testing. 2015 picks thresholds and CNN "
            "stopping; 2016 is scored once.",
        ),
        (
            "04",
            "Four rungs, one rule",
            "Climatology, persistence (<code>max_24h</code>, no fitting), 39-feature HistGradientBoosting "
            "and a 31,969-parameter 1D CNN over the raw (4 &times; 48) window all use the threshold "
            "that maximises 2015 balanced accuracy.",
        ),
    ]
    return (
        '<div class="pipeline">'
        + "".join(
            f'<div class="pipe-step"><div class="n">{n}</div><h4>{title}</h4><p>{body}</p></div>'
            for n, title, body in steps
        )
        + "</div>"
    )


# --------------------------------------------------------------------------- method tab
def _permutation_figure() -> go.Figure:
    frame = BUNDLE["importance"].sort_values("importance_mean", ascending=False).head(12).copy()
    frame = frame.iloc[::-1]
    labels = [FEATURE_LABELS.get(str(name), str(name)) for name in frame["feature"]]
    colors = [
        GOLD if rank < 4 else ("rgba(255,180,84,.55)" if rank < 8 else "rgba(255,180,84,.32)")
        for rank in range(len(frame))
    ]
    fig = base_figure(height=360, margin={"l": 6, "r": 18, "t": 12, "b": 8})
    fig.add_trace(
        go.Bar(
            x=frame["importance_mean"].to_numpy(dtype=float),
            y=labels,
            orientation="h",
            marker={"color": colors, "line": {"width": 0}},
            error_x={
                "type": "data",
                "array": frame["importance_std"].to_numpy(dtype=float),
                "color": "rgba(238,243,251,.45)",
                "thickness": 1.1,
                "width": 3,
            },
            customdata=frame["feature"].to_numpy(dtype=object),
            hovertemplate="%{customdata}<br>ROC-AUC drop %{x:.4f} &plusmn; std<extra></extra>",
            showlegend=False,
        )
    )
    fig.update_xaxes(
        title="validation ROC-AUC drop when the feature is shuffled", rangemode="tozero"
    )
    fig.update_yaxes(title="", tickfont={"size": 10.5, "color": "#b3c3da"}, automargin=True)
    return fig


def _cnn_history_figure() -> go.Figure:
    history = BUNDLE["cnn_history"]
    best_epoch = int(METRICS["cnn_training"]["best_epoch"])
    fig = base_figure(height=360, margin={"l": 6, "r": 18, "t": 20, "b": 72})
    epochs = history["epoch"].to_numpy(dtype=int)
    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=history["train_loss"].to_numpy(dtype=float),
            mode="lines+markers",
            line={"color": GOLD, "width": 2.0},
            marker={"size": 5},
            name="train BCE loss",
            hovertemplate="epoch %{x}<br>train loss %{y:.4f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=history["val_loss"].to_numpy(dtype=float),
            mode="lines+markers",
            line={"color": VIOLET, "width": 2.0},
            marker={"size": 5},
            name="validation BCE loss",
            hovertemplate="epoch %{x}<br>validation loss %{y:.4f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=history["val_roc_auc"].to_numpy(dtype=float),
            mode="lines+markers",
            line={"color": TEAL, "width": 2.2},
            marker={"size": 5.5, "symbol": "diamond"},
            name="validation ROC-AUC (right axis)",
            yaxis="y2",
            hovertemplate="epoch %{x}<br>validation ROC-AUC %{y:.4f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[best_epoch],
            y=[float(history.loc[history["epoch"] == best_epoch, "val_roc_auc"].iloc[0])],
            mode="markers",
            marker={
                "size": 13,
                "symbol": "circle-open",
                "color": "#f4f8fe",
                "line": {"width": 2.2, "color": TEAL},
            },
            yaxis="y2",
            name=f"best epoch {best_epoch}",
            hovertemplate="selected checkpoint: epoch %{x}<extra></extra>",
        )
    )
    fig.add_vline(x=best_epoch, line_width=1, line_dash="dot", line_color="rgba(95,212,255,.45)")
    fig.update_layout(
        showlegend=True,
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.19,
            "x": 0,
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"size": 9.8, "color": "#a9b8d0"},
        },
        xaxis={"title": "training epoch (patience 8 on validation ROC-AUC)", "dtick": 1},
        yaxis={"title": "BCE loss", "rangemode": "tozero"},
        yaxis2={
            "title": "validation ROC-AUC",
            "overlaying": "y",
            "side": "right",
            "showgrid": False,
            "automargin": True,
            "range": [0.58, 0.88],
            "tickformat": ".2f",
            "tickfont": {"family": "'JetBrains Mono', monospace", "size": 10, "color": "#7c8ea8"},
            "title_font": {
                "family": "'JetBrains Mono', monospace",
                "size": 10.5,
                "color": "#7c8ea8",
            },
        },
    )
    return fig


def _method_intro_html() -> str:
    meta = BUNDLE["metadata"]
    clean = meta["cleaning"]
    drops = meta["build_drops"]
    summary = meta["summary"]["splits"]
    cnn_meta = METRICS["cnn_training"]
    hgb_meta = METRICS["hgb_training"]
    quality_fail = (
        drops["candidate_hourly_rows"]
        - drops["dropped_outside_splits_or_purge"]
        - meta["summary"]["total_rows"]
    )
    steps = [
        (
            "01",
            "Acquire and clean GOES-15 XRS",
            f"{meta['source_files']['count']} monthly NOAA NCEI GOES-15 X-ray Sensor netCDF files "
            f"({meta['source_files']['total_bytes'] / 1e6:.2f} MB) cover 2012&ndash;2016 at 1-minute "
            f"cadence ({fmt_int(clean['minutes_expected'])} minutes). Non-positive or flagged XRSA / "
            f"XRSB samples count as missing ({fmt_int(clean['raw_missing_xrsb'])} per channel). "
            "Only past values can fill empty half-hour bins. Future coverage counts measured minutes.",
        ),
        (
            "02",
            "Build causal decisions, windows and labels",
            "Decision times are every hour at :00 UTC. The input is "
            "<b>[t &minus; 24 h, t)</b>: log10 XRSA / XRSB clipped to [&minus;9, &minus;2] and "
            "aggregated into 48 half-hour bins &times; 4 channels (XRSB mean, XRSB max, XRSA mean, "
            "XRSA max; causal forward fill of at most 6 bins) plus 39 engineered summaries. The "
            "label is 1 when max XRSB in <b>[t, t + 24 h)</b> reaches 1e-5 W/m&sup2; (M1.0+). "
            f"Of {fmt_int(drops['candidate_hourly_rows'])} hourly candidates, {fmt_int(quality_fail)} "
            "fail at least one quality check (future-window coverage &ge; 90% valid minutes, complete "
            "24 h input window, finite features; counted independently: "
            f"{fmt_int(drops['dropped_future_coverage'])} / "
            f"{fmt_int(drops['dropped_incomplete_windows'])} / "
            f"{fmt_int(drops['dropped_nonfinite_features'])}), "
            f"{fmt_int(drops['dropped_outside_splits_or_purge'])} more fall outside the splits or "
            f"inside a purge gap, and {fmt_int(meta['summary']['total_rows'])} decision rows remain.",
        ),
        (
            "03",
            "Split chronologically with a 24-hour purge",
            f"<b>Train</b> {fmt_int(summary['train']['rows'])} rows "
            f"({summary['train']['start_utc'][:10]} to {summary['train']['end_utc'][:10]}, "
            f"{100 * summary['train']['positive_rate']:.2f}% positive); <b>validation</b> "
            f"{fmt_int(summary['validation']['rows'])} rows in 2015 "
            f"({100 * summary['validation']['positive_rate']:.2f}% positive); <b>test</b> "
            f"{fmt_int(summary['test']['rows'])} rows in 2016 "
            f"({100 * summary['test']['positive_rate']:.2f}% positive, "
            f"{summary['test']['positives']} positives). A 24 h purge precedes each boundary so no "
            "label window reaches the next split. The 2016 base rate is roughly "
            "one-seventh of training &mdash; the central stress test.",
        ),
        (
            "04",
            "Four rungs, two learned",
            "<b>Climatology</b>: constant training positive rate (no signal). <b>Persistence</b>: "
            "<code>max_24h</code> log10 XRSB itself (no fitted parameter). <b>HGB</b>: "
            "HistGradientBoostingClassifier over 39 features "
            f"({hgb_meta['params']['max_iter']} iterations, learning rate "
            f"{hgb_meta['params']['learning_rate']}, {hgb_meta['params']['max_leaf_nodes']} leaves, "
            f"min leaf {hgb_meta['params']['min_samples_leaf']}, L2 "
            f"{hgb_meta['params']['l2_regularization']}; fit in "
            f"{hgb_meta['fit_seconds']:.1f} s). <b>1D CNN</b>: "
            f"{cnn_meta['parameters']:,} parameters, three conv blocks "
            f"({cnn_meta['config']['channels']} channels, kernels {cnn_meta['config']['kernel_sizes']}, "
            f"batch norm, dropout {cnn_meta['config']['dropout']}, average + max pooling, "
            f"{cnn_meta['config']['head_hidden']}-unit head) over the raw 4 &times; 48 window, "
            "normalised with training-window channel statistics only; AdamW, learning rate "
            f"{cnn_meta['learning_rate']}, batch {cnn_meta['batch_size']}, early stopping on "
            f"validation ROC-AUC (best epoch {cnn_meta['best_epoch']} of {cnn_meta['epochs_run']}, "
            f"patience {cnn_meta['patience']}).",
        ),
        (
            "05",
            "One threshold rule, scored once",
            "Every rung uses the threshold that maximises <b>validation balanced accuracy</b>; ties "
            "break to higher F1, then the median of the winning threshold interval. For a constant "
            "score the winning cut falls below the constant, so climatology alerts every hour. "
            "Thresholds are then applied unchanged to 2016. Permutation p-values are one-sided "
            "label-permutation tests with 2,000 draws (seed 42, +1 correction; floor 0.0005). "
            "Event coverage counts an episode as warned when at least one hourly alert lies in the "
            "24 h before its start; alert runs overlapping no pre-episode window are false-alarm runs.",
        ),
    ]
    step_html = "".join(
        f'<div class="step-item"><div class="sn">{n}</div><div><h4>{title}</h4><p>{body}</p></div></div>'
        for n, title, body in steps
    )
    checks = [
        (
            "Chronological split + purge",
            "Train 2012&ndash;14, validation 2015, test 2016; 24 h purge before each boundary.",
        ),
        (
            "Causal input window only",
            "[t &minus; 24 h, t) is binned and forward-filled; labels look forward [t, t + 24 h).",
        ),
        (
            "No future leakage in cleaning",
            "Only past bins can fill missing half-hour inputs, up to three hours. Minute readings stay missing.",
        ),
        (
            "Train-only normalisation",
            "CNN channel means and standard deviations come from training windows alone.",
        ),
        (
            "Test never fitted",
            "No test row touches HGB fitting, CNN weights, early stopping, thresholds or calibration.",
        ),
        (
            "Model selection on validation",
            "CNN stops on 2015 ROC-AUC; one shared threshold rule uses only 2015 labels.",
        ),
        (
            "Test scored once",
            "Committed reports/predictions.npz holds one score per row per rung; the app only reads it.",
        ),
        (
            "Explicit coverage rule",
            "Future label windows need &ge; 90% valid minutes (1,296 of 1,440).",
        ),
    ]
    check_html = "".join(
        f'<div class="check"><span class="tick">&#10003;</span><div><b>{title}</b>{body}</div></div>'
        for title, body in checks
    )
    commands = (
        "uv sync --locked --extra dev --python 3.11\n"
        "uv run --locked python scripts/download_data.py\n"
        "uv run --locked python scripts/build_dataset.py\n"
        "uv run --locked python scripts/train_models.py\n"
        "uv run --locked python scripts/make_report.py\n"
        "uv run --locked streamlit run app.py"
    )
    return (
        section_head(
            "METHOD",
            "From GOES-15 netCDF to an hourly alert",
            "Every step below is implemented in <code style=\"font-family:'JetBrains Mono',monospace;"
            'color:var(--teal)">src/solarflare</code> and '
            "<code style=\"font-family:'JetBrains Mono',monospace;color:var(--teal)\">scripts/</code>; "
            "rerun it with the commands in the right-hand panel.",
        )
        + '<div class="method-grid">'
        f'<div class="step-list">{step_html}</div>'
        '<div style="display:flex;flex-direction:column;gap:12px">'
        '<div class="panel"><div class="panel-title"><h3>Leakage controls</h3>'
        "<span>what is fitted where</span></div>"
        f'<div class="checks" style="margin-top:10px">{check_html}</div></div>'
        '<div class="panel"><div class="panel-title"><h3>Provenance &amp; reproduce</h3>'
        "<span>snapshot &middot; seed 42</span></div>"
        '<p class="body">Committed artifacts: <b>data/processed</b> (dataset.npz, events.csv, '
        "daily_summary.csv, images/), <b>models</b> (hist_gradient_boosting.joblib, cnn_1d.pt, "
        "thresholds.json) and <b>reports</b> (metrics.json, predictions.npz, feature importance, "
        "CNN history, PDF). The app reads them offline.</p>"
        f'<div class="cmd">{commands}</div>'
        '<p class="body">Sources: NOAA NCEI GOES-15 XRS 1-minute average netCDF; NASA SDO/AIA '
        "single-channel snapshots via Helioviewer.org.</p></div>"
        "</div></div>"
    )


def _features_html() -> str:
    descriptions = "".join(
        '<div class="feat">'
        f"<code>{esc(name)}</code>"
        '<span><b style="color:#e8effa;font-weight:600">'
        f"{esc(FEATURE_INFO.get(name, (name, ''))[0])}.</b> "
        f"{esc(FEATURE_INFO.get(name, (name, ''))[1])}</span>"
        "</div>"
        for name in BUNDLE["metadata"]["feature_names"]
    )
    return (
        section_head(
            "FEATURE DICTIONARY",
            "39 causal features from the 24 h window",
            "All computed from GOES-15 XRSA / XRSB samples before the decision time t. "
            "Each is logged as raw text in data/processed/metadata.json.",
        )
        + f'<div class="panel"><div class="feat-grid">{descriptions}</div></div>'
    )


def _limits_html() -> str:
    cnn, hgb, pers = (
        MODEL_METRICS[key] for key in ("cnn_1d", "hist_gradient_boosting", "persistence")
    )
    cov_cnn = cnn["event_coverage"]["test"]
    cov_pers = pers["event_coverage"]["test"]
    cnn_val, cnn_test = cnn["validation"], cnn["test"]
    hgb_val, hgb_test = hgb["validation"], hgb["test"]
    cnn_tn, cnn_fp = (int(value) for value in cnn_test["confusion_matrix"][0])
    cnn_fn, cnn_tp = (int(value) for value in cnn_test["confusion_matrix"][1])
    limits = [
        (
            "One instrument, one band, one cadence",
            "GOES-15 XRS 1&ndash;8 &Aring; (and 0.5&ndash;4 &Aring; for hardness) at 1-minute averages. "
            "No magnetograms, active-region catalogs, EUV imagers, coronagraphs or particle data enter "
            "the model. The SDO/AIA pictures in the gallery are illustrative context only.",
        ),
        (
            "The threshold transfer is the weak link",
            f"A cut selected on 2015 ({100 * METRICS['prevalence_shift']['validation_positive_rate']:.1f}% "
            f"positive hours) is applied to 2016 "
            f"({100 * METRICS['prevalence_shift']['test_positive_rate']:.1f}% positive). HGB recall "
            f"drops from {fmt(hgb_val['recall'])} to {fmt(hgb_test['recall'])} and CNN F1 from "
            f"{fmt(cnn_val['f1'])} (validation) to {fmt(cnn_test['f1'])} (test). Only persistence keeps "
            f"a strong F1 ({fmt(pers['test']['f1'])}) because its validation cut happens to act like a "
            "physical flux floor.",
        ),
        (
            "Good ranking is not good probability",
            f"The CNN's test ROC-AUC is {fmt(cnn_test['roc_auc'])} and its ECE "
            f"{fmt(cnn_test['ece'])}, yet at the validation cut it catches only {fmt_int(cnn_tp)} of "
            f"{fmt_int(cnn_tp + cnn_fn)} positive hours and raises {fmt_int(cnn_fp)} false-alarm "
            f"hours (TN {fmt_int(cnn_tn)}). HGB test ECE is {fmt(hgb_test['ece'])} but its F1 is "
            f"{fmt(hgb_test['f1'])}. Reliability above 0.6 is estimated from very few 2016 hours.",
        ),
        (
            "Event coverage does not mean few false alarms",
            f"The CNN warns {cov_cnn['episodes_covered']} of {cov_cnn['episodes_total']} test episodes "
            f"(median lead {fmt(cov_cnn['median_lead_hours'], 1)} h) but only "
            f"{fmt_int(cov_cnn['true_alert_runs'])} of its {fmt_int(cov_cnn['alert_runs'])} alert runs "
            "overlap an episode's pre-window; "
            f"{fmt_int(cov_cnn['false_alert_runs'])} runs and {fmt_int(cov_cnn['false_alert_hours'])} "
            f"alert hours are false alarms. Persistence warns {cov_pers['episodes_covered']} of "
            f"{cov_pers['episodes_total']} episodes with {fmt_int(cov_pers['false_alert_runs'])} false "
            f"runs and {fmt_int(cov_pers['false_alert_hours'])} false-alarm hours.",
        ),
        (
            "One solar cycle phase, no X-class test",
            "2012&ndash;2014 sample the solar maximum; 2016 is a quieter year with 13 M1.0+ episodes "
            "and no X-class flare. The benchmark cannot say how any rung would perform on a new cycle, "
            "and no online retraining or recalibration was tested.",
        ),
        (
            "Offline snapshot, not an operational service",
            "There are no live GOES feeds, latency measurements, missing-data stress tests, or "
            "cost-weighted alerting policies here. This is an independent portfolio research benchmark, "
            "not affiliated with or endorsed by NOAA, NASA or SWPC, and must not be used for aviation, "
            "satellite or power-grid decisions.",
        ),
    ]
    return (
        section_head(
            "LIMITS",
            "What this forecast desk does not claim",
            "Read these before quoting any number.",
        )
        + '<div class="panel">'
        + "".join(
            f'<div class="limit"><b>{title}</b><span>{body}</span></div>' for title, body in limits
        )
        + "</div>"
    )


# --------------------------------------------------------------------------- layout
md(topbar_html(f"v{__version__}"))
overview_tab, explorer_tab, lab_tab, method_tab = st.tabs(
    ["Overview", "Light-curve explorer", "Forecast lab", "Method & limits"],
    key="section",
    on_change="rerun",
)

if overview_tab.open:
    with overview_tab:
        md(_hero_html())
        md(_stats_html())
        md(
            section_head(
                "HELD-OUT BENCHMARK",
                "Which model gives the most useful warning?",
                "Validation 2015 chooses thresholds and the CNN checkpoint; 2016 is scored once.<br>"
                "ROC-AUC / PR-AUC measure ranking &middot; balanced accuracy and F1 measure the decision at "
                "the validation cut &middot; Brier / ECE measure probability honesty.",
            )
        )
        md(_leaderboard_html())
        md(
            '<div class="note warm"><b>Read the two ranking measures together.</b> '
            f"The CNN leads on ROC-AUC ({fmt(MODEL_METRICS['cnn_1d']['test']['roc_auc'])}). "
            f"Persistence leads on average precision ({fmt(MODEL_METRICS['persistence']['test']['pr_auc'])}) "
            f"and F1 ({fmt(MODEL_METRICS['persistence']['test']['f1'])}). "
            "Use the Forecast lab to count missed episodes and false alarms at a different threshold.</div>"
        )
        md(
            section_head(
                "THE RECORD",
                "Five years of GOES-15 X-ray flux",
                "Daily maximum XRSB, 1&ndash;8 &Aring;, 2012&ndash;2016 &middot; log scale<br>"
                "Train 2012&ndash;2014, validation 2015, test 2016; dashed lines mark M1.0 and X1.0.",
            )
        )
        chart_col, notes_col = st.columns([1.7, 0.82], gap="medium")
        with chart_col:
            show_chart(_lightcurve_figure(), key="overview_lightcurve")
        with notes_col:
            md(_field_notes_html())
        md(
            section_head(
                "PIPELINE",
                "How the hourly verdict is built",
                "Four stages, all reproducible from public NASA / NOAA archives",
            )
        )
        md(_pipeline_html())
        md(footer_html())


if explorer_tab.open:
    with explorer_tab:
        render_explorer(BUNDLE)
        md(footer_html())

if lab_tab.open:
    with lab_tab:
        render_benchmark(BUNDLE)
        md(footer_html())

if method_tab.open:
    with method_tab:
        md(_method_intro_html())
        md(_features_html())
        md(
            section_head(
                "SIGNAL &amp; OVERFIT",
                "What HGB leans on, and how early the CNN peaked",
                "Left: permutation importance for HGB on 2015 validation &mdash; ROC-AUC drop when one "
                "feature is shuffled, 5 repeats, seed 42.<br>Right: CNN training loss, validation loss "
                f"and validation ROC-AUC over {len(BUNDLE['cnn_history'])} epochs; checkpoint = epoch "
                f"{METRICS['cnn_training']['best_epoch']}.",
            )
        )
        perm_col, history_col = st.columns([1.0, 1.0], gap="medium")
        with perm_col:
            md(
                '<div class="chart-title" style="margin-top:0"><h3>Which features move HGB</h3>'
                "<span>top 12 &middot; validation ROC-AUC drop</span></div>"
            )
            show_chart(_permutation_figure(), key="method_permutation")
        with history_col:
            md(
                '<div class="chart-title" style="margin-top:0"><h3>CNN learning curves</h3>'
                "<span>loss (left) &middot; validation ROC-AUC (right)</span></div>"
            )
            show_chart(_cnn_history_figure(), key="method_cnn_history")
        md(
            '<div class="note">The most influential feature by validation ROC-AUC drop is '
            f"<code>{esc(METRICS['permutation_importance']['top_features'][0]['feature'])}</code>. "
            f"The CNN checkpoint comes from epoch {METRICS['cnn_training']['best_epoch']}, selected by validation ROC-AUC.</div>"
        )
        md(_limits_html())
        md(footer_html())
