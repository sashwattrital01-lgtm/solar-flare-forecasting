"""Light-curve explorer: SDO/AIA event gallery and a decision-hour inspector."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .ui import (
    FEATURE_LABELS,
    FLARE,
    GOLD,
    MODEL_ORDER,
    MODELS,
    SCORE_AXIS,
    TEAL,
    base_figure,
    class_from_flux,
    esc,
    fmt_flux,
    md,
    section_head,
    show_chart,
    tag,
)

SPLIT_HOURS = pd.Timedelta(hours=24)

INSPECTOR_CASES = [
    "2016-07-23 00:00",
    "2016-04-17 06:00",
    "2016-01-01 12:00",
    "2016-08-07 06:00",
    "2016-11-29 10:00",
    "2016-09-15 12:00",
    "2015-03-11 10:00",
    "2014-02-24 12:00",
]

AIA_NOTES = {
    "193": "Fe XII \u00b7 quiet corona and coronal loops (~1.5 MK)",
    "304": "He II \u00b7 chromosphere / transition region; flare ribbons",
    "131": "Fe XXI \u00b7 hot flaring plasma (~10 MK)",
    "211": "Fe XIV \u00b7 active-region corona (~2 MK)",
}

CHANNEL_COLORS = {"xrsb_max": GOLD, "xrsb_mean": FLARE, "xrsa_max": TEAL, "xrsa_mean": "#94a4bd"}


def _row_index(times: pd.DatetimeIndex, stamp: pd.Timestamp) -> int:
    """Nearest available decision row to a timestamp (clamped to the study period)."""
    pos = int(times.searchsorted(stamp))
    if pos <= 0:
        return 0
    if pos >= len(times):
        return len(times) - 1
    before = times[pos - 1]
    after = times[pos]
    return (
        pos - 1
        if abs((stamp - before).total_seconds()) <= abs((after - stamp).total_seconds())
        else pos
    )


def _format_score(key: str, value: float) -> str:
    return f"{value:.2f}" if key == "persistence" else f"{value:.3f}"


def _verdicts_html(scores: dict[str, float], truth: int, thresholds: dict[str, float]) -> str:
    tiles: list[str] = []
    for key in MODEL_ORDER:
        meta = MODELS[key]
        score = float(scores[key])
        threshold = float(thresholds[key])
        low, high = SCORE_AXIS[key]
        span = max(high - low, 1e-6)
        width = float(np.clip((score - low) / span, 0.0, 1.0) * 100.0)
        tick = float(np.clip((threshold - low) / span, 0.0, 1.0) * 100.0)
        called = score >= threshold
        correct = called == (truth == 1)
        if called and correct:
            pill = tag("ALERT \u00b7 HIT", "good")
        elif called:
            pill = tag("ALERT \u00b7 FALSE", "bad")
        elif correct:
            pill = tag("CLEAR \u00b7 CORRECT", "neutral")
        else:
            pill = tag("CLEAR \u00b7 MISS", "bad")
        tiles.append(
            '<div class="verdict">'
            f'<div class="vname">{esc(meta["short"])}</div>'
            f'<div class="vscore">{_format_score(key, score)}</div>'
            f'<div class="vthr">threshold {_format_score(key, threshold)}</div>'
            f'<div class="vbar"><i style="width:{width:.1f}%;background:{meta["color"]}"></i>'
            f'<span class="tick" style="left:{tick:.1f}%"></span></div>'
            f'<div class="vpill">{pill}</div>'
            "</div>"
        )
    return "".join(tiles)


# --------------------------------------------------------------------------- AIA gallery
def _event_facts_html(event: dict, episode: pd.Series, snapshot: str) -> str:
    facts = [
        ("Episode", str(episode["episode_id"])),
        ("Episode start", pd.Timestamp(episode["start_utc"]).strftime("%Y-%m-%d %H:%M UTC")),
        ("Peak UTC", pd.Timestamp(episode["peak_utc"]).strftime("%Y-%m-%d %H:%M")),
        ("Peak flux", fmt_flux(float(episode["peak_flux_wm2"]))),
        ("Peak class", str(episode["peak_class"])),
        ("Snapshot", snapshot),
    ]
    return "".join(
        f'<div class="event-fact"><span>{esc(label)}</span><b>{esc(value)}</b></div>'
        for label, value in facts
    )


def render_gallery(bundle: dict) -> None:
    ds = bundle["ds"]
    times = ds["times"]
    y = np.asarray(ds["y"], dtype=int)
    events = bundle["events"]
    gallery = bundle["gallery"]
    images_dir = bundle["images_dir"]
    pred = bundle["pred"]
    thresholds = bundle["thresholds"]
    entries = gallery.get("events", [])
    if not entries:
        md('<div class="note">No gallery manifest found in data/processed/images.</div>')
        return

    md(
        section_head(
            "SDO/AIA GALLERY",
            "Five flares, five full-disk views",
            "NASA SDO/AIA single-channel snapshots via Helioviewer.org &middot; 1000 &times; 1000 px, 2 arcsec/px, &plusmn;1000 arcsec<br>"
            "Snapshots are taken 4&ndash;11 minutes after each peak; images are illustrative, never model inputs",
            teal=True,
        )
    )

    labels = [str(entry["title"]) for entry in entries]
    default_entry = next((i for i, e in enumerate(entries) if "2014" in str(e["id"])), 0)
    selected_title = st.segmented_control(
        "Gallery event",
        labels,
        default=labels[default_entry],
        key="gallery_event",
    )
    entry = next(
        (e for e in entries if str(e["title"]) == (selected_title or labels[default_entry])),
        entries[default_entry],
    )
    episode_rows = events.loc[events["episode_id"] == entry["episode_id"]]
    if episode_rows.empty:
        md('<div class="note warm">Episode metadata missing for this gallery event.</div>')
        return
    episode = episode_rows.iloc[0]
    start = pd.Timestamp(episode["start_utc"])
    snapshot = pd.Timestamp(str(entry["timestamp"]).replace("Z", "")).strftime("%Y-%m-%d %H:%M UTC")

    mask = (times >= start - SPLIT_HOURS) & (times < start)
    pre_idx = np.flatnonzero(mask)
    if len(pre_idx):
        i = int(pre_idx[-1])
        stamp = times[i]
        truth = int(y[i])
        split = str(ds["split"][i])
        scores = {key: float(pred[key][i]) for key in MODEL_ORDER}
        lead = (start - stamp).total_seconds() / 3600.0
        if split == "train":
            split_note = "Train-year episode: thresholds were chosen on 2015, so these verdicts are illustrative only."
        elif split == "validation":
            split_note = (
                "Validation-year episode (2015): this is the year used to choose thresholds."
            )
        else:
            split_note = "Held-out test episode (2016): never used for fitting, early stopping or threshold selection."
        verdict_panel = (
            '<div class="panel" style="padding:14px 15px 12px">'
            '<div class="panel-title"><h3>Last forecast before onset</h3>'
            f"<span>{esc(split)} split</span></div>"
            f'<div class="verdicts" style="grid-template-columns:repeat(2,minmax(0,1fr));margin-top:9px">'
            f"{_verdicts_html(scores, truth, thresholds)}</div>"
            f'<p class="prenote">Decision hour <b>{stamp:%Y-%m-%d %H:%M} UTC</b> '
            f"({lead:.2f} h before episode start) &middot; next-24 h label: "
            f"<b>{'M1.0+ occurred' if truth == 1 else 'no M1.0+'}</b>.<br>{esc(split_note)}</p>"
            "</div>"
        )
    else:
        verdict_panel = (
            '<div class="panel"><div class="panel-title"><h3>Last forecast before onset</h3></div>'
            '<p class="body">No processed decision hour lies inside the 24 h before this episode '
            "(window gap or study boundary).</p></div>"
        )

    md(
        '<div class="gallery-head">'
        "<div>"
        f'<div class="kicker" style="font:600 10px \'JetBrains Mono\',monospace;letter-spacing:.16em;'
        f'text-transform:uppercase;color:var(--teal)">{esc(episode["episode_id"])} &middot; {esc(episode["peak_class"])}</div>'
        f'<div class="event-title">{esc(entry["title"])}</div>'
        f'<p class="event-desc">{esc(entry["description"])}</p>'
        f'<div class="event-facts">{_event_facts_html(entry, episode, snapshot)}</div>'
        "</div>"
        f"{verdict_panel}"
        "</div>"
    )

    image_cols = st.columns(2, gap="small")
    for column, channel in zip(image_cols, entry["channels"], strict=False):
        meta = entry["images"][channel]
        path = images_dir / meta["file"]
        with column:
            st.image(str(path), width="stretch")
            md(
                '<div class="aia-meta">'
                f"<span><b>SDO/AIA {esc(channel)} \u00c5</b> &middot; {esc(snapshot)}</span>"
                f"<span>{esc(AIA_NOTES.get(str(channel), 'extreme ultraviolet'))}</span>"
                "</div>"
            )
    md(
        '<div class="note" style="margin-top:12px"><b>What you are looking at.</b> Each frame is a real '
        "full-disk extreme-ultraviolet image from NASA's Solar Dynamics Observatory, requested at the "
        "wavelength shown 4&ndash;11 minutes after the flare peak and downsampled to JPEG for offline use. "
        "The <b>193 &Aring;</b> channel shows the hot corona, <b>304 &Aring;</b> the chromosphere where flare "
        "ribbons brighten, <b>131 &Aring;</b> hot flaring plasma and <b>211 &Aring;</b> active-region loops. "
        "The forecast tiles come from GOES-15 X-ray flux alone &mdash; the images are context, not inputs.</div>"
    )


# --------------------------------------------------------------------------- decision inspector
def _window_figure(window: np.ndarray, end_time: pd.Timestamp) -> go.Figure:
    fig = base_figure(height=330, margin={"l": 6, "r": 10, "t": 42, "b": 6})
    starts = (
        end_time
        - pd.Timedelta(hours=24)
        + pd.to_timedelta(np.arange(window.shape[1]) * 30, unit="min")
    )
    for row_index, name in ((1, "xrsb_max"), (0, "xrsb_mean"), (3, "xrsa_max")):
        values = np.asarray(window[row_index], dtype=float)
        color = CHANNEL_COLORS[name]
        label = {
            "xrsb_max": "XRSB bin max",
            "xrsb_mean": "XRSB bin mean",
            "xrsa_max": "XRSA bin max",
        }[name]
        fig.add_trace(
            go.Scatter(
                x=starts,
                y=values,
                mode="lines+markers",
                line={
                    "color": color,
                    "width": 2.0 if name != "xrsb_mean" else 1.3,
                    "dash": "solid" if name != "xrsb_mean" else "dot",
                },
                marker={"size": 3.2, "color": color},
                name=label,
                hovertemplate="%{x|%d %b %H:%M}<br>"
                + label
                + " = %{y:.2f} (log10 W/m\u00b2)<extra></extra>",
            )
        )
    finite = np.asarray(window, dtype=float)
    finite = finite[np.isfinite(finite)]
    if len(finite):
        low = min(float(finite.min()) - 0.25, -6.3)
        high = max(float(finite.max()) + 0.3, -3.9)
    else:
        low, high = -7.5, -3.8
    levels = (
        (-6.0, "C1.0", "rgba(148,164,189,.45)", "dot"),
        (-5.0, "M1.0", "rgba(255,180,84,.55)", "dash"),
        (-4.0, "X1.0", "rgba(255,122,69,.6)", "dash"),
    )
    for value, label, color, dash in levels:
        fig.add_hline(y=value, line_width=1, line_color=color, line_dash=dash)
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
    fig.update_layout(
        showlegend=True,
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.04,
            "x": 0,
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"size": 10, "color": "#a9b8d0"},
        },
        xaxis_title="input window bin start (UTC)  \u00b7  48 half-hour bins, 24 h before decision time",
        yaxis_title="log10 flux (W/m\u00b2)",
        yaxis_range=[low, high],
    )
    fig.update_xaxes(tickformat="%d %b<br>%H:%M", nticks=7)
    return fig


def _feature_audit_html(
    features_row: np.ndarray,
    feature_names: list[str],
    train_mu: np.ndarray,
    train_sd: np.ndarray,
) -> str:
    row = np.asarray(features_row, dtype=float)
    sd = np.where(train_sd > 0, train_sd, 1.0)
    z = (row - train_mu) / sd
    order = np.argsort(-np.abs(z))[:10]
    rows: list[str] = []
    for index in order:
        name = feature_names[index]
        raw = float(row[index])
        if abs(raw) >= 100:
            value = f"{raw:.0f}"
        elif abs(raw) >= 10:
            value = f"{raw:.1f}"
        elif abs(raw) >= 1:
            value = f"{raw:.2f}"
        else:
            value = f"{raw:.3f}"
        zv = float(z[index])
        width = min(abs(zv), 4.0) / 4.0 * 50.0
        left = 50.0 if zv >= 0 else 50.0 - width
        color = GOLD if abs(zv) <= 1.5 else FLARE
        label = FEATURE_LABELS.get(name, name)
        rows.append(
            '<div class="audit-row">'
            f'<span class="aname" title="{esc(name)}">{esc(label)}</span>'
            f'<span class="zbar"><span class="axis"></span><i style="left:{left:.1f}%;width:{max(width, 1.5):.1f}%;background:{color}"></i></span>'
            f'<span class="aval">{value}</span>'
            "</div>"
        )
    legend = (
        '<div class="audit-legend">'
        f'<span><i style="background:{GOLD}"></i>within 1.5 &sigma; of training rows</span>'
        f'<span><i style="background:{FLARE}"></i>outside 1.5 &sigma;</span>'
        "<span>bars clipped at &plusmn;4 &sigma;</span>"
        "</div>"
    )
    return (
        '<div class="panel" style="height:100%">'
        '<div class="panel-title"><h3>Feature audit</h3><span>top 10 &middot; z vs train</span></div>'
        f'<div class="audit">{"".join(rows)}</div>'
        f"{legend}</div>"
    )


def _inspector_header_html(
    stamp: pd.Timestamp, row_number: int, total_rows: int, split: str, truth: int, target_max: float
) -> str:
    split_color = {"train": "#c3cfdf", "validation": TEAL, "test": GOLD}[split]
    if truth == 1:
        label_chip = (
            '<span class="chip" style="border-color:rgba(255,180,84,.38);color:#ffd9a6">'
            "LABEL 1 &middot; M1.0+ IN NEXT 24 H</span>"
        )
    else:
        label_chip = (
            '<span class="chip" style="border-color:rgba(126,226,168,.32);color:#9fe8bf">'
            "LABEL 0 &middot; NO M1.0+ IN NEXT 24 H</span>"
        )
    cls = class_from_flux(target_max)
    return (
        '<div class="inspector-head"><div>'
        f'<div class="inspector-time">{stamp:%Y-%m-%d %H:%M} UTC'
        f"<small>row {row_number:,} of {total_rows:,}</small></div>"
        '<div class="inspector-chips">'
        f'<span class="chip" style="border-color:{split_color}55;color:{split_color}">{esc(split.upper())} SPLIT</span>'
        f"{label_chip}"
        f'<span class="chip">next-24 h max {esc(cls)} &middot; {fmt_flux(target_max)}</span>'
        '<span class="chip">input [t &minus; 24 h, t) &middot; 48 bins &times; 4 channels</span>'
        "</div></div></div>"
    )


def render_inspector(bundle: dict) -> None:
    ds = bundle["ds"]
    times = ds["times"]
    features = ds["features"].to_numpy(dtype=float)
    feature_names = list(ds["feature_names"])
    windows = ds["windows"]
    y = np.asarray(ds["y"], dtype=int)
    target_max = np.asarray(ds["target_max_flux"], dtype=float)
    splits = ds["split"]
    pred = bundle["pred"]
    thresholds = bundle["thresholds"]
    train_mask = splits == "train"
    train_mu = features[train_mask].mean(axis=0)
    train_sd = features[train_mask].std(axis=0, ddof=0)

    md(
        section_head(
            "DECISION-HOUR INSPECTOR",
            "Open any hour. See what the desk saw.",
            "Choose a sample or enter a date and hour from 2012&ndash;2016<br>"
            "Scores, thresholds, windows and feature z-scores are read straight from the committed artifacts",
        )
    )

    source = st.segmented_control(
        "Find a decision", ["Examples", "Date and hour"], default="Examples", key="lookup"
    )
    select_col, slider_col = st.columns([1.7, 1.3], vertical_alignment="bottom")
    if source == "Date and hour":
        date = select_col.date_input(
            "Date in UTC",
            value=pd.Timestamp("2016-07-23").date(),
            min_value=times.min().date(),
            max_value=times.max().date(),
            key="inspect_day",
        )
        hour = slider_col.slider("Hour in UTC", 0, 23, 0, key="inspect_hour")
        stamp_requested = pd.Timestamp(date) + pd.Timedelta(hours=hour)
    else:
        choice = select_col.selectbox(
            "Curated decision hour", INSPECTOR_CASES, key="inspector_case"
        )
        shift = slider_col.slider("Shift from anchor (hours)", -12, 12, 0, 1, key="inspector_shift")
        stamp_requested = pd.Timestamp(choice) + pd.Timedelta(hours=shift)
    row_index = _row_index(times, stamp_requested)
    stamp = pd.Timestamp(times[row_index])
    if stamp != stamp_requested:
        st.info(
            f"No valid row at {stamp_requested:%Y-%m-%d %H:%M}. Showing the nearest available decision at {stamp:%Y-%m-%d %H:%M} UTC."
        )
    truth = int(y[row_index])
    split = str(splits[row_index])
    scores = {key: float(pred[key][row_index]) for key in MODEL_ORDER}

    md(
        _inspector_header_html(
            stamp, row_index + 1, len(times), split, truth, float(target_max[row_index])
        )
    )
    md(
        f'<div class="verdicts" style="margin-bottom:4px">{_verdicts_html(scores, truth, thresholds)}</div>'
    )

    left, right = st.columns([1.36, 0.64], gap="medium")
    with left:
        md(
            '<div class="chart-title"><h3>24-hour X-ray window before the decision</h3>'
            f"<span>{stamp:%Y-%m-%d %H:%M} UTC &middot; log10 flux bins &middot; threshold lines C1.0 / M1.0 / X1.0</span></div>"
        )
        show_chart(
            _window_figure(np.asarray(windows[row_index], dtype=float), stamp),
            key="inspector_window",
        )
        md(
            '<p class="prenote">The three traces are the same half-hour bins the 1D CNN receives as a '
            "(4, 48) tensor (XRSA mean is the fourth channel). HGB sees 39 hand-built summaries of this "
            f"window; persistence sees only the maximum XRSB bin ({float(features[row_index, feature_names.index('max_24h')]):.2f}).</p>"
        )
    with right:
        md(_feature_audit_html(features[row_index], feature_names, train_mu, train_sd))


def render_explorer(bundle: dict) -> None:
    md(
        section_head(
            "LIGHT-CURVE EXPLORER",
            "Open a flare. Read the hour before it.",
            "Two ways into the record: browse the SDO/AIA gallery of real eruptions or open any decision "
            "hour to inspect its GOES-15 input window, the four model verdicts and the engineered features.",
        )
    )
    render_inspector(bundle)
    render_gallery(bundle)
