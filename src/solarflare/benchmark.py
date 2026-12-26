"""Forecast lab: threshold playground, trade-off curves, event coverage and subgroups."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from .metrics import event_coverage, expected_calibration_error
from .ui import (
    LAB_MODELS,
    MODEL_ORDER,
    MODELS,
    PROB_MODELS,
    base_figure,
    esc,
    fmt,
    fmt_int,
    md,
    section_head,
    show_chart,
    tag,
)

MODEL_CHOICES = {
    "Persistence": "persistence",
    "Boosting": "hist_gradient_boosting",
    "1D CNN": "cnn_1d",
}
SPLIT_CHOICES = {"Validation 2015": "validation", "Test 2016": "test"}


def live_metrics(
    y_true: np.ndarray, scores: np.ndarray, threshold: float, *, probabilities: bool
) -> dict:
    """Thresholded metrics for one model, split and slider value."""
    y = np.asarray(y_true, dtype=int)
    values = np.asarray(scores, dtype=float)
    pred = (values >= threshold).astype(int)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y, pred, labels=[0, 1]).ravel())
    positive = tp + fn
    negative = tn + fp
    out = {
        "n": int(len(y)),
        "positives": int(positive),
        "threshold": float(threshold),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "specificity": float(tn / negative) if negative else 0.0,
        "f1": float(f1_score(y, pred, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "accuracy": float((pred == y).mean()) if len(y) else 0.0,
        "alert_rate": float(pred.mean()) if len(y) else 0.0,
        "alert_hours": int(pred.sum()),
        "brier": None,
        "ece": None,
    }
    if probabilities:
        clipped = np.clip(values, 1e-6, 1.0 - 1e-6)
        out["brier"] = float(brier_score_loss(y, clipped))
        out["ece"] = expected_calibration_error(y, clipped, n_bins=10)
    return out


def _op_point(y: np.ndarray, scores: np.ndarray, threshold: float) -> tuple[float, float]:
    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)
    pred = scores >= threshold
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int(((~pred) & (y == 1)).sum())
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    return float(recall), float(precision)


def _threshold_text(key: str, value: float) -> str:
    return f"{value:.4f}"


def _live_card_html(
    model_key: str,
    split: str,
    live: dict,
    committed: float,
    *,
    probabilities: bool,
) -> str:
    meta = MODELS[model_key]
    accent = meta["color"]
    split_name = "Validation 2015" if split == "validation" else "Test 2016"
    zero = lambda value: " zero" if value == 0 else ""  # noqa: E731
    mini = [
        ("Precision", fmt(live["precision"])),
        ("Recall", fmt(live["recall"])),
        ("Specificity", fmt(live["specificity"])),
        ("F1", fmt(live["f1"])),
        ("Balanced acc.", fmt(live["balanced_accuracy"])),
        ("Alert rate", f"{100.0 * live['alert_rate']:.1f}%"),
    ]
    mini_html = "".join(
        f'<div class="mini"><div class="mv">{value}</div><div class="ml">{label}</div></div>'
        for label, value in mini
    )
    delta = live["threshold"] - committed
    source = (
        f"committed validation threshold {_threshold_text(model_key, committed)}"
        if abs(delta) < 5e-4
        else f"validation-selected threshold {_threshold_text(model_key, committed)} &middot; slider {delta:+.4f}"
    )
    tail = (
        f"Brier {fmt(live['brier'])} &middot; ECE {fmt(live['ece'])}"
        if probabilities
        else "uncalibrated log10 flux score &middot; Brier / ECE n/a"
    )
    return (
        '<div class="split-card">'
        '<div class="split-head">'
        f'<h3 style="color:{accent}">{esc(meta["short"])} &middot; {split_name}</h3>'
        f"<span>{fmt_int(live['n'])} hours &middot; {fmt_int(live['positives'])} positive</span>"
        "</div>"
        '<div class="cm">'
        '<div></div><div class="h">call clear</div><div class="h">call alert</div>'
        '<div class="rl">actual<br>no M1.0+</div>'
        f'<div class="cell tn{zero(live["tn"])}"><div class="cv">{fmt_int(live["tn"])}</div><div class="cl">Correct clear</div></div>'
        f'<div class="cell fp{zero(live["fp"])}"><div class="cv">{fmt_int(live["fp"])}</div><div class="cl">False alarm hours</div></div>'
        '<div class="rl">actual<br>M1.0+</div>'
        f'<div class="cell fn{zero(live["fn"])}"><div class="cv">{fmt_int(live["fn"])}</div><div class="cl">Missed positive hours</div></div>'
        f'<div class="cell tp{zero(live["tp"])}"><div class="cv">{fmt_int(live["tp"])}</div><div class="cl">True alert hours</div></div>'
        "</div>"
        f'<div class="mini-stats">{mini_html}</div>'
        f'<p class="prenote">Alert hours <b>{fmt_int(live["alert_hours"])} of {fmt_int(live["n"])}</b> &middot; '
        f"{source}<br>{tail}</p>"
        "</div>"
    )


def _pr_figure(bundle: dict, split: str, model_key: str, threshold: float) -> go.Figure:
    ds = bundle["ds"]
    pred = bundle["pred"]
    thresholds = bundle["thresholds"]
    mask = ds["split"] == split
    y = np.asarray(ds["y"])[mask].astype(int)
    fig = base_figure(height=352, margin={"l": 6, "r": 14, "t": 10, "b": 86})
    prevalence = float(y.mean()) if len(y) else 0.0
    fig.add_hline(y=prevalence, line_width=1, line_color="rgba(148,164,189,.45)", line_dash="dash")
    fig.add_annotation(
        x=1.0,
        xref="paper",
        xanchor="right",
        y=prevalence,
        yshift=7,
        text=f"{split} prevalence {100.0 * prevalence:.1f}%",
        showarrow=False,
        font={"family": "'JetBrains Mono', monospace", "size": 9.5, "color": "#94a4bd"},
    )
    selected_scores = np.asarray(pred[model_key])[mask].astype(float)
    for key in LAB_MODELS:
        meta = MODELS[key]
        scores = np.asarray(pred[key])[mask].astype(float)
        precision, recall, _ = precision_recall_curve(y, scores)
        if len(precision) > 600:
            keep = np.unique(np.linspace(0, len(precision) - 1, 600).astype(int))
            precision, recall = precision[keep], recall[keep]
        ap = float(average_precision_score(y, scores))
        fig.add_trace(
            go.Scatter(
                x=recall,
                y=precision,
                mode="lines",
                line={"color": meta["color"], "width": 2.2},
                name=f"{meta['short']} \u00b7 AP {ap:.3f}",
                hovertemplate="recall %{x:.3f} &middot; precision %{y:.3f}<extra>"
                + f"{meta['short']} {split}</extra>",
            )
        )
        op_recall, op_precision = _op_point(y, scores, float(thresholds[key]))
        fig.add_trace(
            go.Scatter(
                x=[op_recall],
                y=[op_precision],
                mode="markers",
                marker={
                    "symbol": "star",
                    "size": 12,
                    "color": meta["color"],
                    "line": {"color": "#05080f", "width": 1.2},
                },
                showlegend=False,
                customdata=[[float(thresholds[key])]],
                hovertemplate="committed threshold %{customdata:.4f}<br>recall %{x:.3f} &middot; precision %{y:.3f}<extra>"
                + f"{meta['short']} validation cut</extra>",
            )
        )
    cur_recall, cur_precision = _op_point(y, selected_scores, threshold)
    selected_color = MODELS[model_key]["color"]
    fig.add_trace(
        go.Scatter(
            x=[cur_recall],
            y=[cur_precision],
            mode="markers",
            marker={
                "symbol": "circle-open",
                "size": 15,
                "color": "#f5f8fe",
                "line": {"width": 2.4, "color": selected_color},
            },
            name="Current slider",
            hovertemplate="slider threshold<br>recall %{x:.3f} &middot; precision %{y:.3f}<extra></extra>",
        )
    )
    fig.update_layout(
        showlegend=True,
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.19,
            "x": 0,
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"size": 10, "color": "#a9b8d0"},
        },
        xaxis_title="recall (hours with M1.0+ in next 24 h)",
        yaxis_title="precision",
        xaxis_range=[-0.02, 1.02],
        yaxis_range=[-0.03, 1.05],
    )
    return fig


def _roc_figure(bundle: dict) -> go.Figure:
    ds = bundle["ds"]
    pred = bundle["pred"]
    fig = base_figure(height=352, margin={"l": 6, "r": 12, "t": 10, "b": 96})
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            line={"color": "rgba(148,164,189,.4)", "width": 1, "dash": "dash"},
            name="Chance (0.50)",
            hoverinfo="skip",
        )
    )
    for split in ("test", "validation"):
        mask = ds["split"] == split
        y = np.asarray(ds["y"])[mask].astype(int)
        is_test = split == "test"
        for key in LAB_MODELS:
            meta = MODELS[key]
            scores = np.asarray(pred[key])[mask].astype(float)
            fpr, tpr, _ = roc_curve(y, scores)
            auc = float(roc_auc_score(y, scores))
            if len(fpr) > 600:
                keep = np.unique(np.linspace(0, len(fpr) - 1, 600).astype(int))
                fpr, tpr = fpr[keep], tpr[keep]
            fig.add_trace(
                go.Scatter(
                    x=fpr,
                    y=tpr,
                    mode="lines",
                    line={
                        "color": meta["color"],
                        "width": 2.3 if is_test else 1.3,
                        "dash": "solid" if is_test else "dot",
                    },
                    opacity=1.0 if is_test else 0.55,
                    name=f"{meta['short']} {'test' if is_test else 'val'} {auc:.3f}",
                    hovertemplate="FPR %{x:.3f} &middot; TPR %{y:.3f}<extra>"
                    + f"{meta['short']} {split}</extra>",
                )
            )
    fig.update_layout(
        showlegend=True,
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.21,
            "x": 0,
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"size": 9.8, "color": "#a9b8d0"},
        },
        xaxis_title="false positive rate",
        yaxis_title="true positive rate",
        xaxis_range=[-0.02, 1.02],
        yaxis_range=[-0.02, 1.03],
    )
    return fig


def _calibration_figure(bundle: dict) -> go.Figure:
    metrics = bundle["metrics"]
    fig = base_figure(height=352, margin={"l": 6, "r": 12, "t": 10, "b": 96})
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            line={"color": "rgba(148,164,189,.45)", "width": 1, "dash": "dash"},
            name="Perfect calibration",
            hoverinfo="skip",
        )
    )
    for key in PROB_MODELS:
        meta = MODELS[key]
        for split in ("test", "validation"):
            rows = metrics["models"][key]["calibration"][split]
            if not rows:
                continue
            x = [float(row["mean_predicted"]) for row in rows]
            y = [float(row["observed_positive_rate"]) for row in rows]
            counts = [int(row["count"]) for row in rows]
            lows = [float(row["low"]) for row in rows]
            highs = [float(row["high"]) for row in rows]
            max_count = max(counts)
            sizes = [5.0 + 12.0 * np.sqrt(count / max_count) for count in counts]
            ece = float(metrics["models"][key][split]["ece"])
            is_test = split == "test"
            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=y,
                    mode="lines+markers",
                    line={
                        "color": meta["color"],
                        "width": 2.1 if is_test else 1.3,
                        "dash": "solid" if is_test else "dot",
                    },
                    opacity=1.0 if is_test else 0.55,
                    marker={
                        "size": sizes,
                        "color": meta["color"],
                        "line": {"color": "#05080f", "width": 1.0},
                    },
                    name=f"{meta['short']} {'test' if is_test else 'val'} \u00b7 ECE {ece:.3f}",
                    customdata=np.column_stack([counts, lows, highs]),
                    hovertemplate="mean predicted %{x:.3f}<br>observed %{y:.3f}<br>"
                    "n = %{customdata[0]} &middot; bin [%{customdata[1]:.1f}, %{customdata[2]:.1f})<extra>"
                    + f"{meta['short']} {split}</extra>",
                )
            )
    fig.update_layout(
        showlegend=True,
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.21,
            "x": 0,
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"size": 9.8, "color": "#a9b8d0"},
        },
        xaxis_title="mean predicted probability (10 equal-width bins)",
        yaxis_title="observed positive rate",
        xaxis_range=[-0.02, 1.02],
        yaxis_range=[-0.02, 1.04],
    )
    return fig


def _transfer_table_html(metrics: dict) -> str:
    rows: list[str] = []
    for key in MODEL_ORDER:
        meta = MODELS[key]
        entry = metrics["models"][key]
        val, test = entry["validation"], entry["test"]
        row_class = "best" if key == "persistence" else ("dim" if key == "climatology" else "")
        badge = ""
        if key == "persistence":
            badge = " " + tag("best transfer", "best")
        elif key == "cnn_1d":
            badge = " " + tag("top ranking", "teal")
        rows.append(
            f'<tr class="{row_class}">'
            f'<td class="l"><span class="model-name"><span class="swatch" style="background:{meta["color"]}"></span>'
            f"{esc(meta['label'])}</span>{badge}</td>"
            f"<td>{_threshold_text(key, float(entry['threshold']))}</td>"
            f"<td>{'prob.' if meta['probabilities'] else 'log10 flux'}</td>"
            f"<td>{fmt(val['balanced_accuracy'])}</td><td>{fmt(test['balanced_accuracy'])}</td>"
            f"<td>{fmt(val['f1'])}</td><td>{fmt(test['f1'])}</td>"
            f"<td>{100.0 * val['alert_rate']:.1f}%</td><td>{100.0 * test['alert_rate']:.1f}%</td>"
            f"<td>{fmt(test['recall'])}</td><td>{fmt(test['specificity'])}</td>"
            "</tr>"
        )
    return (
        '<div class="table-wrap"><table class="rank compact">'
        "<thead><tr>"
        '<th class="l">Rung</th><th>Threshold</th><th>Unit</th>'
        '<th class="grp-start">Val bal. acc.</th><th>Test bal. acc.</th>'
        "<th>Val F1</th><th>Test F1</th>"
        "<th>Val alert</th><th>Test alert</th><th>Test recall</th><th>Test specificity</th>"
        "</tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )


def _coverage_summary(metrics: dict) -> dict[str, dict]:
    return {key: metrics["models"][key]["event_coverage"]["test"] for key in LAB_MODELS}


def _coverage_tiles_html(metrics: dict) -> str:
    covs = _coverage_summary(metrics)
    tiles: list[str] = []
    for key in LAB_MODELS:
        meta = MODELS[key]
        cov = covs[key]
        total = int(cov["episodes_total"])
        covered = int(cov["episodes_covered"])
        lead = cov["median_lead_hours"]
        badge = (
            tag("all episodes", "good")
            if covered == total
            else tag(f"{total - covered} missed", "bad")
        )
        lead_text = f"{float(lead):.1f} h" if lead is not None else "\u2014"
        tiles.append(
            '<div class="cov-card">'
            '<div class="cv-top">'
            f'<div class="cv-name"><span class="swatch" style="background:{meta["color"]}"></span>{esc(meta["label"])}</div>'
            f"{badge}</div>"
            f'<div class="cv-big">{covered}<small>/ {total} episodes warned</small></div>'
            '<div class="cv-sub">'
            f"Median lead <b>{lead_text}</b> &middot; <b>{fmt_int(cov['alert_hours'])}</b> alert hours<br>"
            f"<b>{fmt_int(cov['true_alert_runs'])}</b> true runs / <b>{fmt_int(cov['false_alert_runs'])}</b> false-alarm runs"
            "</div></div>"
        )
    return f'<div class="cov-grid">{"".join(tiles)}</div>'


def _coverage_note_html(metrics: dict) -> str:
    covs = _coverage_summary(metrics)
    missed_parts: list[str] = []
    for key in LAB_MODELS:
        missed = [ep for ep in covs[key]["episodes"] if not ep["covered"]]
        if missed:
            items = []
            for ep in sorted(missed, key=lambda row: str(row["start_utc"])):
                items.append(
                    f"{esc(ep['episode_id'])} ({esc(ep['peak_class'])}, {str(ep['start_utc'])[:10]})"
                )
            missed_parts.append(f"<b>{esc(MODELS[key]['short'])}</b> missed " + " and ".join(items))
    clim = metrics["models"]["climatology"]["event_coverage"]["test"]
    return (
        '<div class="note warm" style="margin-top:12px"><b>How coverage is counted.</b> '
        "An episode is <em>warned</em> when at least one hourly alert falls inside the 24 h before its "
        "start; lead is measured from the first alert in that window to the episode start. A run is a "
        "contiguous block of hourly alerts; a run is a <em>false-alarm</em> run when it overlaps no "
        "episode's pre-window. "
        + "; ".join(missed_parts)
        + ". "
        + f"<b>1D CNN</b> warned on {covs['cnn_1d']['episodes_covered']}/{covs['cnn_1d']['episodes_total']} "
        f"episodes (median lead {float(covs['cnn_1d']['median_lead_hours']):.1f} h) at the cost of "
        f"{fmt_int(covs['cnn_1d']['false_alert_runs'])} false-alarm runs. "
        f"Climatology alerts every hour ({clim['episodes_covered']}/{clim['episodes_total']}, "
        f"{fmt_int(clim['false_alert_runs'])} false-alarm runs) yet its test F1 is "
        f"{fmt(metrics['models']['climatology']['test']['f1'])}.</div>"
    )


def _episode_table_html(metrics: dict) -> str:
    covs = _coverage_summary(metrics)
    by_model: dict[str, dict[str, dict]] = {}
    meta: dict[str, dict] = {}
    for key, cov in covs.items():
        by_model[key] = {}
        for ep in cov["episodes"]:
            by_model[key][ep["episode_id"]] = ep
            meta.setdefault(ep["episode_id"], ep)
    ordered = sorted(meta.values(), key=lambda ep: str(ep["start_utc"]))
    rows: list[str] = []
    for ep in ordered:
        eid = ep["episode_id"]
        start = str(ep["start_utc"])[:16]
        cells = [
            f'<td class="l" style="font-family:\'JetBrains Mono\',monospace;font-size:11.5px">{esc(eid)}</td>',
            f"<td>{esc(start)}</td>",
            f'<td style="color:#ffd9a6">{esc(ep["peak_class"])}</td>',
        ]
        for key in LAB_MODELS:
            entry = by_model[key].get(eid)
            if entry is None:
                cell = '<span class="cov na">excluded</span>'
            elif entry["covered"]:
                cell = f'<span class="cov yes">&#10003; {float(entry["lead_hours"]):.1f} h</span>'
            else:
                cell = '<span class="cov no">&mdash; missed</span>'
            cells.append(f'<td class="grp-start">{cell}</td>')
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return (
        '<div class="table-wrap"><table class="rank compact">'
        "<thead><tr>"
        '<th class="l">Episode</th><th>Start (UTC)</th><th>Peak class</th>'
        f'<th class="grp-start" style="color:{MODELS["persistence"]["color"]}">Persistence lead</th>'
        f'<th style="color:{MODELS["hist_gradient_boosting"]["color"]}">HGB lead</th>'
        f'<th style="color:{MODELS["cnn_1d"]["color"]}">1D CNN lead</th>'
        "</tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )


def _subgroups_html(metrics: dict) -> str:
    base = metrics["models"]["persistence"]["test_subgroups"]
    rows: list[str] = []
    for kind in ("by_quarter", "by_prior_activity"):
        for index, entry in enumerate(base[kind]):
            cells = [
                f'<td class="grp">{esc(entry["quarter"] if kind == "by_quarter" else entry["group"])}</td>',
                f"<td>{fmt_int(entry['n'])}</td>",
                f"<td>{fmt_int(entry['positives'])}</td>",
            ]
            for key in LAB_MODELS:
                sg = metrics["models"][key]["test_subgroups"][kind][index]
                cells.append(f'<td class="grp-start">{fmt(sg.get("recall"))}</td>')
                cells.append(f"<td>{fmt(sg.get('false_positive_rate'))}</td>")
            rows.append("<tr>" + "".join(cells) + "</tr>")
    header = (
        "<thead><tr>"
        '<th class="l" rowspan="2">Test subgroup</th><th rowspan="2">Hours</th><th rowspan="2">Pos.</th>'
        f'<th colspan="2" class="grp-start" style="text-align:center;color:{MODELS["persistence"]["color"]}">Persistence</th>'
        f'<th colspan="2" class="grp-start" style="text-align:center;color:{MODELS["hist_gradient_boosting"]["color"]}">HGB</th>'
        f'<th colspan="2" class="grp-start" style="text-align:center;color:{MODELS["cnn_1d"]["color"]}">1D CNN</th>'
        "</tr><tr>"
        '<th class="grp-start">Recall</th><th>FPR</th>'
        '<th class="grp-start">Recall</th><th>FPR</th>'
        '<th class="grp-start">Recall</th><th>FPR</th>'
        "</tr></thead>"
    )
    return (
        '<div class="table-wrap"><table class="rank compact">'
        f"{header}<tbody>{''.join(rows)}</tbody></table></div>"
    )


def render_benchmark(bundle: dict) -> None:
    metrics = bundle["metrics"]
    ds = bundle["ds"]
    pred = bundle["pred"]
    thresholds = bundle["thresholds"]
    splits = ds["split"]
    y_all = np.asarray(ds["y"], dtype=int)

    md(
        section_head(
            "FORECAST LAB",
            "How many flares would trigger a warning?",
            "Live recompute from committed predictions &middot; validation-selected thresholds are the starting point<br>"
            "Every slider move is a what-if on held-out data, not a new model selection",
            teal=True,
        )
    )

    model_col, split_col, slider_col = st.columns([1.12, 0.82, 2.06], vertical_alignment="bottom")
    with model_col:
        model_label = st.segmented_control(
            "Model",
            list(MODEL_CHOICES),
            default="Persistence",
            key="lab_model",
        )
    with split_col:
        split_label = st.segmented_control(
            "Split",
            list(SPLIT_CHOICES),
            default="Test 2016",
            key="lab_split",
        )
    model_key = MODEL_CHOICES.get(model_label or "Persistence", "persistence")
    split = SPLIT_CHOICES.get(split_label or "Test 2016", "test")
    model_meta = MODELS[model_key]
    probabilities = bool(model_meta["probabilities"])
    committed = float(thresholds[model_key])
    if model_key == "persistence":
        low, high, step = -7.0, -4.0, 0.001
        slider_label = "Decision threshold \u00b7 log10 max XRSB (W/m\u00b2)"
    else:
        low, high, step = 0.0, 1.0, 0.001
        slider_label = "Decision threshold \u00b7 probability"
    snapped = min(max(round((committed - low) / step) * step + low, low), high)
    fixed = st.toggle(
        "Use the exact validation threshold",
        value=True,
        key="fixed_cut",
        help="Switch off to explore the slider setting.",
    )
    with slider_col:
        threshold = st.slider(
            slider_label,
            low,
            high,
            round(snapped, 3),
            step,
            key=f"lab_thr_{model_key}",
            disabled=fixed,
        )
    if fixed:
        threshold = committed

    mask = splits == split
    y_active = y_all[mask]
    scores_active = np.asarray(pred[model_key])[mask].astype(float)
    live = live_metrics(y_active, scores_active, threshold, probabilities=probabilities)

    left, right = st.columns([1.0, 1.0], gap="medium")
    with left:
        md(_live_card_html(model_key, split, live, committed, probabilities=probabilities))
    with right:
        md(
            '<div class="chart-title" style="margin-top:0"><h3>Precision&ndash;recall trade-off</h3>'
            f"<span>{'2015 validation' if split == 'validation' else '2016 test'} curves &middot; "
            "stars = committed validation cut &middot; ring = current slider</span></div>"
        )
        show_chart(_pr_figure(bundle, split, model_key, threshold), key="lab_pr")

    coverage = event_coverage(
        ds["times"][mask],
        (scores_active >= threshold).astype(int),
        ds["events"],
        "2015-01-01" if split == "validation" else "2016-01-01",
        "2016-01-01" if split == "validation" else "2017-01-01",
    )
    with st.card(
        "Warnings before each episode",
        icon=":material/radar:",
        caption=f"{model_label} · {split_label} · threshold {threshold:.6f}",
    ):
        with st.grid(columns=4, min_column_width=150):
            st.metric(
                "Episodes warned", f"{coverage['episodes_covered']} / {coverage['episodes_total']}"
            )
            st.metric("False alarm runs", coverage["false_alert_runs"])
            st.metric("Hours on alert", f"{coverage['alert_hours']:,}")
            lead = coverage["median_lead_hours"]
            st.metric("Median lead", f"{lead:.1f} h" if lead is not None else "—")
        st.caption(
            "An alert must precede the start by at most 24 hours. A gap breaks a run. Episodes with fewer than 12 available hours are excluded. The tables below retain the original thresholds."
        )
        records = pd.DataFrame(coverage["episodes"]).assign(model=model_key, threshold=threshold)
        with st.expander("Review episode times and missed warnings"):
            st.dataframe(
                records[
                    [
                        "episode_id",
                        "start_utc",
                        "peak_class",
                        "covered",
                        "first_alert_utc",
                        "lead_hours",
                    ]
                ],
                hide_index=True,
                alt="Every eligible flare with its first warning or missed status",
            )
        st.download_button(
            "Export warning log",
            records.to_csv(index=False),
            file_name=f"{model_key}-{split}-warnings.csv",
            mime="text/csv",
            icon=":material/download:",
            on_click="ignore",
        )
    md(
        section_head(
            "DISCRIMINATION & CALIBRATION",
            "Ranking, transfer and probability honesty",
            "ROC curves: 2015 validation dotted, 2016 test solid &middot; reliability: 10 equal-width bins<br>"
            "Persistence has no probability output, so it is absent from the reliability chart",
        )
    )
    left, right = st.columns([1.0, 1.0], gap="medium")
    with left:
        md(
            '<div class="chart-title" style="margin-top:0"><h3>ROC curves</h3>'
            "<span>dotted = validation 2015 &middot; solid = test 2016</span></div>"
        )
        show_chart(_roc_figure(bundle), key="lab_roc")
    with right:
        md(
            '<div class="chart-title" style="margin-top:0"><h3>Reliability diagram</h3>'
            "<span>marker area scales with bin count &middot; dotted = validation 2015</span></div>"
        )
        show_chart(_calibration_figure(bundle), key="lab_calibration")
    hgb, cnn = (metrics["models"][key] for key in PROB_MODELS)
    md(
        '<div class="note"><b>What survives the drift.</b> Test prevalence is '
        f"{100.0 * float(metrics['prevalence_shift']['test_positive_rate']):.1f}% against "
        f"{100.0 * float(metrics['prevalence_shift']['train_positive_rate']):.1f}% in training, yet both "
        "probability models remain close to the diagonal on 2016 (HGB Brier "
        f"{fmt(hgb['test']['brier'])} / ECE {fmt(hgb['test']['ece'])}; CNN Brier "
        f"{fmt(cnn['test']['brier'])} / ECE {fmt(cnn['test']['ece'])}). Their ranking also improves out of "
        f"sample (HGB validation ROC-AUC {fmt(hgb['validation']['roc_auc'])} &rarr; test "
        f"{fmt(hgb['test']['roc_auc'])}; CNN {fmt(cnn['validation']['roc_auc'])} &rarr; "
        f"{fmt(cnn['test']['roc_auc'])}). The weak spot is the single 2015-selected decision threshold, "
        "which misses many positives in the much quieter 2016 year.</div>"
    )

    md(
        section_head(
            "THRESHOLD TRANSFER",
            "One validation cut, three held-out outcomes",
            "Thresholds chosen on 2015 by maximum balanced accuracy (ties: F1, then median of winning cuts)<br>"
            "Applied unchanged to 2016; test never consulted for selection",
        )
    )
    md(_transfer_table_html(metrics))
    md(
        '<div class="note warm"><b>Persistence caught more positive hours.</b> CNN leads on ROC-AUC '
        f"(test ROC-AUC {fmt(cnn['test']['roc_auc'])}, PR-AUC {fmt(cnn['test']['pr_auc'])}) but its "
        f"validation cut ({cnn['threshold']:.4f}) calls only {fmt(cnn['test']['recall'])} of positive test hours; HGB's "
        f"validation recall {fmt(hgb['validation']['recall'])} drops to {fmt(hgb['test']['recall'])} on "
        f"test. Persistence's unfitted threshold holds recall {fmt(metrics['models']['persistence']['test']['recall'])} "
        f"and balanced accuracy {fmt(metrics['models']['persistence']['test']['balanced_accuracy'])} with "
        f"{fmt_int(metrics['models']['persistence']['event_coverage']['test']['false_alert_runs'])} "
        "false-alarm runs.</div>"
    )

    md(
        section_head(
            "EVENT COVERAGE",
            "Did any alert arrive before the flare?",
            "13 M1.0+ episodes in the 2016 test year &middot; all M-class, zero X-class<br>"
            "A 24 h pre-episode window is warned if at least one hourly decision inside it is an alert",
        )
    )
    md(_coverage_tiles_html(metrics))
    md(_episode_table_html(metrics))
    md(_coverage_note_html(metrics))

    md(
        section_head(
            "SUBGROUP ERRORS",
            "Where the misses and false alarms concentrate",
            "Held-out 2016 test split &middot; recall = P(alert | M1.0+ next 24 h); FPR = P(alert | no M1.0+)<br>"
            "Quiet = zero minutes at or above M1.0 in the 24 h input window; active = at least one",
        )
    )
    md(_subgroups_html(metrics))
    base = metrics["models"]["persistence"]["test_subgroups"]["by_prior_activity"]
    quiet, active = base[0], base[1]
    hgb_act = metrics["models"]["hist_gradient_boosting"]["test_subgroups"]["by_prior_activity"][1]
    cnn_act = metrics["models"]["cnn_1d"]["test_subgroups"]["by_prior_activity"][1]
    hgb_quiet = metrics["models"]["hist_gradient_boosting"]["test_subgroups"]["by_prior_activity"][
        0
    ]
    cnn_quiet = metrics["models"]["cnn_1d"]["test_subgroups"]["by_prior_activity"][0]
    md(
        '<div class="note"><b>Activity dominates the error pattern.</b> In 2016 the prior-24 h active '
        f"group holds {fmt_int(active['positives'])} positives in {fmt_int(active['n'])} hours "
        f"({100.0 * active['positive_rate']:.1f}% base rate); the quiet group has {fmt_int(quiet['positives'])} "
        f"positives in {fmt_int(quiet['n'])} hours ({100.0 * quiet['positive_rate']:.2f}%). On active hours "
        f"recall rises to HGB {fmt(hgb_act['recall'])} / CNN {fmt(cnn_act['recall'])} / persistence "
        f"{fmt(active['recall'])}, but so does the false-positive rate (HGB {fmt(hgb_act['false_positive_rate'])} "
        f"/ CNN {fmt(cnn_act['false_positive_rate'])} / persistence {fmt(active['false_positive_rate'])}). "
        f"Quiet hours are mostly correct clears: HGB FPR {fmt(hgb_quiet['false_positive_rate'])}, CNN "
        f"{fmt(cnn_quiet['false_positive_rate'])}. Quarter 2 (Apr&ndash;Jun) has only "
        f"{fmt_int(metrics['models']['persistence']['test_subgroups']['by_quarter'][1]['positives'])} positive hours and the learned models catch very few of them "
        f"(HGB recall {fmt(metrics['models']['hist_gradient_boosting']['test_subgroups']['by_quarter'][1]['recall'])}, "
        f"CNN {fmt(metrics['models']['cnn_1d']['test_subgroups']['by_quarter'][1]['recall'])}).</div>"
    )
