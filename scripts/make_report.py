"""Build the Solar Flare Forecasting v0.2.0 executive PDF and its figures.

Every number is read from committed artifacts in ``reports/`` and ``data/processed/``;
the script writes:

- reports/daily_lightcurve.png
- reports/model_comparison.png
- reports/roc_pr_curves.png
- reports/event_leads.png
- reports/signal_overfit.png
- reports/solar_flare_forecasting_executive_brief.pdf
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.patches import Patch
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    Image,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
PROCESSED = ROOT / "data" / "processed"
IMAGES = PROCESSED / "images"

# Print palette: ink + teal + amber, warm paper notes, muted slate rules.
INK = colors.HexColor("#0b1220")
MUTED = colors.HexColor("#5b6779")
SOFT = colors.HexColor("#7c8ea8")
RULE = colors.HexColor("#d9e0ea")
TEAL = colors.HexColor("#0e7490")
GOLD = colors.HexColor("#b45309")
CORAL = colors.HexColor("#be123c")
PALE = colors.HexColor("#f5f7fa")
PALE_WARM = colors.HexColor("#fff6e9")
PALE_TEAL = colors.HexColor("#eef8fb")
WHITE = colors.HexColor("#ffffff")
INK_SOFT = colors.HexColor("#1f2937")

MODEL_ORDER = ["climatology", "persistence", "hist_gradient_boosting", "cnn_1d"]
MODEL_NAMES = {
    "climatology": "Climatology",
    "persistence": "Persistence (24 h max)",
    "hist_gradient_boosting": "HGB (39 features)",
    "cnn_1d": "1D CNN (4 × 48 window)",
}
MODEL_SHORT = {
    "climatology": "Climatology",
    "persistence": "Persistence",
    "hist_gradient_boosting": "HGB",
    "cnn_1d": "1D CNN",
}
# Saturated on-white versions of the app's rung colours (light blue reads poorly in print).
MPL_COLORS = {
    "climatology": "#94a3b8",
    "persistence": "#2563eb",
    "hist_gradient_boosting": "#d97706",
    "cnn_1d": "#0e7490",
}
TOTAL_PAGES = 5
PAGE_W, PAGE_H = letter
MARGIN_X = 0.65 * inch
CONTENT_W = PAGE_W - 2 * MARGIN_X


# --------------------------------------------------------------------------- charts
def _setup_matplotlib() -> None:
    ttf_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    for name in ("DejaVuSans.ttf", "DejaVuSans-Bold.ttf", "DejaVuSansMono.ttf"):
        path = ttf_dir / name
        if path.exists():
            font_manager.fontManager.addfont(str(path))
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.2,
            "axes.edgecolor": "#cbd5e1",
            "axes.labelcolor": "#334155",
            "axes.titlecolor": "#0b1220",
            "xtick.color": "#475569",
            "ytick.color": "#475569",
            "axes.grid": True,
            "grid.color": "#e2e8f0",
            "grid.linewidth": 0.6,
            "axes.axisbelow": True,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "legend.frameon": False,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
        }
    )


def _register_reportlab_fonts() -> None:
    ttf_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    pdfmetrics.registerFont(TTFont("DejaVu", str(ttf_dir / "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont("DejaVu-Bold", str(ttf_dir / "DejaVuSans-Bold.ttf")))
    pdfmetrics.registerFont(TTFont("DejaVu-Oblique", str(ttf_dir / "DejaVuSans-Oblique.ttf")))
    pdfmetrics.registerFont(TTFont("DejaVuMono", str(ttf_dir / "DejaVuSansMono.ttf")))
    pdfmetrics.registerFontFamily(
        "DejaVu", normal="DejaVu", bold="DejaVu-Bold", italic="DejaVu-Oblique"
    )


def _clean_axes(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot_daily_lightcurve(daily: pd.DataFrame) -> Path:
    fig, ax = plt.subplots(figsize=(7.2, 2.55))
    spans = [
        ("Train 2012–2014", "2012-01-01", "2015-01-01", "#f1f5f9"),
        ("Validation 2015", "2015-01-01", "2016-01-01", "#e0f2fe"),
        ("Test 2016", "2016-01-01", "2017-01-01", "#fef3c7"),
    ]
    for label, start, end, shade in spans:
        left, right = pd.Timestamp(start), pd.Timestamp(end)
        ax.axvspan(left, right, color=shade, zorder=0, linewidth=0)
        mid = left + (right - left) / 2
        ax.text(
            mid,
            1.012,
            label,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=7.2,
            color="#475569",
        )
    ax.grid(axis="x", visible=False)
    ax.axhline(1e-5, color="#be123c", linewidth=0.8, linestyle=(0, (5, 3)), zorder=2)
    ax.axhline(1e-4, color="#7c2d12", linewidth=0.8, linestyle=(0, (5, 3)), zorder=2)
    ax.text(
        pd.Timestamp("2012-01-08"),
        1.12e-5,
        "M1.0 = 1e-5 W/m²",
        fontsize=6.9,
        color="#be123c",
        va="bottom",
    )
    ax.text(
        pd.Timestamp("2012-01-08"),
        1.12e-4,
        "X1.0 = 1e-4 W/m²",
        fontsize=6.9,
        color="#7c2d12",
        va="bottom",
    )
    valid = daily.dropna(subset=["xrsb_max"])
    ax.plot(
        valid["date"],
        valid["xrsb_max"],
        color="#d97706",
        linewidth=0.85,
        zorder=3,
        solid_capstyle="round",
    )
    peaks = [
        ("2012-03-07", "X5.4", (8, 4)),
        ("2013-05-14", "X3.2", (-6, 10)),
        ("2014-02-25", "X5.0", (6, 8)),
        ("2016-07-23", "M7.6", (5, 6)),
    ]
    for day, label, offset in peaks:
        row = daily.loc[daily["date"] == pd.Timestamp(day)].iloc[0]
        if pd.isna(row["xrsb_max"]):
            continue
        ax.scatter([row["date"]], [row["xrsb_max"]], s=17, color="#0b1220", zorder=4)
        ax.annotate(
            label,
            (row["date"], row["xrsb_max"]),
            xytext=offset,
            textcoords="offset points",
            fontsize=6.9,
            fontweight="bold",
            color="#0b1220",
        )
    ax.set_yscale("log")
    ax.set_ylim(5e-8, 1.1e-3)
    ax.set_xlim(pd.Timestamp("2012-01-01"), pd.Timestamp("2017-01-01"))
    ax.set_yticks([1e-7, 1e-6, 1e-5, 1e-4, 1e-3])
    ax.set_ylabel("daily max XRSB (W/m², log scale)")
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_minor_locator(mdates.MonthLocator(bymonth=(4, 7, 10)))
    ax.tick_params(axis="x", which="minor", length=1.8)
    _clean_axes(ax)
    fig.tight_layout()
    out = REPORTS / "daily_lightcurve.png"
    fig.savefig(out, dpi=190, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_model_comparison(metrics: dict) -> Path:
    panels = [("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC")]
    x = np.arange(len(MODEL_ORDER))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.05))
    for ax, (key, label) in zip(axes, panels, strict=True):
        val = [metrics["models"][m]["validation"][key] for m in MODEL_ORDER]
        test = [metrics["models"][m]["test"][key] for m in MODEL_ORDER]
        colors_ = [MPL_COLORS[m] for m in MODEL_ORDER]
        ax.bar(x - 0.19, val, width=0.36, color=colors_, alpha=0.36, edgecolor="white")
        ax.bar(x + 0.19, test, width=0.36, color=colors_, edgecolor="white", linewidth=0.6)
        for xs, values in ((x - 0.19, val), (x + 0.19, test)):
            for xi, height in zip(xs, values, strict=True):
                ax.annotate(
                    f"{height:.3f}",
                    (xi, height),
                    xytext=(0, 2),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=6.2,
                    color="#1f2937",
                )
        if key == "roc_auc":
            ax.axhline(0.5, color="#94a3b8", linewidth=0.8, linestyle="--")
            ax.set_ylim(0, 1.16)
        else:
            prev = metrics["prevalence_shift"]["test_positive_rate"]
            ax.axhline(prev, color="#be123c", linewidth=0.8, linestyle="--")
            ax.set_ylim(0, 0.66)
        ax.set_xticks(x, [MODEL_SHORT[m] for m in MODEL_ORDER], fontsize=7.2)
        ax.set_title(f"{label} · validation (pale) vs test (solid)", loc="left", fontsize=8.8)
        ax.grid(axis="x", visible=False)
        _clean_axes(ax)
    handles = [
        Patch(facecolor="#94a3b8", alpha=0.4, label="Validation 2015 (threshold + checkpoint)"),
        Patch(facecolor="#2563eb", label="Test 2016 (scored once, colour = model)"),
        plt.Line2D(
            [0],
            [0],
            color="#be123c",
            linewidth=0.9,
            linestyle="--",
            label=f"2016 prevalence ({prev:.1%}) / chance line",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=3,
        fontsize=6.9,
        bbox_to_anchor=(0.5, -0.055),
        handlelength=1.6,
        columnspacing=1.2,
    )
    fig.tight_layout(rect=(0, 0.055, 1, 1))
    out = REPORTS / "model_comparison.png"
    fig.savefig(out, dpi=190, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_roc_pr(predictions: pd.DataFrame, metrics: dict) -> Path:
    from sklearn.metrics import (
        average_precision_score,
        precision_recall_curve,
        roc_auc_score,
        roc_curve,
    )

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.35))
    ax_roc, ax_pr = axes
    for model in ("persistence", "hist_gradient_boosting", "cnn_1d"):
        color = MPL_COLORS[model]
        for split, split_code, style in (
            ("validation", 1, (0, (2.5, 2))),
            ("test", 2, "solid"),
        ):
            part = predictions[predictions["split"] == split_code]
            y_true = part["y"].to_numpy(dtype=int)
            score = part[model].to_numpy(dtype=float)
            fpr, tpr, _ = roc_curve(y_true, score)
            precision, recall, _ = precision_recall_curve(y_true, score)
            width = 1.5 if split == "test" else 1.0
            alpha = 1.0 if split == "test" else 0.72
            if split == "test":
                auc_val = roc_auc_score(y_true, score)
                ap_val = average_precision_score(y_true, score)
                label = (
                    f"{MODEL_SHORT[model]} · test AUC {auc_val:.3f} / AP {ap_val:.3f}"
                    f" · val AUC {metrics['models'][model]['validation']['roc_auc']:.3f}"
                )
            else:
                label = None
            ax_roc.plot(fpr, tpr, color=color, linestyle=style, linewidth=width, alpha=alpha)
            ax_pr.step(
                recall,
                precision,
                where="post",
                color=color,
                linestyle=style,
                linewidth=width,
                alpha=alpha,
                label=label,
            )
    ax_roc.plot([0, 1], [0, 1], color="#94a3b8", linewidth=0.8, linestyle="--")
    ax_roc.set_xlim(0, 1)
    ax_roc.set_ylim(0, 1.02)
    ax_roc.set_xlabel("false positive rate")
    ax_roc.set_ylabel("true positive rate")
    ax_roc.set_title(
        "ROC curves · 2016 test solid, 2015 validation dotted", loc="left", fontsize=8.7
    )
    prevalence = metrics["prevalence_shift"]["test_positive_rate"]
    ax_pr.axhline(prevalence, color="#be123c", linewidth=0.8, linestyle="--")
    ax_pr.text(
        0.015,
        prevalence + 0.03,
        f"test prevalence {prevalence:.1%}",
        ha="left",
        fontsize=6.4,
        color="#be123c",
    )
    ax_pr.set_xlim(0, 1)
    ax_pr.set_ylim(0, 1.0)
    ax_pr.set_xlabel("recall")
    ax_pr.set_ylabel("precision")
    ax_pr.set_title("Precision–recall · same colour and style key", loc="left", fontsize=8.7)
    ax_pr.legend(loc="upper right", fontsize=5.9, handlelength=1.5, labelspacing=0.3)
    for ax in axes:
        _clean_axes(ax)
    fig.tight_layout()
    out = REPORTS / "roc_pr_curves.png"
    fig.savefig(out, dpi=190, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_event_leads(metrics: dict) -> Path:
    episodes = metrics["models"]["cnn_1d"]["event_coverage"]["test"]["episodes"]
    models = ["persistence", "hist_gradient_boosting", "cnn_1d"]
    coverage = {
        model: {
            item["episode_id"]: item
            for item in metrics["models"][model]["event_coverage"]["test"]["episodes"]
        }
        for model in models
    }
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    y_positions = np.arange(len(episodes))[::-1]
    offsets = {"persistence": 0.24, "hist_gradient_boosting": 0.0, "cnn_1d": -0.24}
    for y, episode in zip(y_positions, episodes, strict=True):
        row = coverage["cnn_1d"][episode["episode_id"]]
        start = pd.Timestamp(row["start_utc"])
        label = f"{row['episode_id']}  ·  {start:%d %b}  ·  {row['peak_class']}"
        if row["peak_class"].startswith("X"):
            label += "  ★"
        for model in models:
            item = coverage[model][episode["episode_id"]]
            ypos = y + offsets[model]
            if item["covered"]:
                ax.scatter(
                    item["lead_hours"],
                    ypos,
                    s=19,
                    color=MPL_COLORS[model],
                    edgecolor="white",
                    linewidth=0.5,
                    zorder=3,
                )
            else:
                ax.scatter(
                    0.55,
                    ypos,
                    s=22,
                    marker="x",
                    color="#94a3b8",
                    linewidth=0.9,
                    zorder=3,
                )
        ax.text(
            -0.4,
            y,
            label,
            ha="right",
            va="center",
            fontsize=6.9,
            color="#334155",
            family="DejaVu Sans Mono",
        )
    ax.set_yticks([])
    ax.set_xlim(0, 25.4)
    ax.set_ylim(-0.75, len(episodes) - 0.25)
    ax.set_xticks([0, 4, 8, 12, 16, 20, 24])
    ax.set_xlabel("lead time from first hourly alert to episode start (hours)")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color="#e2e8f0", linewidth=0.6)
    handles = [Patch(facecolor=MPL_COLORS[m], label=MODEL_SHORT[m]) for m in models]
    handles.append(
        plt.Line2D(
            [0],
            [0],
            marker="x",
            color="none",
            markeredgecolor="#94a3b8",
            markersize=6,
            linestyle="none",
            label="missed episode",
        )
    )
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.085),
        ncol=4,
        fontsize=7.0,
        handletextpad=0.4,
        columnspacing=1.2,
    )
    ax.spines["left"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    out = REPORTS / "event_leads.png"
    fig.savefig(out, dpi=190, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_signal_overfit(metrics: dict, importance: pd.DataFrame, history: pd.DataFrame) -> Path:
    fig, (ax_imp, ax_hist) = plt.subplots(
        1, 2, figsize=(7.2, 1.95), gridspec_kw={"width_ratios": [1.12, 1.0]}
    )
    top = importance.sort_values("rank").head(8).iloc[::-1]
    y = np.arange(len(top))
    ax_imp.barh(
        y,
        top["importance_mean"],
        xerr=top["importance_std"],
        height=0.62,
        color="#d97706",
        ecolor="#94a3b8",
        error_kw={"elinewidth": 0.7, "capsize": 1.6},
    )
    for yi, (_, row) in zip(y, top.iterrows(), strict=True):
        ax_imp.text(
            row["importance_mean"] + row["importance_std"] + 0.0008,
            yi,
            f"{row['importance_mean']:.3f}",
            va="center",
            fontsize=6.3,
            color="#334155",
        )
    ax_imp.set_yticks(y, top["feature"], fontsize=6.9, family="DejaVu Sans Mono")
    ax_imp.set_xlim(0, 0.036)
    ax_imp.set_xlabel("validation ROC-AUC drop (mean ± SD, 5 repeats)")
    ax_imp.set_title("HGB permutation importance · top 8", loc="left", fontsize=8.7)
    ax_imp.grid(axis="y", visible=False)
    _clean_axes(ax_imp)

    epochs = history["epoch"].to_numpy(dtype=int)
    best = int(metrics["cnn_training"]["best_epoch"])
    ax_hist.plot(
        epochs,
        history["train_loss"],
        color="#d97706",
        linewidth=1.4,
        marker="o",
        markersize=2.6,
        label="train BCE loss",
    )
    ax_hist.plot(
        epochs,
        history["val_loss"],
        color="#7c3aed",
        linewidth=1.4,
        marker="o",
        markersize=2.6,
        label="validation BCE loss",
    )
    ax_hist.axvline(best, color="#0e7490", linewidth=0.8, linestyle=":", alpha=0.8)
    ax_hist.set_xlabel("training epoch (early stop on validation ROC-AUC)")
    ax_hist.set_ylabel("BCE loss")
    ax_hist.set_xticks(epochs)
    ax_hist.set_ylim(0, 0.72)
    ax_auc = ax_hist.twinx()
    ax_auc.plot(
        epochs,
        history["val_roc_auc"],
        color="#0e7490",
        linewidth=1.4,
        marker="D",
        markersize=2.6,
        label="validation ROC-AUC (right)",
    )
    best_auc = float(history.loc[history["epoch"] == best, "val_roc_auc"].iloc[0])
    ax_auc.scatter(
        [best], [best_auc], s=48, facecolor="white", edgecolor="#0e7490", linewidth=1.2, zorder=4
    )
    ax_auc.annotate(
        f"best epoch {best} · {best_auc:.3f}",
        (best, best_auc),
        xytext=(8, 6),
        textcoords="offset points",
        fontsize=6.6,
        color="#0e7490",
        fontweight="bold",
    )
    ax_auc.set_ylim(0.58, 0.88)
    ax_auc.set_ylabel("validation ROC-AUC", color="#0e7490")
    ax_auc.tick_params(axis="y", colors="#0e7490")
    ax_auc.grid(False)
    ax_auc.spines["top"].set_visible(False)
    ax_hist.set_title("1D CNN learning curves · 10 epochs", loc="left", fontsize=8.7)
    lines = ax_hist.get_lines()[:2] + ax_auc.get_lines()[:1]
    ax_hist.legend(
        lines,
        [ln.get_label() for ln in lines],
        loc="lower left",
        bbox_to_anchor=(0.01, 0.01),
        fontsize=5.9,
        ncol=1,
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.82,
        handlelength=1.4,
        labelspacing=0.25,
    )
    fig.tight_layout(w_pad=2.0)
    out = REPORTS / "signal_overfit.png"
    fig.savefig(out, dpi=190, bbox_inches="tight")
    plt.close(fig)
    return out


# --------------------------------------------------------------------------- reportlab helpers
def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    styles: dict[str, ParagraphStyle] = {}
    styles["kicker"] = ParagraphStyle(
        "kicker",
        parent=base["Normal"],
        fontName="DejaVu-Bold",
        fontSize=7.2,
        leading=9,
        textColor=GOLD,
        spaceAfter=2.5,
    )
    styles["title"] = ParagraphStyle(
        "title",
        parent=base["Normal"],
        fontName="DejaVu-Bold",
        fontSize=15.2,
        leading=17.8,
        textColor=INK,
        spaceAfter=2.5,
    )
    styles["dek"] = ParagraphStyle(
        "dek",
        parent=base["Normal"],
        fontName="DejaVu",
        fontSize=8.5,
        leading=11.3,
        textColor=MUTED,
        spaceAfter=6.0,
    )
    styles["h2"] = ParagraphStyle(
        "h2",
        parent=base["Normal"],
        fontName="DejaVu-Bold",
        fontSize=10.6,
        leading=13,
        textColor=INK,
        spaceBefore=6.5,
        spaceAfter=3,
    )
    styles["body"] = ParagraphStyle(
        "body",
        parent=base["Normal"],
        fontName="DejaVu",
        fontSize=9.7,
        leading=14.0,
        textColor=INK_SOFT,
        spaceAfter=3.8,
    )
    styles["body_tight"] = ParagraphStyle(
        "body_tight",
        parent=styles["body"],
        spaceAfter=2.4,
    )
    styles["small"] = ParagraphStyle(
        "small",
        parent=base["Normal"],
        fontName="DejaVu",
        fontSize=7.5,
        leading=10.4,
        textColor=MUTED,
        spaceAfter=2.5,
    )
    styles["caption"] = ParagraphStyle(
        "caption",
        parent=base["Normal"],
        fontName="DejaVu",
        fontSize=7.8,
        leading=10.6,
        textColor=MUTED,
        spaceBefore=1.6,
        spaceAfter=5.0,
    )
    styles["bullet"] = ParagraphStyle(
        "bullet",
        parent=styles["body"],
        leftIndent=10,
        bulletIndent=0,
        spaceAfter=2.2,
    )
    styles["note_title"] = ParagraphStyle(
        "note_title",
        parent=base["Normal"],
        fontName="DejaVu-Bold",
        fontSize=8.1,
        leading=10.5,
        textColor=INK,
        spaceAfter=2,
    )
    styles["note_body"] = ParagraphStyle(
        "note_body",
        parent=base["Normal"],
        fontName="DejaVu",
        fontSize=9,
        leading=12.5,
        textColor=INK_SOFT,
    )
    styles["table_head"] = ParagraphStyle(
        "table_head",
        parent=base["Normal"],
        fontName="DejaVu-Bold",
        fontSize=7.0,
        leading=8.8,
        textColor=WHITE,
        alignment=TA_LEFT,
    )
    styles["table_head_r"] = ParagraphStyle(
        "table_head_r",
        parent=styles["table_head"],
        alignment=TA_RIGHT,
    )
    styles["table_cell"] = ParagraphStyle(
        "table_cell",
        parent=base["Normal"],
        fontName="DejaVu",
        fontSize=8.3,
        leading=11.4,
        textColor=INK_SOFT,
    )
    styles["table_cell_r"] = ParagraphStyle(
        "table_cell_r",
        parent=styles["table_cell"],
        alignment=TA_RIGHT,
    )
    styles["table_cell_b"] = ParagraphStyle(
        "table_cell_b",
        parent=styles["table_cell"],
        fontName="DejaVu-Bold",
    )
    styles["table_cell_br"] = ParagraphStyle(
        "table_cell_br",
        parent=styles["table_cell_b"],
        alignment=TA_RIGHT,
    )
    styles["kpi_label"] = ParagraphStyle(
        "kpi_label",
        parent=base["Normal"],
        fontName="DejaVu-Bold",
        fontSize=6.2,
        leading=8.0,
        textColor=MUTED,
    )
    styles["kpi_value"] = ParagraphStyle(
        "kpi_value",
        parent=base["Normal"],
        fontName="DejaVu-Bold",
        fontSize=17.5,
        leading=20.5,
        textColor=INK,
        spaceBefore=1.5,
        spaceAfter=1.0,
    )
    styles["kpi_sub"] = ParagraphStyle(
        "kpi_sub",
        parent=base["Normal"],
        fontName="DejaVu",
        fontSize=6.6,
        leading=8.7,
        textColor=MUTED,
    )
    styles["cmd"] = ParagraphStyle(
        "cmd",
        parent=base["Normal"],
        fontName="DejaVuMono",
        fontSize=6.7,
        leading=9.4,
        textColor=INK_SOFT,
    )
    return styles


def _section(styles: dict[str, ParagraphStyle], kicker: str, title: str, dek: str) -> list:
    return [
        Paragraph(kicker, styles["kicker"]),
        Paragraph(title, styles["title"]),
        Paragraph(dek, styles["dek"]),
    ]


def _table(
    rows: list[list[str]],
    widths: list[float],
    styles: dict[str, ParagraphStyle],
    *,
    numeric_from: int | None = 1,
    emphasize_first_col: bool = False,
    highlight_rows: tuple[int, ...] = (),
    header: bool = True,
    zebra: bool = True,
) -> Table:
    cells = []
    for r, row in enumerate(rows):
        rendered = []
        for c, value in enumerate(row):
            if r == 0 and header:
                style = (
                    styles["table_head_r"]
                    if numeric_from is not None and c >= numeric_from
                    else styles["table_head"]
                )
            elif c == 0 and emphasize_first_col:
                style = styles["table_cell_b"]
            elif numeric_from is not None and c >= numeric_from:
                style = styles["table_cell_r"]
            else:
                style = styles["table_cell"]
            rendered.append(Paragraph(value, style))
        cells.append(rendered)
    table = Table(cells, colWidths=widths, repeatRows=1 if header else 0)
    commands = [
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5.2),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5.2),
        ("TOPPADDING", (0, 0), (-1, -1), 3.0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.2),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, RULE),
    ]
    if header:
        commands += [
            ("BACKGROUND", (0, 0), (-1, 0), INK),
            ("TOPPADDING", (0, 0), (-1, 0), 4.6),
            ("BOTTOMPADDING", (0, 0), (-1, 0), 5.0),
        ]
    if zebra:
        start = 1 if header else 0
        for r in range(start, len(rows)):
            if (r - start) % 2 == 1:
                commands.append(("BACKGROUND", (0, r), (-1, r), PALE))
    for r in highlight_rows:
        commands.append(("BACKGROUND", (0, r), (-1, r), PALE_WARM))
    table.setStyle(TableStyle(commands))
    return table


def _note_box(
    title: str, body: str, styles: dict[str, ParagraphStyle], *, tone: str = "warm"
) -> Table:
    background = PALE_WARM if tone == "warm" else PALE_TEAL
    accent = GOLD if tone == "warm" else TEAL
    inner = [Paragraph(title, styles["note_title"]), Paragraph(body, styles["note_body"])]
    table = Table([[inner]], colWidths=[CONTENT_W])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), background),
                ("LINEBEFORE", (0, 0), (0, -1), 2.6, accent),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    return table


def _kpi_strip(
    items: list[tuple[str, str, str, colors.Color]], styles: dict[str, ParagraphStyle]
) -> Table:
    cells = []
    for label, value, sub, accent in items:
        value_style = ParagraphStyle(
            f"kpi_value_{label}", parent=styles["kpi_value"], textColor=accent
        )
        cells.append(
            [
                Paragraph(label.upper(), styles["kpi_label"]),
                Paragraph(value, value_style),
                Paragraph(sub, styles["kpi_sub"]),
            ]
        )
    table = Table([cells], colWidths=[CONTENT_W / 4] * 4)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), PALE),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LINEABOVE", (0, 0), (-1, 0), 0.6, RULE),
                ("LINEBELOW", (0, 0), (-1, -1), 0.6, RULE),
                ("LINEBEFORE", (1, 0), (-1, -1), 0.5, RULE),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    return table


def _cover_band(styles: dict[str, ParagraphStyle], hero_path: Path) -> Table:
    styles = dict(styles)
    styles["cover_kicker"] = ParagraphStyle(
        "cover_kicker",
        parent=styles["kicker"],
        textColor=colors.HexColor("#ffb454"),
        fontSize=7.4,
        leading=9.6,
        spaceAfter=8,
    )
    styles["cover_title"] = ParagraphStyle(
        "cover_title",
        parent=styles["title"],
        textColor=WHITE,
        fontSize=22,
        leading=26,
        spaceAfter=7,
    )
    styles["cover_sub"] = ParagraphStyle(
        "cover_sub",
        parent=styles["body"],
        textColor=colors.HexColor("#cbd5e1"),
        fontSize=9.4,
        leading=13.2,
        spaceAfter=7,
    )
    styles["cover_meta"] = ParagraphStyle(
        "cover_meta",
        parent=styles["small"],
        textColor=colors.HexColor("#94a3b8"),
        fontSize=7.0,
        leading=9.6,
        spaceAfter=0,
    )
    left = [
        Paragraph("HELIOSCOPE · EXECUTIVE BRIEF · V0.2.0", styles["cover_kicker"]),
        Paragraph("M-class solar flares<br/>A 24-hour forecast", styles["cover_title"]),
        Paragraph(
            "We tested four methods on five years of X-ray observations. "
            "A simple rule based on yesterday’s peak caught the most positive hours "
            "among the three methods that can distinguish one day from another.",
            styles["cover_sub"],
        ),
        Paragraph(
            "Data: NOAA NCEI GOES-15 XRS 1-minute averages, 2012&ndash;2016 · "
            "SDO/AIA imagery via Helioviewer.org (illustrative only) · generated 26 Dec 2026",
            styles["cover_meta"],
        ),
    ]
    if hero_path.exists():
        hero = Image(str(hero_path), width=2.0 * inch, height=2.0 * inch)
        hero.hAlign = "RIGHT"
        right = [hero]
    else:
        right = [Paragraph("", styles["cover_meta"])]
    table = Table([[left, right]], colWidths=[4.55 * inch, 2.65 * inch])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), INK),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (0, 0), 20),
                ("RIGHTPADDING", (0, 0), (0, 0), 10),
                ("LEFTPADDING", (1, 0), (1, 0), 2),
                ("RIGHTPADDING", (1, 0), (1, 0), 18),
                ("TOPPADDING", (0, 0), (-1, -1), 18),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 18),
            ]
        )
    )
    return table


def _footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setStrokeColor(RULE)
    canvas.setLineWidth(0.5)
    canvas.line(MARGIN_X, 0.58 * inch, PAGE_W - MARGIN_X, 0.58 * inch)
    canvas.setFont("DejaVu", 6.8)
    canvas.setFillColor(MUTED)
    canvas.drawString(
        MARGIN_X,
        0.42 * inch,
        "HELIOSCOPE · GOES-15 XRS 2012–2016 · 24 h M1.0+ flare forecast benchmark",
    )
    canvas.drawRightString(PAGE_W - MARGIN_X, 0.42 * inch, f"Page {doc.page} of {TOTAL_PAGES}")
    canvas.restoreState()


def _figure(
    path: Path, caption: str, styles: dict[str, ParagraphStyle], *, width: float = CONTENT_W
) -> list:
    return [
        Image(str(path), width=width, height=width * _image_aspect(path)),
        Paragraph(caption, styles["caption"]),
    ]


def _image_aspect(path: Path) -> float:
    from reportlab.lib.utils import ImageReader

    width, height = ImageReader(str(path)).getSize()
    return height / width


def _pct(value: float, digits: int = 1) -> str:
    return f"{100 * value:.{digits}f}%"


def _metric(metrics: dict, model: str, split: str, key: str, digits: int = 3) -> str:
    value = metrics["models"][model][split][key]
    return f"{value:.{digits}f}"


# --------------------------------------------------------------------------- main
def main() -> None:
    metrics = json.loads((REPORTS / "metrics.json").read_text(encoding="utf-8"))
    metadata = json.loads((PROCESSED / "metadata.json").read_text(encoding="utf-8"))
    daily = pd.read_csv(PROCESSED / "daily_summary.csv", parse_dates=["date"])
    importance = pd.read_csv(REPORTS / "feature_importance.csv")
    history = pd.read_csv(REPORTS / "cnn_training_history.csv")
    with np.load(REPORTS / "predictions.npz", allow_pickle=False) as payload:
        predictions = pd.DataFrame({key: payload[key] for key in payload.files})

    _setup_matplotlib()
    _register_reportlab_fonts()
    styles = _styles()

    lightcurve_png = plot_daily_lightcurve(daily)
    comparison_png = plot_model_comparison(metrics)
    roc_pr_png = plot_roc_pr(predictions, metrics)
    leads_png = plot_event_leads(metrics)
    signal_png = plot_signal_overfit(metrics, importance, history)

    models = metrics["models"]
    splits = metadata["summary"]["splits"]
    story = []

    def paragraph(body):
        story.append(Paragraph(body, styles["body"]))
        story.append(Spacer(1, 6))

    def title(kicker, heading, summary):
        story.extend(_section(styles, kicker, heading, summary))

    def table(headers, rows, first=0.25):
        widths = [CONTENT_W * first] + [CONTENT_W * (1 - first) / (len(headers) - 1)] * (
            len(headers) - 1
        )
        story.append(_table([headers, *rows], widths, styles, emphasize_first_col=True))
        story.append(Spacer(1, 10))

    def note(heading, body):
        story.extend([Spacer(1, 6), _note_box(heading, body, styles, tone="teal"), Spacer(1, 10)])

    cnn = models["cnn_1d"]
    p = models["persistence"]
    pcov = p["event_coverage"]["test"]
    ccov = cnn["event_coverage"]["test"]
    test = splits["test"]
    total = metadata["summary"]
    story.extend([_cover_band(styles, IMAGES / "hero_composite.jpg"), Spacer(1, 12)])
    story.append(
        _kpi_strip(
            [
                (
                    "Hourly forecasts",
                    f"{total['total_rows']:,}",
                    f"{total['total_positives']:,} positive across five years",
                    INK,
                ),
                (
                    "CNN ROC-AUC",
                    f"{cnn['test']['roc_auc']:.3f}",
                    "2016 · all score thresholds",
                    TEAL,
                ),
                ("Persistence F1", f"{p['test']['f1']:.3f}", "Threshold set in 2015", GOLD),
                (
                    "Episodes warned",
                    f"{pcov['episodes_covered']}/{pcov['episodes_total']}",
                    "Persistence · 2016",
                    INK,
                ),
            ],
            styles,
        )
    )
    story.append(Spacer(1, 18))
    title(
        "FINDINGS    /    2016 TEST YEAR",
        "Keep the recent peak as a reference",
        "At every full hour, estimate whether the next 24 hours will contain at least one M1.0 or stronger X-ray measurement.",
    )
    paragraph(
        f"Only {test['positives']} of {test['rows']:,} forecasts preceded a qualifying reading. "
        "Many of those windows captured the same event. An alert can be useful at the event level even if it fails to cover every positive hour."
    )
    table(
        ["Model", "ROC-AUC", "Avg. precision", "Recall", "F1", "Alerts"],
        [
            [
                MODEL_SHORT[k],
                *[f"{v['test'][col]:.3f}" for col in ("roc_auc", "pr_auc", "recall", "f1")],
                f"{v['event_coverage']['test']['alert_hours']:,}",
            ]
            for k, v in models.items()
        ],
    )
    paragraph(
        f"The CNN gave the highest ROC-AUC. Persistence achieved higher average precision and flagged {p['test']['confusion_matrix'][1][1]} positive hours, compared with {cnn['test']['confusion_matrix'][1][1]} for the CNN. "
        f"That sensitivity came with {p['test']['confusion_matrix'][0][1]} false positive hours."
    )
    note(
        "Decision for the next trial",
        "Keep persistence in every comparison. Set a maximum acceptable false alarm burden with reviewers and freeze it before testing another time period. This retrospective study cannot establish operational readiness.",
    )
    paragraph(
        "Pages 2–5 cover the observation record, ranking, advance warnings and limitations. Source records, split counts and predictions accompany this report in the repository."
    )
    story.append(PageBreak())

    title(
        "01    /    DATA",
        "What the model could see at the time",
        "NOAA GOES-15, one-minute averages from January 2012 through December 2016. All times are UTC.",
    )
    story.extend(
        _figure(
            lightcurve_png,
            "Figure 1. Peak daily flux in the long X-ray channel. Shading marks time splits. The dashed lines mark M1.0 and X1.0.",
            styles,
        )
    )
    paragraph(
        f"Across {metadata['source_files']['count']} monthly files, {metadata['cleaning']['raw_missing_xrsb']:,} long-channel minutes were missing, flagged or nonpositive. We leave those minutes missing. Filling from both sides of a gap could give a forecast knowledge of the future."
    )
    table(
        ["Period", "Decisions", "Positive", "Negative", "Positive share"],
        [
            [
                label,
                f"{d['rows']:,}",
                f"{d['positives']:,}",
                f"{d['negatives']:,}",
                f"{d['positive_rate']:.2%}",
            ]
            for label, d in zip(
                ["Training · 2012–14", "Validation · 2015", "Test · 2016"],
                [splits[k] for k in ("train", "validation", "test")],
                strict=True,
            )
        ],
        0.32,
    )
    paragraph(
        "<b>Past 24 hours.</b> The convolutional network reads means and maxima of log flux in two bands across 48 half-hour bins. Empty bins can inherit an earlier reading for up to six bins. The boosted trees use 39 measurements of intensity, trend, variability and hardness."
    )
    paragraph(
        "<b>Next 24 hours.</b> The first minute at the decision time belongs to the target. A positive label requires measured long-channel flux of at least 0.00001 W/m². At least 1,296 of 1,440 minutes must be observed. We exclude incomplete inputs and remove the last 24 decision hours before each year boundary between splits."
    )
    note(
        "A quieter test year",
        f"The record contains {metadata['events']['total']} M1.0+ episodes. In 2016 the positive share fell from {splits['validation']['positive_rate']:.1%} to {test['positive_rate']:.1%}. Precision depends on that change. The test year contains no X-class episode.",
    )
    story.append(PageBreak())

    title(
        "02    /    MODEL COMPARISON",
        "What changes when flares become rare?",
        "The two learned models use only training observations to fit their parameters. Validation determines the CNN checkpoint and each model’s alert threshold.",
    )
    story.extend(
        _figure(
            comparison_png,
            "Figure 2. The horizontal reference is 0.5 for ROC-AUC and the test positive share for average precision (AP).",
            styles,
        )
    )
    story.extend(
        _figure(
            roc_pr_png,
            "Figure 3. Precision and recall separate the methods more clearly than ROC-AUC. AP summarizes the precision-recall curve.",
            styles,
        )
    )
    table(
        ["Model", "Cut", "Balanced acc.", "Specificity", "Brier", "ECE"],
        [
            [
                MODEL_SHORT[k],
                f"{v['threshold']:.4f}",
                *[
                    f"{v['test'][c]:.3f}" if v["test"][c] is not None else "—"
                    for c in ("balanced_accuracy", "specificity", "brier", "ece")
                ],
            ]
            for k, v in models.items()
        ],
    )
    paragraph(
        "Each decision rule maximizes validation balanced accuracy. Ties favor higher F1, followed by the middle winning cut. Climatology always alerts. Its cut below zero is a sentinel. Persistence uses log10 peak flux in W/m², so probability scores do not apply. Calibration error (ECE) uses ten equal-width bins."
    )
    story.append(PageBreak())

    title(
        "03    /    ADVANCE WARNING",
        "Count the episodes behind the hourly labels",
        "An episode joins threshold crossings less than six hours apart. To count as warned, an episode needs at least one alert in the 24 hours before its start.",
    )
    story.extend(
        _figure(
            leads_png,
            "Figure 4. Hours from the first qualifying alert to each episode. A cross marks a miss. The same warning can precede multiple nearby events.",
            styles,
        )
    )
    table(
        ["Model", "Warned", "Median lead", "Runs", "False runs", "Alert hours"],
        [
            [
                MODEL_SHORT[k],
                f"{c['episodes_covered']} / {c['episodes_total']}",
                f"{c['median_lead_hours']:.1f} h",
                str(c["alert_runs"]),
                str(c["false_alert_runs"]),
                f"{c['alert_hours']:,}",
            ]
            for k, v in models.items()
            for c in [v["event_coverage"]["test"]]
        ],
    )
    paragraph(
        "Consecutive hourly warnings form one run. A gap in available readings starts a new run. A run is false if it overlaps no eligible pre-event interval. Episodes need at least 12 available decision hours in that interval. Median lead includes only episodes with a warning."
    )
    paragraph(
        f"Persistence missed {pcov['episodes_total'] - pcov['episodes_covered']} events. The CNN missed {ccov['episodes_total'] - ccov['episodes_covered']}. A rule that always alerts can cover every event, but it gives a reviewer no way to prioritize an hour."
    )
    note(
        "Reproduce the misses",
        "In Forecast lab, select a model and the 2016 test split. Export the warning log and open a missed date in Light-curve explorer. Check which measurements were actually available before the event.",
    )
    story.append(PageBreak())

    title(
        "04    /    VALIDATION",
        "How much of the pattern will transfer?",
        "Changes in activity affect both the apparent strength of each predictor and the trade-off between missed flares and false alerts.",
    )
    story.extend(
        _figure(
            signal_png,
            "Figure 5. Feature shuffling on validation (five repeats) and CNN training history. The saved epoch maximizes validation ROC-AUC.",
            styles,
        )
    )
    top = importance.iloc[0]
    paragraph(
        f"Shuffling <b>{top.feature}</b> changed validation ROC-AUC by {top.importance_mean:.3f}. Correlated inputs can substitute for one another, so this measure describes the fitted model rather than the physical cause of a flare."
    )
    epoch = metrics["cnn_training"]["best_epoch"]
    paragraph(
        f"Training ran for {len(history)} epochs. The saved network comes from epoch {epoch}, with validation ROC-AUC {cnn['validation']['roc_auc']:.3f}. Continuing to reduce training loss did not improve the best validation ranking."
    )
    paragraph(
        "<b>Limits.</b> Adjacent examples share observations and outcomes. Treating them as independent would overstate the amount of evidence. A single satellite and a short test period cannot establish performance in a different solar cycle. Data outages can hide peaks. The retrospective coverage filter also uses availability known only after the forecast."
    )
    note(
        "Next experiment",
        "Repeat across additional years with a predeclared alert budget. Compare warning runs per month, coverage and lead, reporting uncertainty by time block. Include a separate test for periods with incomplete data.",
    )
    paragraph(
        "<b>Sources and reproducibility.</b> NOAA NCEI GOES-15 XRS monthly archive, listed in data/processed/source_manifest.json. The cover uses NASA SDO/AIA imagery via Helioviewer.org for context only. See reports/metrics.json and reports/predictions.npz. Run scripts/make_report.py in the locked environment to regenerate this brief."
    )
    paragraph(
        "Independent educational research. Do not use these historical scores for operational space weather decisions."
    )

    # ------------------------------------------------------------------ build
    pdf_path = REPORTS / "solar_flare_forecasting_executive_brief.pdf"
    doc = BaseDocTemplate(
        str(pdf_path),
        pagesize=letter,
        leftMargin=MARGIN_X,
        rightMargin=MARGIN_X,
        topMargin=0.55 * inch,
        bottomMargin=0.74 * inch,
        title="HELIOSCOPE — 24-hour M-class solar flare forecasting (GOES-15 XRS, 2012–2016)",
        author="Solar Flare Forecasting Project",
        subject="Time-ordered benchmark of climatology, persistence, gradient boosting and a 1D CNN",
    )
    frame = Frame(
        doc.leftMargin,
        doc.bottomMargin,
        doc.width,
        doc.height,
        id="main",
        leftPadding=0,
        rightPadding=0,
        topPadding=0,
        bottomPadding=0,
    )
    doc.addPageTemplates([PageTemplate(id="brief", frames=[frame], onPage=_footer)])
    doc.build(story)
    print(f"Wrote {pdf_path} ({pdf_path.stat().st_size:,} bytes)")
    print(
        f"Wrote {lightcurve_png.name}, {comparison_png.name}, {roc_pr_png.name}, {leads_png.name}, {signal_png.name}"
    )


if __name__ == "__main__":
    main()
