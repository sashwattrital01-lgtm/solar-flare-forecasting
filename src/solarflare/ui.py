"""Design system and shared rendering helpers for the Helioscope forecast desk."""

from __future__ import annotations

import base64
import html
from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go
import streamlit as st

INK = "#05080f"
TEXT = "#eef3fb"
MUTED = "#94a4bd"
FAINT = "#65748f"
GOLD = "#ffb454"
FLARE = "#ff7a45"
TEAL = "#5fd4ff"
VIOLET = "#a78bfa"
BLUE = "#6aa9ff"
GREEN = "#7ee2a8"
RED = "#ff6b7a"
SLATE = "#7f8ba3"

FONT_SANS = "Inter, 'Segoe UI', sans-serif"
FONT_DISPLAY = "'Space Grotesk', 'Sora', 'Segoe UI', sans-serif"
FONT_MONO = "'JetBrains Mono', 'Cascadia Code', Consolas, monospace"

MODEL_ORDER = ("climatology", "persistence", "hist_gradient_boosting", "cnn_1d")
LAB_MODELS = ("persistence", "hist_gradient_boosting", "cnn_1d")
PROB_MODELS = ("hist_gradient_boosting", "cnn_1d")
SCORE_AXIS = {
    "climatology": (0.0, 1.0),
    "persistence": (-7.5, -4.0),
    "hist_gradient_boosting": (0.0, 1.0),
    "cnn_1d": (0.0, 1.0),
}

MODELS: dict[str, dict[str, Any]] = {
    "climatology": {
        "label": "Climatology base rate",
        "short": "Climatology",
        "desc": "Constant training-year M1.0+ rate (24.3%); no information.",
        "color": SLATE,
        "score_col": "climatology",
        "probabilities": True,
    },
    "persistence": {
        "label": "Persistence \u00b7 24 h max flux",
        "short": "Persistence",
        "desc": "Recent 24 h maximum log10 XRSB flux; no fitted parameters.",
        "color": BLUE,
        "score_col": "persistence",
        "probabilities": False,
    },
    "hist_gradient_boosting": {
        "label": "39 features + gradient boosting",
        "short": "HGB",
        "desc": "Histogram gradient boosting over 39 causal window summary features.",
        "color": GOLD,
        "score_col": "hist_gradient_boosting",
        "probabilities": True,
    },
    "cnn_1d": {
        "label": "24 h window 1D CNN",
        "short": "1D CNN",
        "desc": "Three-block 1D CNN on the raw 4-channel, 48-bin input window.",
        "color": TEAL,
        "score_col": "cnn_1d",
        "probabilities": True,
    },
}

# name: (short label for audit bars, one-line dictionary entry for the method tab)
FEATURE_INFO: dict[str, tuple[str, str]] = {
    "cur_log_flux_5m": ("recent flux (5m)", "Rolling 5-min mean of log10 XRSB at t \u2212 1 min."),
    "log_flux_30m_ago": ("flux 30m ago", "5-min mean log10 XRSB at t \u2212 30 min."),
    "log_flux_1h_ago": ("flux 1h ago", "5-min mean log10 XRSB at t \u2212 1 h."),
    "log_flux_3h_ago": ("flux 3h ago", "5-min mean log10 XRSB at t \u2212 3 h."),
    "log_flux_6h_ago": ("flux 6h ago", "5-min mean log10 XRSB at t \u2212 6 h."),
    "log_flux_12h_ago": ("flux 12h ago", "5-min mean log10 XRSB at t \u2212 12 h."),
    "mean_1h": ("mean flux 1h", "Mean log10 XRSB over [t \u2212 1 h, t)."),
    "mean_3h": ("mean flux 3h", "Mean log10 XRSB over [t \u2212 3 h, t)."),
    "mean_6h": ("mean flux 6h", "Mean log10 XRSB over [t \u2212 6 h, t)."),
    "mean_12h": ("mean flux 12h", "Mean log10 XRSB over [t \u2212 12 h, t)."),
    "mean_24h": ("mean flux 24h", "Mean log10 XRSB over the 24 h input window."),
    "max_1h": ("max flux 1h", "Maximum log10 XRSB over [t \u2212 1 h, t)."),
    "max_3h": ("max flux 3h", "Maximum log10 XRSB over [t \u2212 3 h, t)."),
    "max_6h": ("max flux 6h", "Maximum log10 XRSB over [t \u2212 6 h, t)."),
    "max_24h": ("max flux 24h", "Maximum log10 XRSB over the 24 h window; persistence score."),
    "min_24h": ("min flux 24h", "Minimum log10 XRSB over the 24 h window (background floor)."),
    "std_24h": ("flux std 24h", "Standard deviation of log10 XRSB over 24 h."),
    "slope_30m_per_h": ("slope 30m", "(cur \u2212 flux 30 min ago) / 0.5 h, in log10 per hour."),
    "slope_1h_per_h": ("slope 1h", "(cur \u2212 flux 1 h ago) / 1 h."),
    "slope_3h_per_h": ("slope 3h", "(cur \u2212 flux 3 h ago) / 3 h."),
    "slope_6h_per_h": ("slope 6h", "(cur \u2212 flux 6 h ago) / 6 h."),
    "slope_12h_per_h": ("slope 12h", "(cur \u2212 flux 12 h ago) / 12 h."),
    "decay_from_peak": (
        "decay from peak",
        "max_24h \u2212 cur: how far the flux sits below its recent peak.",
    ),
    "minutes_ge_C_1h": (
        "min \u2265 C1.0 \u00b7 1h",
        "Minutes with XRSB \u2265 1e-6 W/m\u00b2 (C1.0) in the last 1 h.",
    ),
    "minutes_ge_C_3h": (
        "min \u2265 C1.0 \u00b7 3h",
        "Minutes with XRSB \u2265 C1.0 in the last 3 h.",
    ),
    "minutes_ge_C_24h": (
        "min \u2265 C1.0 \u00b7 24h",
        "Minutes with XRSB \u2265 C1.0 in the last 24 h.",
    ),
    "minutes_ge_M_1h": (
        "min \u2265 M1.0 \u00b7 1h",
        "Minutes with XRSB \u2265 1e-5 W/m\u00b2 (M1.0) in the last 1 h.",
    ),
    "minutes_ge_M_24h": (
        "min \u2265 M1.0 \u00b7 24h",
        "Minutes with XRSB \u2265 M1.0 in the last 24 h.",
    ),
    "minutes_ge_X_24h": (
        "min \u2265 X1.0 \u00b7 24h",
        "Minutes with XRSB \u2265 1e-4 W/m\u00b2 (X1.0) in the last 24 h.",
    ),
    "minutes_since_C": (
        "min since C1.0",
        "Minutes since the last minute \u2265 C1.0, capped at 1,440.",
    ),
    "minutes_since_M": (
        "min since M1.0",
        "Minutes since the last minute \u2265 M1.0, capped at 1,440.",
    ),
    "hard_current": ("hardness now", "5-min mean hardness ratio log10(XRSA) \u2212 log10(XRSB)."),
    "hard_1h": ("hardness 1h", "Mean hardness ratio over [t \u2212 1 h, t)."),
    "hard_6h": ("hardness 6h", "Mean hardness ratio over [t \u2212 6 h, t)."),
    "hard_24h": ("hardness 24h", "Mean hardness ratio over the 24 h window."),
    "hard_change_1h_vs_6h": (
        "hardness \u0394 1h\u20136h",
        "hard_1h \u2212 hard_6h: recent spectral hardening or softening.",
    ),
    "abs_diff_1h": (
        "|flux step| 1h",
        "Mean absolute 1-minute change in log10 XRSB over [t \u2212 1 h, t).",
    ),
    "abs_diff_6h": (
        "|flux step| 6h",
        "Mean absolute 1-minute change in log10 XRSB over [t \u2212 6 h, t).",
    ),
    "abs_diff_24h": ("|flux step| 24h", "Mean absolute 1-minute change in log10 XRSB over 24 h."),
}
FEATURE_LABELS = {name: short for name, (short, _) in FEATURE_INFO.items()}

BAND_LABELS = {"C": "C1.0", "M": "M1.0", "X": "X1.0"}

CSS = """

.stApp {
  --bg: #05080f; --panel: #0b1220; --panel2: #101a2e;
  --line: rgba(148,164,189,.16); --line-strong: rgba(148,164,189,.32);
  --text: #eef3fb; --muted: #94a4bd; --faint: #65748f;
  --gold: #ffb454; --flare: #ff7a45; --teal: #5fd4ff; --violet: #a78bfa; --blue: #6aa9ff;
  --green: #7ee2a8; --red: #ff6b7a;
  background:
    radial-gradient(1100px 560px at 88% -10%, rgba(255,122,69,.15), transparent 62%),
    radial-gradient(920px 560px at -8% 3%, rgba(95,212,255,.075), transparent 58%),
    radial-gradient(760px 500px at 52% 112%, rgba(167,139,250,.065), transparent 60%),
    #05080f !important;
  color: var(--text);
}
[data-testid="stHeader"] { display: none; }
[data-testid="stToolbar"] { display: none; }
footer { display: none; }
.block-container { max-width: 1410px !important; padding-top: 1.0rem !important; padding-bottom: 2.2rem !important; }
.stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp button { font-family: 'Inter', 'Segoe UI', sans-serif; }
.stMarkdown { color: var(--text); }

/* ---------- brand bar ---------- */
.topbar { display: flex; align-items: center; justify-content: space-between; gap: 18px; padding: 4px 2px 14px; flex-wrap: wrap; }
.brand { display: flex; align-items: center; gap: 12px; }
.brand svg { width: 38px; height: 38px; flex: none; }
.brand-name { font: 700 15px/1 'Space Grotesk', sans-serif; letter-spacing: .2em; color: #f5f8fe; }
.brand-name span { color: var(--gold); }
.brand-sub { font: 500 9.5px/1.3 'JetBrains Mono', monospace; letter-spacing: .15em; text-transform: uppercase; color: var(--faint); margin-top: 5px; }
.topbar-meta { display: flex; align-items: center; gap: 10px; font: 500 10.5px 'JetBrains Mono', monospace; letter-spacing: .05em; color: var(--faint); }
.topbar-meta .dot { width: 6px; height: 6px; border-radius: 50%; background: var(--flare); box-shadow: 0 0 0 4px rgba(255,122,69,.14), 0 0 14px rgba(255,122,69,.65); }
.topbar-meta .sep { width: 1px; height: 12px; background: var(--line-strong); }

/* ---------- hero ---------- */
.hero { display: grid; grid-template-columns: minmax(0, 1.2fr) minmax(0, .8fr); gap: 26px; padding: 28px 30px 28px; margin: 10px 0 16px; border: 1px solid var(--line); border-radius: 26px; background: linear-gradient(150deg, rgba(17,27,47,.92), rgba(6,10,19,.95)); position: relative; overflow: hidden; box-shadow: 0 32px 90px rgba(0,0,0,.45); }
.hero:before { content: ""; position: absolute; right: -150px; top: -230px; width: 640px; height: 640px; background: radial-gradient(circle, rgba(255,122,69,.19), rgba(255,180,84,.05) 46%, transparent 68%); pointer-events: none; }
.hero:after { content: ""; position: absolute; left: 32%; bottom: -270px; width: 580px; height: 580px; background: radial-gradient(circle, rgba(95,212,255,.08), transparent 64%); pointer-events: none; }
.hero > * { position: relative; z-index: 1; }
.hero-copy { display: flex; flex-direction: column; justify-content: center; min-width: 0; }
.eyebrow { display: flex; align-items: center; gap: 10px; font: 600 10.5px 'JetBrains Mono', monospace; letter-spacing: .16em; text-transform: uppercase; color: var(--gold); }
.eyebrow .pulse { width: 7px; height: 7px; border-radius: 50%; background: var(--flare); box-shadow: 0 0 0 4px rgba(255,122,69,.16); }
h1.display { font-family: 'Space Grotesk', 'Inter', sans-serif; font-weight: 600; font-size: clamp(2.4rem, 3.9vw, 3.75rem); line-height: 1.0; letter-spacing: -.04em; margin: 16px 0 14px; color: #f6f9fe; }
h1.display span { background: linear-gradient(94deg, #ffe0ae, #ffb454 44%, #ff7a45); -webkit-background-clip: text; background-clip: text; color: transparent; }
.lede { font-size: 16px; line-height: 1.62; color: #a9b8d0; max-width: 57ch; margin: 0 0 18px; }
.chip-row { display: flex; flex-wrap: wrap; gap: 8px; }
.chip { font: 500 10.5px 'JetBrains Mono', monospace; letter-spacing: .02em; padding: 6px 10px; border-radius: 999px; border: 1px solid var(--line); background: rgba(11,18,32,.66); color: #b7c6dd; white-space: nowrap; }

/* ---------- hero solar disk ---------- */
.disk-card { width: 100%; max-width: 420px; justify-self: end; align-self: center; display: flex; flex-direction: column; gap: 9px; min-width: 0; }
.disk-frame { position: relative; border-radius: 22px; overflow: hidden; border: 1px solid rgba(255,180,84,.26); background: #03050a; box-shadow: 0 22px 60px rgba(0,0,0,.6), inset 0 0 0 1px rgba(255,255,255,.04); aspect-ratio: 1 / 1; }
.disk-frame img { width: 100%; height: 100%; object-fit: cover; display: block; }
.disk-frame .shade { position: absolute; inset: 0; background: linear-gradient(180deg, rgba(3,5,10,0) 48%, rgba(3,5,10,.82) 100%); pointer-events: none; }
.disk-tag { position: absolute; top: 11px; left: 11px; display: flex; gap: 6px; flex-wrap: wrap; }
.disk-chip { font: 600 9px 'JetBrains Mono', monospace; letter-spacing: .09em; text-transform: uppercase; color: #eaf1fb; background: rgba(4,8,16,.62); border: 1px solid rgba(255,255,255,.15); padding: 5px 8px; border-radius: 999px; }
.disk-cap { position: absolute; left: 14px; right: 14px; bottom: 12px; display: flex; justify-content: space-between; align-items: flex-end; gap: 10px; }
.disk-cap .dtitle { font: 600 14px/1.2 'Space Grotesk', sans-serif; color: #f7faff; }
.disk-cap .dsub { font: 400 9.5px/1.5 'JetBrains Mono', monospace; color: #b7c5da; margin-top: 3px; }
.disk-cap .dclass { font: 600 27px/1 'Space Grotesk', sans-serif; color: var(--gold); text-shadow: 0 2px 16px rgba(0,0,0,.65); white-space: nowrap; }
.disk-meta { display: flex; justify-content: space-between; gap: 10px; font: 400 9.5px/1.5 'JetBrains Mono', monospace; color: var(--faint); flex-wrap: wrap; }

/* ---------- stat strip ---------- */
.stats { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin: 0 0 8px; }
.stat { position: relative; overflow: hidden; border: 1px solid var(--line); border-radius: 17px; padding: 15px 16px 13px; background: linear-gradient(180deg, rgba(16,27,46,.82), rgba(9,15,28,.82)); min-width: 0; }
.stat:after { content: ""; position: absolute; right: -34px; top: -46px; width: 130px; height: 130px; background: radial-gradient(circle, rgba(255,180,84,.11), transparent 70%); pointer-events: none; }
.stat-value { font: 600 28px/1.05 'Space Grotesk', sans-serif; letter-spacing: -.025em; color: #f2f6fd; }
.stat-value.accent { color: var(--gold); }
.stat-value.teal { color: var(--teal); }
.stat-value small { font: 500 12px 'JetBrains Mono', monospace; color: var(--faint); margin-left: 4px; }
.stat-label { margin-top: 8px; font: 600 10px 'JetBrains Mono', monospace; letter-spacing: .12em; text-transform: uppercase; color: var(--faint); }
.stat-sub { margin-top: 4px; font: 400 11.5px/1.45 'Inter', sans-serif; color: var(--muted); }
.stat-sub b { color: #dbe6f5; font-weight: 600; }

/* ---------- section heads ---------- */
.section-head { display: flex; align-items: flex-end; justify-content: space-between; gap: 18px; margin: 28px 0 12px; flex-wrap: wrap; }
.section-head .kicker { font: 600 10px 'JetBrains Mono', monospace; letter-spacing: .16em; text-transform: uppercase; color: var(--gold); }
.section-head h2 { font: 600 23px/1.15 'Space Grotesk', sans-serif; letter-spacing: -.025em; color: #f1f5fc; margin: 5px 0 0; }
.section-head .aside { font: 400 11.5px/1.55 'JetBrains Mono', monospace; color: var(--faint); text-align: right; max-width: 58ch; }

/* ---------- panels & tables ---------- */
.panel { border: 1px solid var(--line); border-radius: 18px; background: rgba(11,18,32,.74); padding: 16px 18px 13px; min-width: 0; }
.panel-title { display: flex; justify-content: space-between; align-items: baseline; gap: 10px; margin: 0 0 4px; }
.panel-title h3 { font: 600 14px 'Inter', sans-serif; color: #eaf1fb; margin: 0; }
.panel-title span { font: 500 10px 'JetBrains Mono', monospace; letter-spacing: .08em; text-transform: uppercase; color: var(--faint); }
.panel p.body { font-size: 12.5px; line-height: 1.62; color: #9fb0c9; margin: 8px 0 6px; }
.panel p.body b { color: #e8effa; font-weight: 600; }
.table-wrap { border: 1px solid var(--line); border-radius: 18px; overflow-x: auto; background: rgba(11,18,32,.74); }
table.rank { width: 100%; border-collapse: collapse; font-size: 13px; }
table.rank th { text-align: right; padding: 11px 13px; font: 600 10px 'JetBrains Mono', monospace; letter-spacing: .09em; text-transform: uppercase; color: var(--faint); background: rgba(8,13,24,.7); border-bottom: 1px solid var(--line); white-space: nowrap; }
table.rank td { padding: 11px 13px; border-bottom: 1px solid rgba(148,164,189,.09); text-align: right; font-family: 'JetBrains Mono', monospace; font-size: 12.5px; color: #cfdbee; vertical-align: middle; white-space: nowrap; }
table.rank th:first-child, table.rank td:first-child, table.rank .l { text-align: left; }
table.rank tr:last-child td { border-bottom: none; }
table.rank tr.best td { background: rgba(255,180,84,.05); }
table.rank tr.dim td { color: #7c8ea8; }
table.rank.compact th { padding: 9px 9px; letter-spacing: .06em; }
table.rank.compact td { padding: 9px 9px; font-size: 12px; }
table.rank.compact .model-name { font-size: 12px; }
table.rank th.grp-start, table.rank td.grp-start { border-left: 1px solid var(--line); }
table.rank td.grp { text-align: left; font-family: 'Inter', sans-serif; color: #dfe8f6; font-weight: 500; font-size: 12.5px; }
table.rank td.sub { font-size: 11px; color: var(--faint); }
.model-name { font: 600 13px 'Inter', sans-serif; color: #f0f4fb; display: inline-flex; align-items: center; gap: 8px; white-space: nowrap; }
.swatch { width: 8px; height: 8px; border-radius: 50%; display: inline-block; flex: none; }
.model-desc { font: 400 11.5px/1.42 'Inter', sans-serif; color: var(--muted); margin-top: 3px; white-space: normal; min-width: 210px; max-width: 330px; }
.barcell { display: flex; align-items: center; justify-content: flex-end; gap: 8px; }
.bar { width: 46px; height: 5px; border-radius: 99px; background: rgba(148,164,189,.14); overflow: hidden; flex: none; }
.bar i { display: block; height: 100%; border-radius: 99px; }
.tag { display: inline-block; padding: 2px 7px; border-radius: 6px; font: 600 9px 'JetBrains Mono', monospace; letter-spacing: .08em; text-transform: uppercase; white-space: nowrap; }
.tag.best { color: #ffd9a6; background: rgba(255,180,84,.14); border: 1px solid rgba(255,180,84,.32); }
.tag.teal { color: #b6ecff; background: rgba(95,212,255,.10); border: 1px solid rgba(95,212,255,.28); }
.tag.good { color: #9fe8bf; background: rgba(126,226,168,.12); border: 1px solid rgba(126,226,168,.25); }
.tag.bad { color: #ffb0b8; background: rgba(255,107,122,.12); border: 1px solid rgba(255,107,122,.3); }
.tag.neutral { color: #a9b8d0; background: rgba(148,164,189,.10); border: 1px solid var(--line); }
.note { margin-top: 12px; padding: 13px 16px; border-radius: 14px; border: 1px solid rgba(95,212,255,.2); background: rgba(95,212,255,.05); font-size: 12.8px; line-height: 1.64; color: #b9c9df; }
.note b { color: #eaf2fc; }
.note.warm { border-color: rgba(255,180,84,.24); background: rgba(255,180,84,.055); }
.note code { font-family: 'JetBrains Mono', monospace; font-size: 11.5px; color: var(--gold); background: none; padding: 0; }

/* ---------- field notes & pipeline ---------- */
.field-notes { display: flex; flex-direction: column; gap: 10px; }
.field-note { border: 1px solid var(--line); border-radius: 16px; padding: 12px 15px; background: rgba(11,18,32,.7); }
.field-note .num { font: 600 9.5px 'JetBrains Mono', monospace; letter-spacing: .14em; color: var(--gold); }
.field-note h4 { font: 600 13.5px 'Inter', sans-serif; margin: 3px 0 4px; color: #eef3fb; }
.field-note p { font-size: 12.4px; line-height: 1.58; color: #9fb0c9; margin: 0; }
.field-note p b { color: #dfe8f6; font-weight: 600; }
.pipeline { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; }
.pipe-step { border: 1px solid var(--line); border-radius: 16px; padding: 13px 15px; background: rgba(11,18,32,.66); min-width: 0; }
.pipe-step .n { font: 600 10px 'JetBrains Mono', monospace; color: var(--teal); letter-spacing: .12em; }
.pipe-step h4 { font: 600 13.5px 'Inter', sans-serif; margin: 6px 0 4px; color: #edf3fb; }
.pipe-step p { font-size: 11.8px; line-height: 1.5; color: var(--muted); margin: 0; }

/* ---------- event gallery & verdicts ---------- */
.gallery-head { display: grid; grid-template-columns: minmax(0, 1.3fr) minmax(0, .7fr); gap: 16px; align-items: start; margin: 4px 0 10px; }
.event-title { font: 600 26px/1.1 'Space Grotesk', sans-serif; letter-spacing: -.025em; color: #f4f8fe; margin: 8px 0 6px; }
.event-desc { font-size: 13.5px; line-height: 1.62; color: #a9b8d0; margin: 0 0 10px; max-width: 72ch; }
.event-facts { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 8px; }
.event-fact { border: 1px solid var(--line); border-radius: 12px; padding: 8px 10px; background: rgba(6,10,19,.5); min-width: 0; }
.event-fact span { display: block; font: 600 8.5px 'JetBrains Mono', monospace; letter-spacing: .12em; text-transform: uppercase; color: var(--faint); }
.event-fact b { display: block; font: 600 12px 'Inter', sans-serif; color: #e7eef9; margin-top: 3px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.verdicts { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 8px; }
.verdict { border: 1px solid var(--line); border-radius: 14px; padding: 10px 11px 9px; background: rgba(5,9,17,.62); min-width: 0; }
.verdict .vname { font: 600 9px 'JetBrains Mono', monospace; letter-spacing: .11em; text-transform: uppercase; color: var(--faint); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.verdict .vscore { font: 600 19px/1.1 'Space Grotesk', sans-serif; margin-top: 5px; color: #f1f5fc; }
.verdict .vthr { font: 400 9.5px 'JetBrains Mono', monospace; color: var(--faint); margin-top: 3px; white-space: nowrap; }
.verdict .vpill { margin-top: 8px; }
.vbar { position: relative; height: 4px; border-radius: 99px; background: rgba(148,164,189,.15); margin-top: 8px; }
.vbar i { position: absolute; left: 0; top: 0; bottom: 0; border-radius: 99px; }
.vbar .tick { position: absolute; top: -2px; bottom: -2px; width: 1px; background: rgba(238,243,251,.7); }
.prenote { font: 400 11.5px/1.6 'JetBrains Mono', monospace; color: var(--faint); margin: 8px 0 0; }
.prenote b { color: #dfe8f6; font-weight: 500; }
[data-testid="stImage"] img { border-radius: 18px; border: 1px solid var(--line); display: block; }
.aia-meta { display: flex; justify-content: space-between; gap: 8px; margin: 9px 2px 0; font: 500 10px 'JetBrains Mono', monospace; letter-spacing: .04em; color: var(--faint); flex-wrap: wrap; }
.aia-meta b { color: #dbe6f5; font-weight: 600; }

/* ---------- decision-hour inspector ---------- */
.inspector-head { display: flex; justify-content: space-between; align-items: flex-end; gap: 16px; flex-wrap: wrap; margin: 2px 0 12px; }
.inspector-time { font: 600 30px/1.05 'Space Grotesk', sans-serif; letter-spacing: -.03em; color: #f5f8fe; }
.inspector-time small { font: 500 11.5px 'JetBrains Mono', monospace; color: var(--faint); margin-left: 9px; letter-spacing: .04em; }
.inspector-chips { display: flex; gap: 7px; flex-wrap: wrap; margin-top: 9px; }
.chart-title { display: flex; align-items: baseline; justify-content: space-between; gap: 8px; margin: 12px 0 0; flex-wrap: wrap; }
.chart-title h3 { font: 600 13.5px 'Inter', sans-serif; color: #e9f0fa; margin: 0; }
.chart-title span { font: 500 10px 'JetBrains Mono', monospace; color: var(--faint); letter-spacing: .04em; text-align: right; }
.audit { display: flex; flex-direction: column; gap: 8px; margin-top: 10px; }
.audit-row { display: grid; grid-template-columns: 128px minmax(0, 1fr) 62px; align-items: center; gap: 8px; font: 500 10px 'JetBrains Mono', monospace; color: #b3c3da; }
.audit-row .aname { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; color: #c6d3e6; }
.audit-row .aval { text-align: right; color: var(--muted); }
.zbar { position: relative; height: 8px; border-radius: 99px; background: rgba(148,164,189,.10); }
.zbar .axis { position: absolute; left: 50%; top: -2px; bottom: -2px; width: 1px; background: rgba(200,215,240,.25); }
.zbar i { position: absolute; top: 1px; height: 6px; border-radius: 99px; }
.audit-legend { display: flex; gap: 14px; margin-top: 10px; font: 500 9.5px 'JetBrains Mono', monospace; color: var(--faint); flex-wrap: wrap; }
.audit-legend i { width: 7px; height: 7px; border-radius: 50%; display: inline-block; margin-right: 5px; }

/* ---------- forecast lab ---------- */
.lab-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; margin-top: 4px; }
.split-card { border: 1px solid var(--line); border-radius: 18px; padding: 15px 16px 13px; background: rgba(11,18,32,.74); min-width: 0; }
.split-card .split-head { display: flex; align-items: center; justify-content: space-between; gap: 10px; margin-bottom: 11px; flex-wrap: wrap; }
.split-card .split-head h3 { font: 600 14px 'Inter', sans-serif; color: #eef3fb; margin: 0; }
.split-card .split-head span { font: 500 10px 'JetBrains Mono', monospace; letter-spacing: .08em; text-transform: uppercase; color: var(--faint); }
.cm { display: grid; grid-template-columns: 70px minmax(0, 1fr) minmax(0, 1fr); gap: 6px; align-items: stretch; }
.cm .h { font: 600 9px 'JetBrains Mono', monospace; letter-spacing: .1em; text-transform: uppercase; color: var(--faint); text-align: center; padding: 2px 0 3px; }
.cm .rl { font: 600 9px 'JetBrains Mono', monospace; letter-spacing: .07em; text-transform: uppercase; color: var(--faint); display: flex; align-items: center; justify-content: flex-end; padding-right: 5px; text-align: right; line-height: 1.35; }
.cm .cell { border-radius: 12px; padding: 9px 11px 8px; border: 1px solid var(--line); background: rgba(6,10,19,.55); min-width: 0; }
.cm .cell .cv { font: 600 21px/1.1 'Space Grotesk', sans-serif; color: #d6e1f0; }
.cm .cell .cl { font: 500 9px 'JetBrains Mono', monospace; letter-spacing: .08em; text-transform: uppercase; color: var(--muted); margin-top: 3px; }
.cm .cell.tp { border-color: rgba(126,226,168,.34); background: rgba(126,226,168,.075); }
.cm .cell.tp .cv { color: #9fe8bf; }
.cm .cell.fp, .cm .cell.fn { border-color: rgba(255,107,122,.3); background: rgba(255,107,122,.065); }
.cm .cell.fp .cv, .cm .cell.fn .cv { color: #ffb0b8; }
.cm .cell.tn .cv { color: #d6e1f0; }
.cm .cell.zero { border-color: var(--line); background: rgba(6,10,19,.55); }
.cm .cell.zero .cv { color: #61738f; }
.mini-stats { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 7px; margin-top: 10px; }
.mini { border: 1px solid var(--line); border-radius: 12px; padding: 8px 10px 7px; background: rgba(6,10,19,.45); min-width: 0; }
.mini .mv { font: 600 16px/1.1 'Space Grotesk', sans-serif; color: #eef3fb; }
.mini .ml { font: 500 9px 'JetBrains Mono', monospace; letter-spacing: .08em; text-transform: uppercase; color: var(--faint); margin-top: 3px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.cov-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; margin-bottom: 12px; }
.cov-card { border: 1px solid var(--line); border-radius: 18px; padding: 15px 16px 13px; background: rgba(11,18,32,.74); min-width: 0; }
.cov-card .cv-top { display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 8px; }
.cov-card .cv-name { font: 600 12px 'Inter', sans-serif; color: #eef3fb; display: flex; align-items: center; gap: 8px; }
.cov-card .cv-big { font: 600 30px/1 'Space Grotesk', sans-serif; letter-spacing: -.02em; color: #f4f8fe; }
.cov-card .cv-big small { font: 500 13px 'JetBrains Mono', monospace; color: var(--muted); margin-left: 4px; }
.cov-card .cv-sub { font: 400 11.5px/1.55 'Inter', sans-serif; color: var(--muted); margin-top: 7px; }
.cov-card .cv-sub b { color: #e8effa; font-weight: 600; }
.cov { font: 500 11px 'JetBrains Mono', monospace; white-space: nowrap; }
.cov.yes { color: #9fe8bf; }
.cov.no { color: #ff9aa5; }
.cov.na { color: var(--faint); }

/* ---------- method ---------- */
.method-grid { display: grid; grid-template-columns: minmax(0, 1.04fr) minmax(0, .96fr); gap: 14px; align-items: start; }
.step-list { display: flex; flex-direction: column; gap: 9px; }
.step-item { display: grid; grid-template-columns: 30px minmax(0, 1fr); gap: 11px; border: 1px solid var(--line); border-radius: 15px; padding: 12px 14px; background: rgba(11,18,32,.66); }
.step-item .sn { font: 600 11.5px 'JetBrains Mono', monospace; color: var(--gold); padding-top: 2px; }
.step-item h4 { font: 600 13.5px 'Inter', sans-serif; margin: 0 0 4px; color: #edf3fb; }
.step-item p { font: 400 12.4px/1.6 'Inter', sans-serif; color: #9fb0c9; margin: 0; }
.step-item p b { color: #dfe8f6; font-weight: 600; }
.step-item code, .limit code, .panel code { font-family: 'JetBrains Mono', monospace; font-size: 11px; color: var(--teal); background: none; padding: 0; }
.checks { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
.check { display: flex; gap: 9px; border: 1px solid var(--line); border-radius: 13px; padding: 10px 11px; background: rgba(11,18,32,.6); font-size: 12px; line-height: 1.5; color: #a9b8d0; }
.check b { color: #e8effa; display: block; font-weight: 600; margin-bottom: 1px; }
.check .tick { color: var(--green); font: 600 12px 'JetBrains Mono', monospace; }
.limit { border-left: 2px solid rgba(255,107,122,.55); padding: 3px 0 3px 12px; margin: 0 0 11px; }
.limit b { display: block; color: #f0f4fb; font-size: 12.8px; margin-bottom: 2px; }
.limit span { font-size: 12.4px; line-height: 1.58; color: #9fb0c9; }
.feat-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 0 18px; }
.feat { display: grid; grid-template-columns: minmax(0, 138px) minmax(0, 1fr); gap: 9px; padding: 5px 0; border-bottom: 1px solid rgba(148,164,189,.08); font-size: 11.8px; line-height: 1.45; }
.feat code { font: 500 10.5px 'JetBrains Mono', monospace; color: var(--teal); background: none; padding: 0; white-space: normal; overflow-wrap: anywhere; }
.feat span { color: var(--muted); }
.cmd { font: 500 11.5px/1.75 'JetBrains Mono', monospace; color: #cfe0f5; background: rgba(5,9,17,.8); border: 1px solid var(--line); border-radius: 13px; padding: 12px 15px; white-space: pre-wrap; overflow-wrap: anywhere; }
.app-foot { display: flex; justify-content: space-between; gap: 16px; margin-top: 26px; padding-top: 13px; border-top: 1px solid var(--line); font: 400 10.5px 'JetBrains Mono', monospace; color: var(--faint); flex-wrap: wrap; }

/* ---------- native Streamlit controls ---------- */
[data-testid="stWidgetLabel"] p { font: 600 10px 'JetBrains Mono', monospace !important; letter-spacing: .1em; text-transform: uppercase; color: var(--faint) !important; }
[data-testid="stSelectbox"] > div > div { background: rgba(11,18,32,.88) !important; border: 1px solid var(--line) !important; border-radius: 12px !important; min-height: 42px; color: var(--text) !important; }
[data-testid="stSelectbox"] > div > div:hover { border-color: var(--line-strong) !important; }
[data-testid="stSelectbox"] svg { color: var(--muted); }
[data-baseweb="popover"], [data-baseweb="menu"], [data-baseweb="select"] ul { background: #0d1626 !important; }
[data-baseweb="menu"] li, [data-baseweb="popover"] li { color: #dfe8f6 !important; }
[data-baseweb="menu"] li:hover { background: rgba(255,180,84,.10) !important; }
[data-testid="stSlider"] [data-testid="stSliderTickBar"], [data-testid="stSlider"] [data-testid="stTickBar"] { display: none; }
[data-testid="stSlider"] [data-baseweb="slider"] > div > div { background: rgba(148,164,189,.18) !important; }
[data-testid="stSlider"] [role="slider"] { border-color: var(--gold) !important; background: var(--gold) !important; box-shadow: 0 0 0 4px rgba(255,180,84,.16) !important; }
[data-testid="stSlider"] [data-testid="stSliderThumbValue"], [data-testid="stSlider"] [data-testid="stSliderTickBarMin"], [data-testid="stSlider"] [data-testid="stSliderTickBarMax"] { font-family: 'JetBrains Mono', monospace !important; color: var(--gold) !important; }
[data-testid="stExpander"] { border: 1px solid var(--line) !important; border-radius: 16px !important; background: rgba(11,18,32,.6) !important; }
[data-testid="stExpander"] summary p { font: 600 12.5px 'Inter', sans-serif !important; color: #dfe8f6 !important; }
[data-testid="stButtonGroup"] [role="radiogroup"] { gap: 4px; background: rgba(11,18,32,.78); border: 1px solid var(--line); border-radius: 12px; padding: 4px; width: fit-content; flex-wrap: wrap; }
[data-testid="stButtonGroup"] button[data-variant="segmented_control"] { border-radius: 9px !important; border: 1px solid transparent !important; background: transparent !important; color: var(--muted) !important; min-height: 32px; padding: 4px 12px !important; }
[data-testid="stButtonGroup"] button[data-variant="segmented_control"] p { font: 600 12px 'Inter', sans-serif !important; color: var(--muted) !important; margin: 0; }
[data-testid="stButtonGroup"] button[data-variant="segmented_control"]:hover p { color: var(--text) !important; }
[data-testid="stButtonGroup"] button[data-variant="segmented_control"][aria-checked="true"], [data-testid="stButtonGroup"] button[data-variant="segmented_control"][aria-pressed="true"] { background: rgba(255,180,84,.16) !important; border-color: rgba(255,180,84,.36) !important; }
[data-testid="stButtonGroup"] button[data-variant="segmented_control"][aria-checked="true"] p { color: #ffd9a6 !important; }
.stDataFrame { border: 1px solid var(--line); border-radius: 14px; overflow: hidden; }
[data-testid="stAlert"] { border-radius: 12px; }

@media (max-width: 1080px) {
  .hero, .gallery-head, .method-grid { grid-template-columns: 1fr; }
  .disk-card { justify-self: start; max-width: 360px; }
  .stats, .cov-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .pipeline { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .verdicts { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .lab-grid { grid-template-columns: 1fr; }
}
@media (max-width: 720px) {
  .event-facts { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .feat-grid, .checks { grid-template-columns: 1fr; }
}
"""


def inject_theme() -> None:
    """Inject the Helioscope stylesheet once per rerun."""

    st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)


def md(fragment: str) -> None:
    """Render an HTML fragment with indentation stripped so Markdown never turns it into code."""

    cleaned = "\n".join(line.strip() for line in fragment.strip().splitlines())
    st.markdown(cleaned, unsafe_allow_html=True)


def esc(value: Any) -> str:
    return html.escape(str(value))


def tag(text: str, kind: str = "neutral") -> str:
    return f'<span class="tag {kind}">{esc(text)}</span>'


def sun_svg() -> str:
    return (
        '<svg viewBox="0 0 44 44" aria-hidden="true">'
        "<defs>"
        '<radialGradient id="sunGlow" cx="50%" cy="50%" r="50%">'
        '<stop offset="0%" stop-color="#ffb454" stop-opacity=".55"/>'
        '<stop offset="62%" stop-color="#ff7a45" stop-opacity=".14"/>'
        '<stop offset="100%" stop-color="#ff7a45" stop-opacity="0"/>'
        "</radialGradient>"
        "</defs>"
        '<circle cx="22" cy="22" r="21" fill="url(#sunGlow)"/>'
        '<g stroke="#ffb454" stroke-width="1.7" stroke-linecap="round">'
        '<line x1="22" y1="2.5" x2="22" y2="7"/><line x1="22" y1="37" x2="22" y2="41.5"/>'
        '<line x1="2.5" y1="22" x2="7" y2="22"/><line x1="37" y1="22" x2="41.5" y2="22"/>'
        '<line x1="8.2" y1="8.2" x2="11.4" y2="11.4"/><line x1="32.6" y1="32.6" x2="35.8" y2="35.8"/>'
        '<line x1="35.8" y1="8.2" x2="32.6" y2="11.4"/><line x1="11.4" y1="32.6" x2="8.2" y2="35.8"/>'
        "</g>"
        '<circle cx="22" cy="22" r="10.2" fill="#ff7a45" fill-opacity=".22" stroke="#ffb454" stroke-width="1.7"/>'
        '<path d="M16.5 24.5c2.2-5.6 6.4-7.8 11-7.6-1.2 4.6-4.6 8.4-11 7.6Z" fill="#ff7a45" fill-opacity=".75"/>'
        "</svg>"
    )


def topbar_html(version: str = "v0.2.0") -> str:
    return (
        '<div class="topbar">'
        f'<div class="brand">{sun_svg()}'
        '<div><div class="brand-name">HELIO<span>SCOPE</span></div>'
        f'<div class="brand-sub">XRS flare forecast desk &middot; {esc(version)}</div></div></div>'
        '<div class="topbar-meta"><span class="dot"></span>GOES-15 XRS &middot; 1-minute cadence'
        '<span class="sep"></span>NASA SDO/AIA &times; NOAA NCEI</div>'
        "</div>"
    )


def footer_html() -> str:
    return (
        '<div class="app-foot">'
        "<span>Data: NOAA NCEI GOES-15 XRS 1-min netCDF &middot; NASA SDO/AIA via Helioviewer.org</span>"
        "<span>Offline forecast desk &middot; every number is read from committed artifacts</span>"
        "</div>"
    )


def section_head(kicker: str, title: str, aside: str = "", *, teal: bool = False) -> str:
    color = "var(--teal)" if teal else "var(--gold)"
    return (
        '<div class="section-head"><div>'
        f'<div class="kicker" style="color:{color}">{esc(kicker)}</div>'
        f"<h2>{title}</h2></div>"
        + (f'<div class="aside">{aside}</div>' if aside else "")
        + "</div>"
    )


def hero_eyebrow(text: str) -> str:
    return f'<div class="eyebrow"><span class="pulse"></span>{esc(text)}</div>'


def base_figure(*, height: int = 320, margin: dict[str, int] | None = None) -> go.Figure:
    fig = go.Figure()
    fig.update_layout(
        template=None,
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": FONT_SANS, "color": "#b9c9df", "size": 12},
        margin=margin or {"l": 6, "r": 10, "t": 14, "b": 6},
        hoverlabel={
            "bgcolor": "#0f1a2d",
            "bordercolor": "rgba(148,164,189,.35)",
            "font": {"color": "#eef3fb", "family": FONT_MONO, "size": 11},
        },
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "x": 0,
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"size": 10.5, "color": "#a9b8d0"},
        },
    )
    axis = {
        "gridcolor": "rgba(148,164,189,.09)",
        "zeroline": False,
        "linecolor": "rgba(148,164,189,.22)",
        "tickfont": {"family": FONT_MONO, "size": 10, "color": "#7c8ea8"},
        "title_font": {"family": FONT_MONO, "size": 10.5, "color": "#7c8ea8"},
        "automargin": True,
    }
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig


def show_chart(fig: go.Figure, *, key: str | None = None) -> None:
    st.plotly_chart(
        fig,
        width="stretch",
        alt={
            "overview_lightcurve": "Daily X-ray peaks decline toward 2016.",
            "inspector_window": "Measured X-ray flux in the 24 hours before the selected decision.",
            "lab_pr": "Precision against recall, with the selected threshold marked.",
            "lab_roc": "Validation and test ROC curves for each model.",
            "lab_calibration": "Observed flare frequency against predicted probability.",
            "method_permutation": "Change in validation ROC-AUC when each feature is shuffled.",
            "method_cnn_history": "Training and validation loss and ROC-AUC by epoch.",
        }.get(key or "", "GOES X-ray forecast analysis"),
        theme=None,
        config={"displayModeBar": False, "responsive": True},
        key=key,
    )


def image_data_uri(path: Path) -> str:
    """Base64 data URI for a committed local JPEG/PNG image."""
    suffix = path.suffix.lower()
    mime = "image/png" if suffix == ".png" else "image/jpeg"
    payload = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{payload}"


def fmt_int(value: float) -> str:
    return f"{int(round(value)):,}"


def fmt(value: float | None, digits: int = 3) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "\u2014"
    return f"{float(value):.{digits}f}"


def fmt_flux(value: float | None) -> str:
    if value is None or not np.isfinite(value):
        return "\u2014"
    return f"{float(value):.2e} W/m\u00b2"


def class_from_flux(flux: float | None) -> str:
    """NOAA flare class string from peak 1-8 Angstrom flux in W/m^2."""
    if flux is None or not np.isfinite(flux):
        return "\u2014"
    flux = float(flux)
    if flux >= 1e-4:
        return f"X{flux / 1e-4:.1f}"
    if flux >= 1e-5:
        return f"M{flux / 1e-5:.1f}"
    if flux >= 1e-6:
        return f"C{flux / 1e-6:.1f}"
    if flux >= 1e-7:
        return f"B{flux / 1e-7:.1f}"
    return f"A{flux / 1e-8:.1f}"
