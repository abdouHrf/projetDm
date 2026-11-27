from __future__ import annotations

import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from PIL import Image
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------------
# Paths and project imports
# ---------------------------------------------------------------------
APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

from src.data_loader import (  # noqa: E402
    PM25_ALERT,
    NO2_ALERT,
    add_alert_labels,
    load_dataset,
    restriction_measure,
)
from src.linear_traffic import prepare_features  # noqa: E402
from src.logistic_alert import prepare_alert_features  # noqa: E402
from src.decision_support import build_restriction_plan  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)

# ---------------------------------------------------------------------
# Page setup and styling
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="Environmental Intelligence",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@400;500;600;700;800&display=swap');

    :root {
        --bg: #03070d;
        --panel: #090f18;
        --panel2: #0d1723;
        --line: rgba(135, 161, 183, .12);
        --muted: #8293a5;
        --text: #e5edf5;
        --teal: #36cdbb;
        --blue: #5795df;
        --gold: #d9b45e;
    }
    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }
    .stApp {
        background:
          radial-gradient(circle at 85% 0%, rgba(22, 67, 78, .10), transparent 27%),
          radial-gradient(circle at 5% 20%, rgba(24, 48, 76, .07), transparent 25%),
          var(--bg);
        color: var(--text);
    }
    [data-testid="stHeader"] { background: rgba(8,19,33,.82); }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #080e17 0%, #050a11 100%);
        border-right: 1px solid var(--line);
    }
    [data-testid="stMainBlockContainer"] { padding-top: 2rem; padding-bottom: 2rem; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] { line-height: 1.45; }
    [data-testid="stSidebar"] * { color: #dce9f3; }
    [data-testid="stSidebar"] .stRadio label {
        padding: 8px 10px;
        border-radius: 10px;
    }
    h1, h2, h3, h4 {
        font-family: 'Manrope', sans-serif !important;
        color: #f1f7fb !important;
        letter-spacing: -.025em;
    }
    p, label, .stMarkdown { color: #d5e1eb; }
    .hero {
        animation: riseIn .55s ease both;
        position: relative;
        overflow: hidden;
        padding: 28px 32px;
        border: 1px solid rgba(66,229,207,.2);
        border-radius: 22px;
        background: linear-gradient(115deg, rgba(10,22,33,.99), rgba(8,15,25,.99) 55%, rgba(10,29,32,.94));
        box-shadow: 0 18px 50px rgba(0,0,0,.20);
        margin-bottom: 22px;
    }
    .hero:after {
        content: "";
        position: absolute;
        width: 230px; height: 230px;
        right: -55px; top: -110px;
        border: 1px solid rgba(66,229,207,.25);
        border-radius: 50%;
        box-shadow: 0 0 0 25px rgba(66,229,207,.025), 0 0 0 55px rgba(66,229,207,.02);
    }
    @keyframes riseIn { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: translateY(0); } }
    .eyebrow {
        color: var(--teal);
        font-size: 11px;
        font-weight: 800;
        letter-spacing: .19em;
        text-transform: uppercase;
        margin-bottom: 9px;
    }
    .hero-title {
        color: #f4f8fb;
        font-family: 'Manrope', sans-serif;
        font-size: clamp(25px, 3vw, 38px);
        line-height: 1.15;
        font-weight: 800;
        margin: 0 0 9px 0;
    }
    .hero-sub { color: #a9bdce; font-size: 14px; max-width: 720px; }
    .metric-card {
        position: relative;
        background: linear-gradient(145deg, rgba(12,21,32,.99), rgba(7,13,21,.99));
        border: 1px solid var(--line);
        border-radius: 17px;
        padding: 18px 20px;
        min-height: 112px;
        box-shadow: 0 10px 28px rgba(0,0,0,.16);
        transition: transform .22s ease, border-color .22s ease, box-shadow .22s ease, background .22s ease;
    }
    .metric-card:hover {
        transform: translateY(-4px);
        border-color: rgba(66,229,207,.52);
        box-shadow: 0 14px 34px rgba(0,0,0,.28), 0 0 22px rgba(66,229,207,.12);
        background: linear-gradient(145deg, rgba(15,28,40,.99), rgba(8,17,27,.99));
    }
    .metric-label {
        color: #92aabd; font-size: 11px; font-weight: 700;
        letter-spacing: .09em; text-transform: uppercase;
    }
    .metric-value {
        color: #f3f8fc; font-family: 'Manrope',sans-serif;
        font-size: 27px; font-weight: 800; margin-top: 7px;
    }
    .metric-help { color: #829bae; font-size: 11px; margin-top: 2px; }
    .section-kicker {
        color: var(--teal); text-transform: uppercase; letter-spacing: .15em;
        font-size: 10px; font-weight: 800; margin: 8px 0 5px;
    }
    .info-panel {
        background: rgba(9,16,25,.94);
        border: 1px solid var(--line);
        border-radius: 15px;
        padding: 18px 20px;
        transition: border-color .22s ease, box-shadow .22s ease, transform .22s ease;
    }
    .info-panel:hover {
        border-color: rgba(101,169,255,.42);
        box-shadow: 0 0 24px rgba(101,169,255,.10);
        transform: translateY(-2px);
    }
    .small-muted { color: #8fa6ba; font-size: 12px; }
    div[data-testid="stPlotlyChart"] {
        background: rgba(7,12,19,.82);
        border: 1px solid var(--line);
        border-radius: 15px;
        padding: 8px;
    }
    .stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] button {
        border: 1px solid rgba(66,229,207,.32) !important;
        border-radius: 12px !important;
        color: #eaf8f7 !important;
        background: linear-gradient(110deg, rgba(12,35,42,.98), rgba(12,25,38,.99)) !important;
        font-weight: 700 !important;
        padding: .62rem 1.05rem !important;
        transition: all .2s ease !important;
        box-shadow: 0 5px 18px rgba(0,0,0,.15);
    }
    .stButton > button:hover, .stDownloadButton > button:hover, [data-testid="stFormSubmitButton"] button:hover {
        border-color: #42e5cf !important;
        color: #ffffff !important;
        background: linear-gradient(110deg, rgba(18,58,59,.99), rgba(16,43,62,.99)) !important;
        transform: translateY(-2px);
        box-shadow: 0 0 0 1px rgba(66,229,207,.14), 0 0 24px rgba(66,229,207,.18) !important;
    }
    /* Sidebar navigation: compact dark buttons, no radio circles or dropdown menu */
    [data-testid="stSidebar"] [data-testid="stButton"] > button {
        width: 100%; justify-content: flex-start; text-align: left;
        background: rgba(8, 15, 24, .98) !important;
        border: 1px solid rgba(157,190,211,.10) !important;
        border-radius: 10px !important; color: #b9cbd9 !important;
        box-shadow: none !important; padding: .58rem .78rem !important;
        margin: 0 !important; transform: none !important;
    }
    [data-testid="stSidebar"] [data-testid="stButton"] > button:hover {
        background: rgba(15, 39, 45, .98) !important;
        border-color: rgba(66,229,207,.52) !important; color: #f4ffff !important;
        box-shadow: 0 0 18px rgba(66,229,207,.13) !important;
        transform: translateX(2px) !important;
    }
    [data-testid="stSidebar"] [data-testid="stButton"] > button:focus:not(:active) {
        border-color: rgba(66,229,207,.68) !important; color: #ffffff !important;
        box-shadow: 0 0 0 1px rgba(66,229,207,.20), 0 0 18px rgba(66,229,207,.10) !important;
    }
    [data-testid="stSidebar"] [data-testid="stButton"] > button p {
        font-weight: 650 !important; font-size: 13px !important;
    }
    .sidebar-nav-caption { color: #42e5cf; font-size: 10px; font-weight: 800; letter-spacing: .16em; margin: 10px 0 8px; }

    [data-testid="stSidebar"] [data-testid="stSelectbox"] > div > div {
        background: rgba(8,15,24,.98);
        border: 1px solid rgba(157,190,211,.16);
        border-radius: 11px;
    }
    [data-testid="stSidebar"] [data-testid="stSelectbox"] > div > div:hover {
        border-color: rgba(66,229,207,.5);
        box-shadow: 0 0 18px rgba(66,229,207,.10);
    }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: #93aabd; }
    [data-testid="stSidebar"] hr { margin: 14px 0; }
    .stSelectbox, .stSlider, .stNumberInput { transition: filter .2s ease; }
    .stSelectbox:hover, .stSlider:hover, .stNumberInput:hover { filter: drop-shadow(0 0 8px rgba(66,229,207,.10)); }
    div[data-testid="stAlert"] { border-radius: 13px; border: 1px solid rgba(157,190,211,.13); }
    div[data-testid="stPlotlyChart"] { transition: border-color .2s ease, box-shadow .2s ease; }
    div[data-testid="stPlotlyChart"]:hover { border-color: rgba(66,229,207,.32); box-shadow: 0 0 20px rgba(66,229,207,.08); }
    div[data-baseweb="select"] > div, .stNumberInput input {
        background: #0a121d;
        border-color: rgba(157,190,211,.2);
        color: #eaf2f8;
        border-radius: 10px;
    }
    [data-testid="stDataFrame"] {
        border: 1px solid var(--line);
        border-radius: 12px;
        overflow: hidden;
    }
    hr { border-color: var(--line); }

    /* More breathing room between navigation buttons and content cards */
    [data-testid="stSidebar"] [data-testid="stElementContainer"]:has([data-testid="stButton"]) {
        margin-bottom: .62rem !important;
    }
    [data-testid="stHorizontalBlock"] {
        gap: 1.35rem !important;
    }
    .metric-card {
        margin: 5px 0 14px !important;
    }
    .info-panel {
        margin: 7px 0 15px !important;
    }
    div[data-testid="stPlotlyChart"] {
        margin: 7px 0 17px !important;
    }
    [data-testid="stMainBlockContainer"] [data-testid="stVerticalBlock"] {
        gap: 1.05rem;
    }
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
        gap: .35rem !important;
    }
    [data-testid="stSidebar"] [data-testid="stElementContainer"]:has([data-testid="stButton"]) {
        margin-bottom: .25rem !important;
    }
    [data-testid="stSidebarContent"] {
        overflow-y: auto !important;
    }
    [data-testid="stAppViewContainer"], [data-testid="stMain"] {
        background-color: #03070d;
    }

    /* Original report figures: polished cards that match the AirQuality UI. */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: linear-gradient(145deg, rgba(15,29,43,.98), rgba(8,17,27,.98)) !important;
        border: 1px solid rgba(74,111,137,.30) !important;
        border-radius: 15px !important;
        padding: 12px 13px 8px !important;
        box-shadow: 0 8px 24px rgba(0,0,0,.16) !important;
        transition: border-color .2s ease, transform .2s ease, box-shadow .2s ease;
    }
    [data-testid="stVerticalBlockBorderWrapper"]:hover {
        border-color: rgba(41,217,199,.42) !important;
        box-shadow: 0 12px 28px rgba(0,0,0,.22), 0 0 18px rgba(41,217,199,.06) !important;
        transform: translateY(-2px);
    }
    .report-figure-heading { display:flex;align-items:center;gap:12px;margin:0 0 12px;padding:2px 2px 11px;border-bottom:1px solid rgba(135,161,183,.13); }
    .report-figure-mark { width:34px;height:34px;display:flex;align-items:center;justify-content:center;border-radius:10px;background:rgba(41,217,199,.12);border:1px solid rgba(41,217,199,.20);color:#35dfd0;font-size:17px;font-weight:800;flex:0 0 auto; }
    .report-figure-title { color:#eaf3fa;font-size:16px;font-weight:800;line-height:1.35; }
    .report-figure-subtitle { color:#91a8bc;font-size:11px;line-height:1.45;margin-top:4px; }
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: linear-gradient(145deg, #0b1521 0%, #0a1420 100%) !important;
        border: 1px solid #1e3448 !important;
        border-radius: 16px !important;
    }
    [data-testid="stImage"] img {
        border-radius: 10px !important;
        background: #0b1521 !important;
        display: block;
    }
    [data-testid="stImage"] { margin:0 !important; }
    footer { visibility: hidden; }


    /* =====================================================
       AIRQUALITY — REFERENCE UI POLISH (visual layer only)
       ===================================================== */
    :root {
        --bg: #070b12;
        --panel: #0e1a28;
        --panel2: #111f30;
        --line: rgba(135,161,183,.14);
        --muted: #8498ad;
        --text: #eaf1f8;
        --teal: #29d9c7;
        --blue: #8a78e8;
        --gold: #e7a45b;
    }
    .stApp { background:#070b12 !important; }
    [data-testid="stHeader"] { background:#080e17 !important; border-bottom:1px solid #172536; }
    [data-testid="stSidebar"] { background:#080e17 !important; border-right:1px solid #1b2b3b !important; }
    [data-testid="stSidebar"] > div:first-child { padding:1rem .8rem 1rem !important; }
    [data-testid="stMainBlockContainer"] { max-width:1500px; padding-top:1.2rem !important; padding-bottom:2rem !important; }

    .aq-brand { display:flex; align-items:center; gap:13px; padding:13px 10px 28px; }
    .aq-brand-icon { width:52px;height:52px;display:flex;align-items:center;justify-content:center;border-radius:16px;background:linear-gradient(145deg,rgba(41,217,199,.19),rgba(41,217,199,.08));border:1px solid rgba(41,217,199,.25);color:#35dfd0;font-size:31px;font-weight:700;box-shadow:0 8px 22px rgba(41,217,199,.08); }
    .aq-brand-name { color:#f1f6fb;font-family:Manrope,sans-serif;font-size:19px;font-weight:850;letter-spacing:-.6px; }
    .aq-brand-caption { color:#6f879d;font-size:8px;font-weight:700;letter-spacing:1.4px;margin-top:4px; }
    .sidebar-nav-caption { color:#7289a0 !important;font-size:9px !important;letter-spacing:1.5px !important;margin:0 0 8px 10px !important; }
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap:.52rem !important; }
    [data-testid="stSidebar"] [data-testid="stElementContainer"]:has([data-testid="stButton"]) { margin-bottom:.22rem !important; }
    [data-testid="stSidebar"] [data-testid="stButton"] > button {
        min-height:54px !important;padding:.72rem .9rem !important;text-align:left !important;justify-content:flex-start !important;
        border:1px solid transparent !important;border-radius:15px !important;background:transparent !important;color:#a9bdd0 !important;
        box-shadow:none !important;transition:background .2s ease,border-color .2s ease,transform .2s ease !important;
    }
    [data-testid="stSidebar"] [data-testid="stButton"] > button p { font-size:14px !important;font-weight:600 !important; }
    [data-testid="stSidebar"] [data-testid="stButton"] > button:hover {
        background:linear-gradient(100deg,rgba(23,55,67,.72),rgba(14,29,43,.9)) !important;
        border-color:#24485a !important;color:#effbff !important;transform:translateX(2px) !important;
    }
    [data-testid="stSidebar"] [data-testid="stButton"] > button:focus:not(:active) {
        background:linear-gradient(105deg,rgba(25,105,101,.48),rgba(17,43,58,.96)) !important;
        border-color:rgba(41,217,199,.30) !important;color:#35e0d0 !important;
        box-shadow:inset 3px 0 0 #35dfd0,0 7px 20px rgba(0,0,0,.14) !important;
    }
    [data-testid="stSidebar"] hr { border-color:#1c2c3c !important;margin:14px 0 !important; }

    .lstm-intro-card {
        position:relative;overflow:hidden;padding:20px 22px;border-radius:17px;
        background:linear-gradient(115deg,rgba(13,32,46,.98),rgba(12,23,38,.98) 62%,rgba(20,39,54,.94));
        border:1px solid #244055;box-shadow:0 12px 28px rgba(0,0,0,.16);margin:13px 0 18px;
    }
    .lstm-intro-card:after {
        content:"";position:absolute;width:170px;height:170px;right:-62px;top:-95px;border-radius:50%;
        background:rgba(41,217,199,.10);filter:blur(2px);
    }
    .lstm-intro-kicker { color:#39dcca;font-size:9px;font-weight:850;letter-spacing:1.7px;text-transform:uppercase;margin-bottom:7px; }
    .lstm-intro-title { color:#f0f7fb;font-family:Manrope,sans-serif;font-size:25px;font-weight:850;letter-spacing:-.7px; }
    .lstm-intro-copy { color:#9cb2c5;font-size:12px;line-height:1.65;margin-top:6px;max-width:850px; }
    .lstm-status-pill { display:inline-flex;align-items:center;gap:7px;padding:6px 10px;border:1px solid rgba(54,217,199,.22);border-radius:999px;background:rgba(41,217,199,.09);color:#5de2d4;font-size:10px;font-weight:750;margin-top:13px; }
    .lstm-control-card {
        background:linear-gradient(145deg,#101f2e,#0b1521);border:1px solid #21394d;border-radius:16px;
        padding:17px 18px 15px;margin:12px 0 17px;box-shadow:0 9px 24px rgba(0,0,0,.13);
    }
    .lstm-section-label { color:#eaf3fa;font-size:14px;font-weight:800;margin-bottom:3px; }
    .lstm-section-help { color:#829bb0;font-size:11px;margin-bottom:10px; }
    .lstm-result-ready {
        background:linear-gradient(110deg,rgba(18,42,55,.94),rgba(11,25,39,.98));
        border:1px solid #244256;border-radius:16px;padding:17px 19px;margin:16px 0;
    }
    .lstm-result-ready strong { color:#eaf5fa;font-size:14px; }
    .lstm-result-ready span { color:#91a9bd;font-size:12px;line-height:1.6; }
    /* Slim page heading and breadcrumb-style top strip. */
    .hero { padding:0 !important;margin:4px 0 17px !important;background:transparent !important;border:0 !important;border-radius:0 !important;box-shadow:none !important;animation:none !important; }
    .hero:after { display:none !important; }
    .eyebrow { font-size:9px !important;letter-spacing:1.7px !important;margin-bottom:6px !important; }
    .hero-title { font-size:25px !important;line-height:1.2 !important;margin:0 0 4px !important; }
    .hero-sub { color:#8fa4b8 !important;font-size:11px !important; }
    .aq-topbar { display:flex;align-items:center;justify-content:space-between;border-bottom:1px solid #1a2a3a;padding:0 0 13px;margin:0 0 23px;color:#8298ad;font-size:10px; }
    .aq-topbar strong { color:#eaf2f8;font-weight:700; }
    .aq-avatar { display:inline-flex;width:30px;height:30px;align-items:center;justify-content:center;border-radius:50%;background:#183d49;border:1px solid #315767;color:#36dfd0;font-size:10px;font-weight:800; }

    /* Compact cards with tiny icon tiles and soft teal edge detail. */
    /* Premium KPI tiles: dark glass surface with a distinct accent per metric. */
    .metric-card {
        position:relative !important;overflow:hidden !important;
        background:linear-gradient(145deg,#111f2e 0%,#0b1521 72%) !important;
        border:1px solid #20364a !important;border-radius:16px !important;
        padding:19px 19px 17px !important;min-height:126px !important;
        box-shadow:0 9px 24px rgba(0,0,0,.16),inset 0 1px 0 rgba(255,255,255,.025) !important;
        margin:4px 0 15px !important;transition:transform .22s ease,border-color .22s ease,box-shadow .22s ease !important;
    }
    .metric-card:before {
        content:"";position:absolute;left:0;top:14px;bottom:14px;width:3px;
        border-radius:0 4px 4px 0;background:var(--metric-accent,#36d9c7);
        box-shadow:0 0 14px var(--metric-glow,rgba(54,217,199,.25));
    }
    .metric-card:after {
        content:"";position:absolute;width:116px;height:116px;right:-44px;bottom:-65px;
        border-radius:50%;background:var(--metric-soft,rgba(54,217,199,.10));
        filter:blur(2px);pointer-events:none;
    }
    .metric-card:hover {
        transform:translateY(-4px) !important;border-color:var(--metric-accent,#36d9c7) !important;
        box-shadow:0 15px 30px rgba(0,0,0,.24),0 0 22px var(--metric-glow,rgba(54,217,199,.10)) !important;
    }
    .metric-icon {
        position:absolute;right:16px;top:15px;width:44px;height:44px;border-radius:14px;
        display:flex;align-items:center;justify-content:center;
        background:var(--metric-soft,rgba(54,217,199,.13));
        border:1px solid var(--metric-border,rgba(54,217,199,.22));
        color:var(--metric-accent,#36d9c7);font-size:22px;font-weight:800;
        box-shadow:0 5px 16px rgba(0,0,0,.12);
    }
    .metric-label { color:#9bb0c3 !important;font-size:11px !important;font-weight:650 !important;letter-spacing:.01em !important;text-transform:none !important;padding-right:58px; }
    .metric-value { color:#f2f7fb !important;font-size:28px !important;font-weight:800 !important;letter-spacing:-.035em !important;margin-top:11px !important; }
    .metric-help { color:#8197aa !important;font-size:10px !important;margin-top:4px !important; }
    .info-panel { background:linear-gradient(145deg,#101e2d,#0b1521) !important;border:1px solid #1e3448 !important;border-radius:14px !important;padding:17px 19px !important;margin:6px 0 14px !important; }
    div[data-testid="stPlotlyChart"] { background:#0b1521 !important;border:1px solid #1c3042 !important;border-radius:13px !important;padding:6px !important;margin:6px 0 14px !important; }
    [data-testid="stHorizontalBlock"] { gap:1.1rem !important; }
    [data-testid="stDataFrame"] { border:1px solid #1d3042 !important;border-radius:11px !important;overflow:hidden; }
    div[data-baseweb="select"] > div, .stTextInput input { background:#0d1926 !important;border:1px solid #263b50 !important;border-radius:9px !important;color:#eaf2f8 !important; }
    .stButton > button,.stDownloadButton > button { border-radius:9px !important;min-height:38px !important;background:linear-gradient(110deg,#163c43,#102a3a) !important;border:1px solid rgba(41,217,199,.3) !important;color:#eaf8f7 !important;box-shadow:none !important; }
    .stButton > button:hover,.stDownloadButton > button:hover { border-color:#29d9c7 !important;box-shadow:0 0 18px rgba(41,217,199,.12) !important;transform:translateY(-1px) !important; }
    [data-testid="stAlert"] { border-radius:11px !important; }
    [data-testid="stPopover"] button { background:#101d2b !important;border:1px solid #26394b !important;border-radius:9px !important; }
    .settings-banner { display:flex;align-items:center;justify-content:space-between;gap:16px;padding:17px 19px;margin:4px 0 15px;border:1px solid #263d52;border-radius:13px;background:linear-gradient(110deg,#13283a,#0e1b2b); }
    .settings-banner-title { color:#eff6fb;font-size:15px;font-weight:800; }
    .settings-banner-sub { color:#8fa4b8;font-size:9px;margin-top:4px; }
    .settings-status { color:#45d9ad;background:rgba(40,194,144,.10);border:1px solid rgba(40,194,144,.22);border-radius:20px;padding:5px 10px;font-size:8px;white-space:nowrap; }
    .settings-card-head { display:flex;align-items:center;gap:9px;padding-bottom:11px;margin-bottom:12px;border-bottom:1px solid #26394b; }
    .settings-icon { width:28px;height:28px;display:flex;align-items:center;justify-content:center;border-radius:8px;background:rgba(41,217,199,.13);color:#36dfce;font-size:14px; }
    .settings-card-title { color:#eaf2f8;font-size:11px;font-weight:800; }
    .settings-card-sub { color:#7890a6;font-size:8px;margin-top:2px; }
    .settings-note { color:#7e94a9;font-size:9px;padding:8px 10px;border-radius:7px;background:#14263a;margin-top:10px; }
    .settings-row { display:flex;justify-content:space-between;gap:12px;padding:8px 2px;border-bottom:1px solid #26394b;font-size:9px; }
    .settings-row span { color:#8298ad; }.settings-row b { color:#e2edf5;font-weight:700; }
    .aq-footer { border-top:1px solid #1c2b3b;margin-top:30px;padding:15px 0 4px;display:flex;justify-content:space-between;color:#647b91;font-size:9px; }
    @media(max-width:900px){.hero-title{font-size:22px !important}.settings-banner{align-items:flex-start;flex-direction:column}}

    /* Header inspired by the supplied reference */
    [data-testid="stSidebarCollapseButton"] button {background:#101d2b !important;border:1px solid #26394b !important;border-radius:13px !important;min-width:46px !important;min-height:46px !important;color:#a9bdd0 !important;}
    [data-testid="stSidebarCollapseButton"] button:hover {border-color:#29d9c7 !important;background:#142b38 !important;}
    .aq-header-row {display:flex;align-items:center;gap:12px;}
    .aq-breadcrumb {color:#8da2b7;font-size:13px;white-space:nowrap;padding:10px 0;}
    .aq-breadcrumb strong {color:#f1f6fb;font-weight:750;}
    .aq-header-spacer {flex:1;}
    .aq-avatar {width:38px;height:38px;font-size:12px;}
    [data-testid="stMainBlockContainer"] > div:first-child {padding-top:.25rem;}
    .aq-topbar {border-bottom:1px solid #1a2a3a;padding:0 0 12px;margin:0 0 21px;}
    /* Fix the sidebar's excessive vertical gaps and centered navigation labels */
    [data-testid="stSidebar"] > div:first-child {padding:.65rem .65rem .8rem !important;}
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
        gap:.12rem !important; justify-content:flex-start !important;
    }
    [data-testid="stSidebar"] [data-testid="stElementContainer"] {
        margin-top:0 !important; margin-bottom:0 !important;
    }
    [data-testid="stSidebar"] .aq-brand {padding:7px 8px 16px !important;}
    [data-testid="stSidebar"] [data-testid="stButton"] {width:100% !important;}
    [data-testid="stSidebar"] [data-testid="stButton"] > button {
        min-height:43px !important;height:43px !important;
        padding: .45rem .72rem !important;
        display:flex !important;align-items:center !important;
        justify-content:flex-start !important;text-align:left !important;
        border-radius:11px !important;
    }
    [data-testid="stSidebar"] [data-testid="stButton"] > button > div {
        width:100% !important;justify-content:flex-start !important;
    }
    [data-testid="stSidebar"] [data-testid="stButton"] > button p {
        width:100% !important;text-align:left !important;margin:0 !important;
        font-size:13px !important;line-height:1.2 !important;
    }
    [data-testid="stSidebar"] .sidebar-nav-caption {margin:2px 0 5px 8px !important;}
    [data-testid="stSidebar"] hr {margin:9px 0 !important;}
    .aq-notification-title {font-size:13px;font-weight:800;color:#edf5fb;margin-bottom:4px;}
    .aq-notification-sub {font-size:10px;color:#8299ad;margin-bottom:10px;}
    .aq-notification-item {padding:10px 11px;margin:7px 0;border:1px solid #263b4e;
        border-radius:10px;background:#101e2c;}
    .aq-notification-item strong {display:block;color:#f0f6fb;font-size:11px;margin-bottom:3px;}
    .aq-notification-item span {color:#91a8bc;font-size:10px;line-height:1.45;}
    .aq-notification-dot {display:inline-block;width:7px;height:7px;border-radius:50%;
        background:#f2a65a;margin-right:7px;box-shadow:0 0 9px #f2a65a66;}
    .aq-notification-empty {padding:14px;border:1px dashed #294156;border-radius:10px;
        color:#8da4b8;font-size:11px;text-align:center;}
    [data-testid="stPopover"] > div {border-radius:12px !important;}


    /* Requested spacing/visibility fixes only — preserve the existing design. */
    [data-testid="stSidebar"] > div:first-child {
        padding: 1.05rem .8rem 1rem !important;
    }
    [data-testid="stSidebar"] .aq-brand {
        padding: 12px 10px 32px !important;
        margin-bottom: 3px !important;
    }
    [data-testid="stSidebar"] .sidebar-nav-caption {
        margin: 7px 0 12px 10px !important;
    }
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
        gap: .22rem !important;
    }
    [data-testid="stSidebar"] [data-testid="stElementContainer"]:has([data-testid="stButton"]) {
        margin-bottom: .32rem !important;
    }
    [data-testid="stSidebar"] hr {
        margin: 17px 0 15px !important;
    }
    /* Give the page's upper header area enough room to remain visible. */
    [data-testid="stMainBlockContainer"] {
        padding-top: 2rem !important;
    }
    [data-testid="stMainBlockContainer"] > div:first-child {
        padding-top: .5rem !important;
    }

    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------
def metric_card(label: str, value: str, help_text: str = "") -> None:
    label_lower = label.lower()
    if "city" in label_lower or "ville" in label_lower:
        icon, accent, soft = "⌖", "#a78bfa", "rgba(167,139,250,.15)"
    elif "alert" in label_lower or "risque" in label_lower or "seuil" in label_lower:
        icon, accent, soft = "⚠", "#f4a261", "rgba(244,162,97,.15)"
    elif "no2" in label_lower:
        icon, accent, soft = "◌", "#68a8ff", "rgba(104,168,255,.15)"
    elif "pm" in label_lower or "pollution" in label_lower:
        icon, accent, soft = "≋", "#36d9c7", "rgba(54,217,199,.15)"
    elif "accuracy" in label_lower or "f1" in label_lower or "auc" in label_lower or "r²" in label_lower:
        icon, accent, soft = "↗", "#43d6a5", "rgba(67,214,165,.15)"
    elif "date" in label_lower or "jour" in label_lower or "observation" in label_lower or "rows" in label_lower:
        icon, accent, soft = "▦", "#e7bd65", "rgba(231,189,101,.15)"
    else:
        icon, accent, soft = "⌁", "#7c9cff", "rgba(124,156,255,.15)"

    border = accent.replace("#", "")
    st.markdown(
        f"""
        <div class="metric-card" style="--metric-accent:{accent};--metric-soft:{soft};--metric-border:#{border}55;--metric-glow:{soft};">
          <div class="metric-icon">{icon}</div>
          <div class="metric-label">{label}</div>
          <div class="metric-value">{value}</div>
          <div class="metric-help">{help_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def hero(title: str, subtitle: str, eyebrow: str = "ENVIRONMENTAL INTELLIGENCE") -> None:
    st.markdown(
        f"""
        <div class="hero">
          <div class="eyebrow">{eyebrow}</div>
          <div class="hero-title">{title}</div>
          <div class="hero-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def chart_layout(fig, height: int = 360):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#cbd9e5", family="DM Sans"),
        margin=dict(l=20, r=20, t=48, b=20),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(gridcolor="rgba(160,190,210,.10)", zerolinecolor="rgba(160,190,210,.12)"),
        yaxis=dict(gridcolor="rgba(160,190,210,.10)", zerolinecolor="rgba(160,190,210,.12)"),
    )
    return fig


@st.cache_data(show_spinner="Chargement des données environnementales...")
def get_dataset():
    processed = DATA_DIR / "processed" / "air_traffic_merged.csv"
    if processed.exists():
        df = pd.read_csv(processed, parse_dates=["date"])
        source = "air_traffic_merged.csv"
    else:
        df, source = load_dataset()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = add_alert_labels(df)
    df = df.dropna(subset=["date", "city"]).sort_values(["city", "date"]).reset_index(drop=True)
    return df, source


@st.cache_resource
def load_joblib_model(filename: str):
    path = MODEL_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Fichier modèle introuvable : {path}")
    return joblib.load(path)


def safe_float(value, digits=2):
    try:
        number = float(value)
        return f"{number:,.{digits}f}"
    except Exception:
        return "—"


@st.cache_data(show_spinner=False)
def make_report_figure_dark(image_path: str):
    """Create a dark-theme display copy while preserving colored plot elements."""
    with Image.open(image_path) as source_image:
        image = source_image.convert("RGBA")
    pixels = np.asarray(image).copy()
    rgb = pixels[:, :, :3].astype(np.int16)

    channel_max = rgb.max(axis=2)
    channel_min = rgb.min(axis=2)
    saturation = channel_max - channel_min
    neutral = saturation < 24

    # Bright neutral backgrounds become the same navy used by the dashboard.
    bright = neutral & (channel_max >= 218)
    rgb[bright] = np.array([11, 21, 33], dtype=np.int16)

    # Dark neutral labels/axes become readable light text.
    dark = neutral & (channel_max <= 82)
    rgb[dark] = np.array([205, 219, 231], dtype=np.int16)

    # Mid-tone neutral gridlines become subdued blue-grey.
    middle = neutral & (channel_max > 82) & (channel_max < 218)
    rgb[middle] = np.array([48, 66, 84], dtype=np.int16)

    pixels[:, :, :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    return Image.fromarray(pixels, mode="RGBA")


def report_figure(filename: str, title: str, description: str = ""):
    """Render an original project figure in a dark-themed Streamlit card."""
    figure_path = REPORTS_DIR / "figures" / filename
    if not figure_path.exists():
        return False
    with st.container(border=True):
        st.markdown(
            f'<div class="report-figure-heading"><span class="report-figure-mark">▦</span>'
            f'<div><div class="report-figure-title">{title}</div>'
            f'<div class="report-figure-subtitle">{description}</div></div></div>',
            unsafe_allow_html=True,
        )
        try:
            st.image(
                make_report_figure_dark(str(figure_path)),
                use_container_width=True,
            )
        except Exception:
            # Keep the report figure available even if an unusual image format
            # cannot be transformed by Pillow.
            st.image(str(figure_path), use_container_width=True)
    return True


def report_gallery(section_title: str, figures: list[tuple[str, str, str]], columns: int = 2):
    """Display report figures in responsive-looking columns of matching cards."""
    available = [item for item in figures if (REPORTS_DIR / "figures" / item[0]).exists()]
    if not available:
        return
    st.markdown(f"### {section_title}")
    cols = st.columns(columns, gap="medium")
    for index, (filename, title, description) in enumerate(available):
        with cols[index % columns]:
            report_figure(filename, title, description)


def get_city_list(df: pd.DataFrame):
    return sorted(df["city"].dropna().astype(str).unique().tolist())


def get_logistic_bundle():
    model = load_joblib_model("logistic_alert.joblib")
    scaler = load_joblib_model("logistic_scaler.joblib")
    features = load_joblib_model("logistic_features.joblib")
    return model, scaler, list(features)


def logistic_evaluation(df: pd.DataFrame):
    X, y = prepare_alert_features(df)
    model, scaler, features = get_logistic_bundle()
    X = X.reindex(columns=features)
    valid = X.notna().all(axis=1) & y.notna()
    X, y = X.loc[valid], y.loc[valid].astype(int)
    if y.nunique() < 2:
        raise ValueError("La cible alert ne contient pas les deux classes.")
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    X_test_scaled = scaler.transform(X_test)
    probabilities = model.predict_proba(X_test_scaled)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probabilities),
    }
    return model, scaler, features, X, y, X_test, y_test, probabilities, predictions, metrics


def city_logistic_probability(df: pd.DataFrame, city: str):
    model, scaler, features = get_logistic_bundle()
    city_data = (
        df[df["city"].astype(str) == str(city)]
        .sort_values("date")
        .dropna(subset=["pm25", "no2", "traffic_volume"])
        .copy()
    )
    if len(city_data) < 2:
        raise ValueError(f"Pas assez d'historique pour calculer les variables de {city}.")
    last = city_data.iloc[-1]
    previous = city_data.iloc[-2]
    row = {
        "traffic_volume": last["traffic_volume"],
        "is_weekend": int(last["date"].weekday() >= 5),
        "month": int(last["date"].month),
        "pm25_lag1": float(previous["pm25"]),
        "no2_lag1": float(previous["no2"]),
    }
    for col in features:
        if col not in row:
            row[col] = float(last[col]) if col in city_data.columns and pd.notna(last[col]) else 0.0
    input_frame = pd.DataFrame([[row.get(col, 0.0) for col in features]], columns=features)
    probability = float(model.predict_proba(scaler.transform(input_frame))[0, 1])
    return probability


def lstm_city_prediction(df: pd.DataFrame, city: str):
    # Import TensorFlow/LSTM code only when a forecast is actually requested.
    from src.lstm_forecast import predict_city_lstm
    return predict_city_lstm(df, city)


def evaluate_lstm_city(df: pd.DataFrame, city: str, max_origins: int = 20):
    """Walk-forward evaluation using the saved model; no fitting or retraining.

    Each test target is the next available observation after the 14+ rows in
    the history passed to the existing prediction function.
    """
    city_df = df[df["city"].astype(str) == str(city)].sort_values("date").reset_index(drop=True)
    city_df = city_df.dropna(subset=["pm25", "no2"]).reset_index(drop=True)
    lookback = 14
    if len(city_df) <= lookback + 1:
        raise ValueError("Historique insuffisant : il faut au moins 16 observations pour évaluer le LSTM.")
    first_target = max(lookback, len(city_df) - max_origins)
    rows = []
    for target_idx in range(first_target, len(city_df)):
        history = df[df["city"].astype(str) == str(city)].sort_values("date")
        target_date = city_df.loc[target_idx, "date"]
        history = history[history["date"] < target_date]
        if len(history) < lookback:
            continue
        forecast = lstm_city_prediction(history.copy(), city)
        pred = forecast["next_day_prediction"]
        actual = city_df.loc[target_idx]
        rows.append({
            "date": actual["date"],
            "PM2.5 réel": float(actual["pm25"]),
            "PM2.5 prédit": float(pred["pm25"]),
            "NO2 réel": float(actual["no2"]),
            "NO2 prédit": float(pred["no2"]),
        })
    result = pd.DataFrame(rows)
    if result.empty:
        raise ValueError("Aucune observation de test exploitable n'a été produite.")
    return result


def display_model_status():
    expected = [
        "linear_pm25.joblib", "linear_no2.joblib",
        "logistic_alert.joblib", "logistic_scaler.joblib",
        "logistic_features.joblib", "lstm_multi_city.keras",
        "lstm_multi_city_scaler.joblib", "lstm_multi_city_mapping.joblib",
    ]
    existing = {name: (MODEL_DIR / name).exists() for name in expected}
    missing = [name for name, ok in existing.items() if not ok]
    if missing:
        st.warning("Fichiers manquants : " + ", ".join(missing))
    return existing


# ---------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------
def set_selected_page(page_name: str) -> None:
    st.session_state["selected_page"] = page_name


st.session_state.setdefault("ui_language", "English")

with st.sidebar:
    st.markdown(
        """
        <div class="aq-brand">
          <div class="aq-brand-icon">≋</div>
          <div><div class="aq-brand-name">AirQuality</div><div class="aq-brand-caption">MONITORING SYSTEM</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    language = st.session_state.get("ui_language", "English")
    page_labels = {
        "Français": ["Tableau de bord", "Analyse des données", "Régression linéaire", "Régression logistique", "Prévision LSTM", "Aide à la décision", "Paramètres"],
        "English": ["Dashboard", "Data Analysis", "Linear Regression", "Logistic Regression", "LSTM Forecast", "Decision Support", "Settings"],
    }
    canonical_pages = ["Dashboard", "Data Analysis", "Linear Regression", "Logistic Regression", "LSTM Forecast", "Decision Support", "Settings"]
    if "selected_page" not in st.session_state:
        st.session_state["selected_page"] = "Dashboard"
    st.markdown('<div class="sidebar-nav-caption">MENU PRINCIPAL</div>', unsafe_allow_html=True)
    # Navigation avec une icône dédiée par rubrique, comme dans la référence.
    nav_icons = {
        "Dashboard": "▦",
        "Data Analysis": "◩",
        "Linear Regression": "∿",
        "Logistic Regression": "⛨",
        "LSTM Forecast": "♧",
        "Decision Support": "◎",
        "Settings": "⚙",
    }
    for canonical, label in zip(canonical_pages, page_labels[language]):
        icon = nav_icons.get(canonical, "•")
        marker = "›" if st.session_state["selected_page"] != canonical else "◆"
        st.button(
            f"{icon}   {label}   {marker if marker == '◆' else ''}",
            key=f"nav_{canonical.replace(' ', '_')}",
            use_container_width=True,
            on_click=set_selected_page,
            args=(canonical,),
        )
    page = st.session_state["selected_page"]
    st.markdown("---")
    st.markdown(
        '<div class="small-muted">MODEL POLICY</div>'
        '<div style="font-size:12px;color:#42e5cf;font-weight:700">Saved artifacts · No runtime training</div>',
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------
# Load data once
# ---------------------------------------------------------------------
try:
    df, data_source = get_dataset()
except Exception as exc:
    st.error(f"Impossible de charger les données : {exc}")
    st.info("Vérifie la présence de data/raw/city_day.csv et data/raw/urban_traffic.csv.")
    st.stop()

cities = get_city_list(df)
if not cities:
    st.error("Aucune ville disponible dans le dataset.")
    st.stop()

# Header controls: page search + live notification centre.
page_search = st.session_state.get("header_search", "")
header_left, header_search_col, header_bell_col, header_avatar_col = st.columns([3.0, 2.15, 0.48, 0.42], gap="small")
with header_left:
    st.markdown(
        f'<div class="aq-breadcrumb">Pages&nbsp;&nbsp; / &nbsp;&nbsp;<strong>{page}</strong></div>',
        unsafe_allow_html=True,
    )
with header_search_col:
    page_search = st.text_input(
        "Search pages...",
        key="header_search",
        placeholder="⌕  Search pages, indicators...",
        label_visibility="collapsed",
    )
with header_bell_col:
    with st.popover("🔔", use_container_width=True):
        warning_notifications = st.session_state.get("settings_warning_notifications", True)
        info_notifications = st.session_state.get("settings_info_notifications", True)
        recent_alerts = (
            df.loc[df["alert"].fillna(0).astype(int) == 1]
            .sort_values("date", ascending=False)
            .head(5)
        )
        alert_count = int(df["alert"].fillna(0).astype(int).sum()) if warning_notifications else 0
        st.markdown(
            f'<div class="aq-notification-title">Notifications <span style="color:#f2a65a;">({alert_count})</span></div>'
            '<div class="aq-notification-sub">Latest environmental monitoring updates</div>',
            unsafe_allow_html=True,
        )
        if warning_notifications and not recent_alerts.empty:
            for _, alert_row in recent_alerts.iterrows():
                city_name = str(alert_row.get("city", "Unknown city"))
                alert_date = pd.to_datetime(alert_row.get("date")).strftime("%d %b %Y")
                pm_value = safe_float(alert_row.get("pm25"))
                no2_value = safe_float(alert_row.get("no2"))
                st.markdown(
                    f'<div class="aq-notification-item"><strong><i class="aq-notification-dot"></i>Pollution alert · {city_name}</strong>'
                    f'<span>{alert_date} &nbsp;·&nbsp; PM2.5: {pm_value} µg/m³ &nbsp;·&nbsp; NO₂: {no2_value} µg/m³</span></div>',
                    unsafe_allow_html=True,
                )
        else:
            st.markdown('<div class="aq-notification-empty">No new warning notifications</div>', unsafe_allow_html=True)
        if info_notifications:
            st.caption(f"Dataset loaded · {len(df):,} observations · {data_source}")
with header_avatar_col:
    st.markdown('<div class="aq-avatar" style="margin:5px auto;">AQ</div>', unsafe_allow_html=True)

# Search can jump directly to one of the application's main sections.
if page_search.strip():
    searchable_pages = {
        "dashboard": "Dashboard",
        "data analysis": "Data Analysis",
        "analysis": "Data Analysis",
        "linear regression": "Linear Regression",
        "logistic regression": "Logistic Regression",
        "lstm": "LSTM Forecast",
        "forecast": "LSTM Forecast",
        "decision support": "Decision Support",
        "settings": "Settings",
    }
    match = next((target for term, target in searchable_pages.items() if page_search.strip().lower() in term), None)
    if match and match != page:
        st.session_state["selected_page"] = match
        st.rerun()

# ---------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------
if page == "Dashboard":
    hero(
        "Environmental intelligence dashboard",
        "Surveillance de la qualité de l'air, analyse du trafic et suivi des alertes sanitaires.",
    )
    total_rows = len(df)
    city_count = df["city"].nunique()
    avg_pm = df["pm25"].mean()
    avg_no2 = df["no2"].mean()
    alert_days = int(df["alert"].sum())
    c1, c2, c3, c4 = st.columns(4)
    with c1: metric_card("Observations", f"{total_rows:,}", "Lignes disponibles")
    with c2: metric_card("Cities monitored", str(city_count), "Villes dans le dataset")
    with c3: metric_card("Average PM2.5", safe_float(avg_pm), "µg/m³ · moyenne globale")
    with c4: metric_card("Alert observations", f"{alert_days:,}", "PM2.5 ≥ 60 ou NO2 ≥ 80")
    st.markdown("")
    left, right = st.columns([1.5, 1])
    with left:
        st.markdown("### Évolution des polluants")
        trend = df.groupby("date", as_index=False)[["pm25", "no2"]].mean().sort_values("date")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=trend["date"], y=trend["pm25"], name="PM2.5", mode="lines", line=dict(width=2, color="#42e5cf")))
        fig.add_trace(go.Scatter(x=trend["date"], y=trend["no2"], name="NO2", mode="lines", line=dict(width=2, color="#65a9ff")))
        st.plotly_chart(chart_layout(fig, 380), use_container_width=True, config={"displayModeBar": False})
    with right:
        st.markdown("### Répartition des alertes")
        counts = df["alert"].value_counts().reindex([0, 1], fill_value=0)
        fig = go.Figure(go.Pie(
            labels=["Normal", "Alert"],
            values=counts.values,
            hole=.68,
            marker=dict(colors=["#2b5068", "#e36b78"]),
            textinfo="percent",
        ))
        fig.update_layout(showlegend=True, annotations=[dict(text=f"{alert_days:,}<br>alerts", x=.5, y=.5, font_size=17, showarrow=False, font_color="#f2f7fb")])
        st.plotly_chart(chart_layout(fig, 380), use_container_width=True, config={"displayModeBar": False})
    st.markdown("### Villes avec le plus d'observations en alerte")
    by_city = df.groupby("city", as_index=False).agg(alert_days=("alert", "sum"), pm25_mean=("pm25", "mean")).sort_values("alert_days", ascending=False).head(12)
    fig = px.bar(by_city, x="city", y="alert_days", color="alert_days", color_continuous_scale=["#24516b", "#42e5cf"])
    st.plotly_chart(chart_layout(fig, 330), use_container_width=True, config={"displayModeBar": False})
    st.caption(f"Source : {data_source}. Les valeurs de trafic sont des moyennes par jour de semaine issues du dataset trafic.")

# ---------------------------------------------------------------------
# Data Analysis
# ---------------------------------------------------------------------
elif page == "Data Analysis":
    hero("Data analysis", "Explore les mesures de pollution, les tendances temporelles et les différences entre villes.", "DATA EXPLORATION")
    selected_city = st.selectbox("Choisir une ville", ["All cities"] + cities)
    view = df if selected_city == "All cities" else df[df["city"] == selected_city]
    a, b, c, d = st.columns(4)
    with a: metric_card("Rows", f"{len(view):,}")
    with b: metric_card("PM2.5 mean", safe_float(view["pm25"].mean()), "µg/m³")
    with c: metric_card("NO2 mean", safe_float(view["no2"].mean()), "µg/m³")
    with d: metric_card("Alert rate", f"{view['alert'].mean()*100:.1f}%", "Observations en alerte")
    st.markdown("### Distribution des polluants")
    pollutant = st.selectbox("Polluant", ["pm25", "no2", "pm10", "co", "so2", "o3"], index=0)
    if pollutant in view.columns:
        fig = px.histogram(view, x=pollutant, nbins=45, marginal="box", color_discrete_sequence=["#42e5cf"])
        st.plotly_chart(chart_layout(fig, 370), use_container_width=True, config={"displayModeBar": False})
    else:
        st.info(f"La colonne {pollutant} n'est pas disponible.")
    st.markdown("### Corrélation trafic / pollution")
    if "traffic_volume" in view.columns:
        sample = view.sample(min(2500, len(view)), random_state=7)
        fig = px.scatter(sample, x="traffic_volume", y="pm25", opacity=.45, color_discrete_sequence=["#42e5cf"])
        fig.update_layout(title="Traffic volume vs PM2.5", xaxis_title="Traffic volume", yaxis_title="PM2.5")
        st.plotly_chart(chart_layout(fig, 370), use_container_width=True, config={"displayModeBar": False})
    report_gallery(
        "Analyses exploratoires · figures du rapport",
        [
            ("eda_correlation.png", "Corrélations pollution / trafic / météo", "Matrice de corrélation des variables du dataset"),
            ("eda_pm25_by_city.png", "Distribution PM2.5 par ville", "Dispersion et seuil d'alerte PM2.5"),
        ],
        columns=2,
    )

# ---------------------------------------------------------------------
# Linear Regression
# ---------------------------------------------------------------------
elif page == "Linear Regression":
    hero("Linear regression", "Prévision des concentrations PM2.5 et NO2 à partir des variables de trafic et de calendrier.", "SUPERVISED LEARNING")
    try:
        model_pm = load_joblib_model("linear_pm25.joblib")
        model_no2 = load_joblib_model("linear_no2.joblib")
        X, y_pm, y_no = prepare_features(df)
        feature_names = list(getattr(model_pm, "feature_names_in_", X.columns))
        X = X.reindex(columns=feature_names)
        valid = X.notna().all(axis=1) & y_pm.notna() & y_no.notna()
        X, y_pm, y_no = X.loc[valid], y_pm.loc[valid], y_no.loc[valid]
        _, X_test, _, ypm_test = train_test_split(X, y_pm, test_size=.2, random_state=42)
        _, X_test_no, _, yno_test = train_test_split(X, y_no, test_size=.2, random_state=42)
        pred_pm = model_pm.predict(X_test)
        pred_no = model_no2.predict(X_test_no)
        pm_r2 = r2_score(ypm_test, pred_pm)
        pm_mae = mean_absolute_error(ypm_test, pred_pm)
        pm_rmse = np.sqrt(mean_squared_error(ypm_test, pred_pm))
        no_r2 = r2_score(yno_test, pred_no)
        no_mae = mean_absolute_error(yno_test, pred_no)
        no_rmse = np.sqrt(mean_squared_error(yno_test, pred_no))
        st.markdown("### Évaluation des modèles sauvegardés")
        cols = st.columns(3)
        with cols[0]: metric_card("PM2.5 · R²", safe_float(pm_r2, 3))
        with cols[1]: metric_card("PM2.5 · MAE", safe_float(pm_mae), "µg/m³")
        with cols[2]: metric_card("PM2.5 · RMSE", safe_float(pm_rmse), "µg/m³")
        cols = st.columns(3)
        with cols[0]: metric_card("NO2 · R²", safe_float(no_r2, 3))
        with cols[1]: metric_card("NO2 · MAE", safe_float(no_mae), "µg/m³")
        with cols[2]: metric_card("NO2 · RMSE", safe_float(no_rmse), "µg/m³")
        st.markdown("### Réel vs prédit")
        left, right = st.columns(2)
        with left:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=ypm_test, y=pred_pm, mode="markers", name="PM2.5", marker=dict(color="#42e5cf", opacity=.55, size=6)))
            low = float(min(ypm_test.min(), pred_pm.min()))
            high = float(max(ypm_test.max(), pred_pm.max()))
            fig.add_trace(go.Scatter(x=[low, high], y=[low, high], mode="lines", name="Ideal", line=dict(color="#f4c66a", dash="dash")))
            fig.update_layout(title="PM2.5 · réel vs prédit", xaxis_title="Valeur réelle", yaxis_title="Valeur prédite")
            st.plotly_chart(chart_layout(fig, 350), use_container_width=True, config={"displayModeBar": False})
        with right:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=yno_test, y=pred_no, mode="markers", name="NO2", marker=dict(color="#65a9ff", opacity=.55, size=6)))
            low = float(min(yno_test.min(), pred_no.min()))
            high = float(max(yno_test.max(), pred_no.max()))
            fig.add_trace(go.Scatter(x=[low, high], y=[low, high], mode="lines", name="Ideal", line=dict(color="#f4c66a", dash="dash")))
            fig.update_layout(title="NO2 · réel vs prédit", xaxis_title="Valeur réelle", yaxis_title="Valeur prédite")
            st.plotly_chart(chart_layout(fig, 350), use_container_width=True, config={"displayModeBar": False})
        # Analyse dynamique du trafic et de son association avec les polluants
        st.markdown("### Pollution vs volume de trafic")
        if "traffic_volume" in df.columns:
            traffic_data = df[["traffic_volume", "pm25", "no2"]].dropna()
            if not traffic_data.empty:
                traffic_sample = traffic_data.sample(
                    n=min(2500, len(traffic_data)), random_state=7
                )
                traffic_left, traffic_right = st.columns(2)

                with traffic_left:
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        x=traffic_sample["traffic_volume"],
                        y=traffic_sample["pm25"],
                        mode="markers",
                        name="PM2.5",
                        marker=dict(color="#36d6c4", opacity=0.48, size=5),
                    ))
                    fig.add_hline(
                        y=PM25_ALERT,
                        line_color="#ff647c",
                        line_width=1.5,
                        annotation_text="Seuil PM2.5",
                        annotation_position="top left",
                    )
                    fig.update_layout(
                        title="PM2.5 vs volume de trafic",
                        xaxis_title="Volume de trafic",
                        yaxis_title="PM2.5 (µg/m³)",
                    )
                    st.plotly_chart(
                        chart_layout(fig, 350), use_container_width=True,
                        config={"displayModeBar": False}
                    )

                with traffic_right:
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        x=traffic_sample["traffic_volume"],
                        y=traffic_sample["no2"],
                        mode="markers",
                        name="NO2",
                        marker=dict(color="#69a8ff", opacity=0.48, size=5),
                    ))
                    fig.add_hline(
                        y=NO2_ALERT,
                        line_color="#f4a261",
                        line_width=1.5,
                        annotation_text="Seuil NO2",
                        annotation_position="top left",
                    )
                    fig.update_layout(
                        title="NO2 vs volume de trafic",
                        xaxis_title="Volume de trafic",
                        yaxis_title="NO2 (µg/m³)",
                    )
                    st.plotly_chart(
                        chart_layout(fig, 350), use_container_width=True,
                        config={"displayModeBar": False}
                    )
            else:
                st.info("Aucune donnée disponible pour comparer le trafic et les polluants.")
        else:
            st.info("La colonne traffic_volume n'est pas disponible dans le dataset.")

        st.markdown("### Simulation de prédiction")
        defaults = X.median(numeric_only=True)
        with st.form("linear_prediction_form"):
            c1, c2, c3 = st.columns(3)
            with c1:
                traffic = st.number_input("Traffic volume", min_value=0.0, value=float(defaults.get("traffic_volume", 0)), step=100.0)
            with c2:
                weekend = st.selectbox("Week-end ?", [0, 1], format_func=lambda x: "Oui" if x else "Non")
            with c3:
                month = st.slider("Mois", 1, 12, int(defaults.get("month", 6)))
            input_values = {}
            for feature in feature_names:
                if feature == "traffic_volume": input_values[feature] = traffic
                elif feature == "is_weekend": input_values[feature] = weekend
                elif feature == "month": input_values[feature] = month
                else: input_values[feature] = float(defaults.get(feature, 0))
            submitted = st.form_submit_button("Calculer les prédictions")
        if submitted:
            input_df = pd.DataFrame([input_values], columns=feature_names)
            pm_value = float(model_pm.predict(input_df)[0])
            no_value = float(model_no2.predict(input_df)[0])
            p1, p2 = st.columns(2)
            with p1: metric_card("PM2.5 prédit", f"{max(0, pm_value):.2f}", "µg/m³")
            with p2: metric_card("NO2 prédit", f"{max(0, no_value):.2f}", "µg/m³")
        st.caption(f"Variables utilisées : {', '.join(feature_names)}. Les scores sont calculés sur un split de test reproductible (80/20, random_state=42).")
    except Exception as exc:
        st.error(f"Erreur dans la page Linear Regression : {exc}")
        st.info("Vérifie les deux fichiers linear_*.joblib et la cohérence des colonnes du dataset.")

# ---------------------------------------------------------------------
# Logistic Regression
# ---------------------------------------------------------------------
elif page == "Logistic Regression":
    hero("Logistic regression", "Détection d'un risque de pic de pollution à partir du trafic, du calendrier et des mesures de la veille.", "HEALTH ALERT CLASSIFICATION")
    try:
        (model, scaler, features, X, y, X_test, y_test,
         probabilities, predictions, metrics) = logistic_evaluation(df)
        c1, c2, c3 = st.columns(3)
        with c1: metric_card("Accuracy", f"{metrics['accuracy']*100:.1f}%")
        with c2: metric_card("F1-score", f"{metrics['f1']:.3f}")
        with c3: metric_card("ROC-AUC", f"{metrics['roc_auc']:.3f}")
        st.markdown("### Performance de classification")
        left, right = st.columns(2)
        cm = confusion_matrix(y_test, predictions, labels=[0, 1])
        with left:
            fig = go.Figure(go.Heatmap(
                z=cm, x=["Prédit normal", "Prédit alerte"], y=["Réel normal", "Réel alerte"],
                text=cm, texttemplate="%{text}", colorscale=[[0, "#10273b"], [1, "#42e5cf"]],
                showscale=False,
            ))
            fig.update_layout(title="Matrice de confusion")
            st.plotly_chart(chart_layout(fig, 340), use_container_width=True, config={"displayModeBar": False})
        with right:
            fpr, tpr, _ = roc_curve(y_test, probabilities)
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"ROC · AUC {metrics['roc_auc']:.3f}", line=dict(color="#42e5cf", width=3)))
            fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Aléatoire", line=dict(color="#8fa6ba", dash="dash")))
            fig.update_layout(title="Courbe ROC", xaxis_title="False positive rate", yaxis_title="True positive rate")
            st.plotly_chart(chart_layout(fig, 340), use_container_width=True, config={"displayModeBar": False})
        st.markdown("### Estimation du risque par ville")
        selected_city = st.selectbox("Ville à analyser", cities, key="logistic_city")
        try:
            probability = city_logistic_probability(df, selected_city)
            risk = "Risque élevé" if probability >= .6 else ("Vigilance" if probability >= .4 else "Risque faible")
            p1, p2 = st.columns(2)
            with p1: metric_card("Probabilité estimée", f"{probability*100:.1f}%", selected_city)
            with p2: metric_card("Niveau de risque", risk, "Seuils indicatifs du projet")
            st.progress(float(np.clip(probability, 0, 1)))
            st.caption("Estimation calculée à partir des dernières observations disponibles et des mesures de la veille. Ce score est un indicateur du modèle, pas un diagnostic sanitaire.")
        except Exception as exc:
            st.warning(f"Impossible de calculer le risque pour {selected_city} : {exc}")
        st.markdown("### Variables utilisées")
        st.write(", ".join(features))
        report_gallery(
            "Analyse complémentaire · figure du rapport",
            [
                ("logistic_coefficients.png", "Coefficients logistiques", "Poids associés aux variables du modèle"),
            ],
            columns=1,
        )
    except Exception as exc:
        st.error(f"Erreur dans la page Logistic Regression : {exc}")
        st.info("Vérifie logistic_alert.joblib, logistic_scaler.joblib, logistic_features.joblib et les données d'entraînement.")

# ---------------------------------------------------------------------
# LSTM Forecast
# ---------------------------------------------------------------------
elif page == "LSTM Forecast":
    st.markdown(
        """
        <div class="lstm-intro-card">
          <div class="lstm-intro-kicker">TIME SERIES · DEEP LEARNING</div>
          <div class="lstm-intro-title">LSTM Forecast</div>
          <div class="lstm-intro-copy">Prévision multi-villes du PM2.5 et du NO2 pour le jour suivant, à partir des 14 dernières observations disponibles.</div>
          <div class="lstm-status-pill">● &nbsp; Modèle sauvegardé · prêt à prédire</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="lstm-control-card">'
        '<div class="lstm-section-label">Paramètres de prévision</div>'
        '<div class="lstm-section-help">Sélectionne une ville pour lancer une prévision avec le modèle LSTM sauvegardé.</div>',
        unsafe_allow_html=True,
    )
    selected_city = st.selectbox("Sélectionner une ville", cities, key="lstm_city", label_visibility="visible")
    if st.button("↗  Lancer la prévision", type="primary", use_container_width=False):
        with st.spinner(f"Chargement du LSTM et calcul pour {selected_city}..."):
            try:
                result = lstm_city_prediction(df, selected_city)
                st.session_state["lstm_result"] = result
                st.session_state["lstm_city_result"] = selected_city
            except Exception as exc:
                st.session_state.pop("lstm_result", None)
                st.error(f"Impossible de calculer la prévision : {exc}")
                st.info("Vérifie les trois fichiers lstm_multi_city et la compatibilité TensorFlow/Keras.")
    st.markdown("</div>", unsafe_allow_html=True)
    result = st.session_state.get("lstm_result")
    if not result or st.session_state.get("lstm_city_result") != selected_city:
        st.markdown(
            '<div class="lstm-result-ready"><strong>✦ &nbsp; Prêt pour la prévision</strong><br>'
            '<span>Choisis une ville puis clique sur « Lancer la prévision » pour calculer les valeurs du jour suivant.</span></div>',
            unsafe_allow_html=True,
        )
    if result and st.session_state.get("lstm_city_result") == selected_city:
        pred = result["next_day_prediction"]
        p1, p2 = st.columns(2)
        with p1: metric_card("PM2.5 · J+1", f"{pred['pm25']:.2f}", "µg/m³")
        with p2: metric_card("NO2 · J+1", f"{pred['no2']:.2f}", "µg/m³")
        st.markdown("### Interprétation des seuils")
        q1, q2 = st.columns(2)
        with q1:
            if pred["pm25"] >= PM25_ALERT:
                st.warning(f"PM2.5 prévu au-dessus du seuil du projet ({PM25_ALERT:.0f} µg/m³).")
            else:
                st.success(f"PM2.5 prévu sous le seuil du projet ({PM25_ALERT:.0f} µg/m³).")
        with q2:
            if pred["no2"] >= NO2_ALERT:
                st.warning(f"NO2 prévu au-dessus du seuil du projet ({NO2_ALERT:.0f} µg/m³).")
            else:
                st.success(f"NO2 prévu sous le seuil du projet ({NO2_ALERT:.0f} µg/m³).")
        city_history = df[df["city"].astype(str) == selected_city].sort_values("date").tail(30)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=city_history["date"], y=city_history["pm25"], mode="lines+markers", name="PM2.5 historique", line=dict(color="#42e5cf")))
        fig.add_trace(go.Scatter(x=city_history["date"], y=city_history["no2"], mode="lines+markers", name="NO2 historique", line=dict(color="#65a9ff")))
        st.plotly_chart(chart_layout(fig, 360), use_container_width=True, config={"displayModeBar": False})
        st.caption("J+1 désigne la prochaine observation disponible prédite à partir des 14 dernières lignes disponibles pour la ville.")

        st.markdown("### Évaluation du modèle · test chronologique")
        st.markdown(
            '<div class="info-panel"><b>Backtesting glissant</b><div class="small-muted">Le modèle sauvegardé prédit les dernières observations une par une, en utilisant uniquement l’historique antérieur à chaque date. Aucun réentraînement n’est effectué.</div></div>',
            unsafe_allow_html=True,
        )
        if st.button("Évaluer la précision du LSTM", key="run_lstm_eval"):
            with st.spinner("Évaluation chronologique en cours…"):
                try:
                    evaluation = evaluate_lstm_city(df, selected_city, max_origins=20)
                    st.session_state["lstm_evaluation"] = evaluation
                    st.session_state["lstm_eval_city"] = selected_city
                except Exception as exc:
                    st.session_state.pop("lstm_evaluation", None)
                    st.error(f"Évaluation impossible : {exc}")
        evaluation = st.session_state.get("lstm_evaluation")
        if evaluation is not None and st.session_state.get("lstm_eval_city") == selected_city:
            pm_mae = mean_absolute_error(evaluation["PM2.5 réel"], evaluation["PM2.5 prédit"])
            pm_rmse = np.sqrt(mean_squared_error(evaluation["PM2.5 réel"], evaluation["PM2.5 prédit"]))
            no_mae = mean_absolute_error(evaluation["NO2 réel"], evaluation["NO2 prédit"])
            no_rmse = np.sqrt(mean_squared_error(evaluation["NO2 réel"], evaluation["NO2 prédit"]))
            st.caption(f"Échantillon de test : {len(evaluation)} observations chronologiques pour {selected_city}.")
            m1, m2, m3, m4 = st.columns(4)
            with m1: metric_card("PM2.5 · MAE", safe_float(pm_mae), "µg/m³")
            with m2: metric_card("PM2.5 · RMSE", safe_float(pm_rmse), "µg/m³")
            with m3: metric_card("NO2 · MAE", safe_float(no_mae), "µg/m³")
            with m4: metric_card("NO2 · RMSE", safe_float(no_rmse), "µg/m³")
            left_eval, right_eval = st.columns(2)
            with left_eval:
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=evaluation["date"], y=evaluation["PM2.5 réel"], name="Réel", mode="lines+markers", line=dict(color="#42e5cf", width=2)))
                fig.add_trace(go.Scatter(x=evaluation["date"], y=evaluation["PM2.5 prédit"], name="Prédit", mode="lines+markers", line=dict(color="#f4c66a", width=2, dash="dot")))
                fig.update_layout(title="PM2.5 · réel vs prédit", xaxis_title="Date", yaxis_title="µg/m³")
                st.plotly_chart(chart_layout(fig, 330), use_container_width=True, config={"displayModeBar": False})
            with right_eval:
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=evaluation["date"], y=evaluation["NO2 réel"], name="Réel", mode="lines+markers", line=dict(color="#65a9ff", width=2)))
                fig.add_trace(go.Scatter(x=evaluation["date"], y=evaluation["NO2 prédit"], name="Prédit", mode="lines+markers", line=dict(color="#f4c66a", width=2, dash="dot")))
                fig.update_layout(title="NO2 · réel vs prédit", xaxis_title="Date", yaxis_title="µg/m³")
                st.plotly_chart(chart_layout(fig, 330), use_container_width=True, config={"displayModeBar": False})
            st.caption("MAE et RMSE plus faibles indiquent des prévisions plus proches des valeurs réelles. Les résultats concernent cette ville et ces observations de test, pas toutes les villes.")
    else:
        st.markdown(
            '<div class="info-panel"><b>Prêt pour la prévision</b><div class="small-muted">Choisis une ville puis clique sur « Lancer la prévision » pour calculer les valeurs du jour suivant.</div></div>',
            unsafe_allow_html=True,
        )
    report_gallery(
        "Dynamique d'apprentissage",
        [
            ("lstm_delhi_loss.png", "Apprentissage · Delhi", "Évolution de l'erreur pendant l'entraînement du modèle pour Delhi"),
            ("lstm_multi_city_loss.png", "Apprentissage · multi-villes", "Évolution de l'erreur du modèle entraîné sur plusieurs villes"),
        ],
        columns=2,
    )

# ---------------------------------------------------------------------
# Decision Support
# ---------------------------------------------------------------------
elif page == "Decision Support":
    hero("Decision support", "Synthèse des prévisions et proposition de mesures de réduction du risque de pollution.", "ENVIRONMENTAL ACTION")
    selected_city = st.selectbox("Ville concernée", cities, key="decision_city")
    if st.button("Générer le plan de restriction", type="primary"):
        with st.spinner("Calcul des prévisions et construction du plan..."):
            try:
                lstm_result = lstm_city_prediction(df, selected_city)
                city_probability = city_logistic_probability(df, selected_city)
                logistic_result = {"proba": np.asarray([city_probability], dtype=float)}
                plan = build_restriction_plan(df, lstm_result, logistic_result)
                st.session_state["decision_plan"] = plan
                st.session_state["decision_lstm"] = lstm_result
                st.session_state["decision_probability"] = city_probability
            except Exception as exc:
                st.error(f"Impossible de générer le plan : {exc}")
    plan = st.session_state.get("decision_plan")
    if plan is not None and not plan.empty and plan.iloc[0]["city"] == selected_city:
        row = plan.iloc[0]
        c1, c2, c3 = st.columns(3)
        with c1: metric_card("PM2.5 prévu J+1", f"{row['pm25_pred_j1']:.2f}", "µg/m³")
        with c2: metric_card("NO2 prévu J+1", f"{row['no2_pred_j1']:.2f}", "µg/m³")
        with c3: metric_card("Indicateur de risque", f"{row['alert_proba']*100:.1f}%", "Indice combiné indicatif")
        st.markdown("### Mesure recommandée")
        st.warning(str(row["mesure_recommandee"]))
        st.dataframe(plan, use_container_width=True, hide_index=True)
        csv = plan.to_csv(index=False).encode("utf-8")
        st.download_button("Télécharger le plan CSV", csv, file_name="plan_restriction.csv", mime="text/csv")
        st.caption("L'indicateur combiné est une heuristique du module decision_support, pas une probabilité statistique calibrée.")
    else:
        st.markdown(
            '<div class="info-panel"><b>Plan non généré</b><div class="small-muted">Sélectionne une ville puis lance la génération pour combiner les sorties LSTM et Logistic Regression.</div></div>',
            unsafe_allow_html=True,
        )
    st.markdown("### Historique récent des alertes par ville")
    recent = (
        df.sort_values("date").groupby("city").tail(30).groupby("city")
        .agg(jours_alerte=("alert", "sum"), pm25_moyen=("pm25", "mean"))
        .reset_index().sort_values("jours_alerte", ascending=False).head(15)
    )
    fig = px.bar(recent, x="city", y="jours_alerte", color="jours_alerte", color_continuous_scale=["#244b65", "#e36b78"])
    st.plotly_chart(chart_layout(fig, 350), use_container_width=True, config={"displayModeBar": False})

# ---------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------
elif page == "Settings":
    hero("Settings", "Surveillance environnementale & qualité de l'air.", "ENVIRONMENTAL INTELLIGENCE")

    st.markdown(
        """
        <div class="settings-banner">
          <div>
            <div style="color:#35dcca;font-size:8px;font-weight:800;letter-spacing:1.5px;">WORKSPACE CONTROL CENTER</div>
            <div class="settings-banner-title">Settings & Preferences</div>
            <div class="settings-banner-sub">Personalize your workspace and manage your environmental monitoring dashboard.</div>
          </div>
          <div class="settings-status">● Preferences active</div>
        </div>
        <div class="info-panel" style="padding:12px 15px !important;margin-bottom:16px !important;">
          <div style="display:flex;align-items:center;gap:10px;">
            <div class="settings-icon">AQ</div>
            <div style="flex:1;">
              <div style="color:#7890a6;font-size:8px;letter-spacing:1px;font-weight:800;">WORKSPACE PROFILE</div>
              <div style="color:#eaf2f8;font-size:11px;font-weight:800;">Air Quality Project</div>
              <div style="color:#7890a6;font-size:8px;">Environmental Intelligence · Data Mining Project 12</div>
            </div>
            <div class="settings-status">◉ Local workspace</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### Personalization")
    st.caption("Configure your dashboard experience.")
    left, right = st.columns(2, gap="medium")
    with left:
        with st.container(border=True):
            st.markdown('<div class="settings-card-head"><div class="settings-icon">◎</div><div><div class="settings-card-title">General Preferences</div><div class="settings-card-sub">Language and measurement configuration</div></div></div>', unsafe_allow_html=True)
            st.selectbox("Interface Language", ["English", "Français"], key="ui_language")
            st.caption("Choose your preferred navigation language.")
            st.selectbox("Pollution Measurement Unit", ["Micrograms per cubic meter (µg/m³)", "Milligrams per cubic meter (mg/m³)"], key="settings_unit")
            st.caption("Unit displayed in pollution indicators and forecasts.")

    with right:
        with st.container(border=True):
            st.markdown('<div class="settings-card-head"><div class="settings-icon">◉</div><div><div class="settings-card-title">Appearance</div><div class="settings-card-sub">Display and visual preferences</div></div></div>', unsafe_allow_html=True)
            compact = st.toggle("Compact Mode", value=st.session_state.get("settings_compact", False), key="settings_compact")
            st.caption("Reduce spacing between dashboard elements.")
            if compact:
                st.markdown('<style>.block-container{padding-top:.75rem!important}.metric-card{min-height:94px!important;padding:12px 14px!important}.info-panel{padding:12px!important}.aq-brand{padding-bottom:14px!important}</style>', unsafe_allow_html=True)
            st.markdown('<div class="info-panel" style="padding:9px !important;margin:8px 0 0 !important;"><div style="font-size:8px;color:#7e94a9;margin-bottom:7px;">◈ AirQuality Dashboard <span style="float:right;color:#38d6a6;">●</span></div><div style="height:5px;width:45%;background:#334b60;border-radius:5px;margin-bottom:7px;"></div><div style="display:grid;grid-template-columns:repeat(3,1fr);gap:5px;"><div style="height:22px;background:#172d42;border:1px solid #294258;border-radius:3px;"></div><div style="height:22px;background:#172d42;border:1px solid #294258;border-radius:3px;"></div><div style="height:22px;background:#172d42;border:1px solid #294258;border-radius:3px;"></div></div><div style="height:17px;background:#14283b;border-radius:3px;margin-top:5px;"></div></div><div style="font-size:8px;color:#6f879c;margin-top:5px;">● Dark premium interface preview</div>', unsafe_allow_html=True)

    lower_left, lower_right = st.columns(2, gap="medium")
    with lower_left:
        with st.container(border=True):
            st.markdown('<div class="settings-card-head"><div class="settings-icon" style="background:rgba(242,166,90,.13);color:#f2a65a;">♧</div><div><div class="settings-card-title">Notification Preferences</div><div class="settings-card-sub">Manage the types of notifications displayed</div></div></div>', unsafe_allow_html=True)
            st.toggle("Warning Notifications", value=st.session_state.get("settings_warning_notifications", True), key="settings_warning_notifications")
            st.caption("Pollution warnings and alert indicators.")
            st.toggle("Information Notifications", value=st.session_state.get("settings_info_notifications", True), key="settings_info_notifications")
            st.caption("Dataset and model information.")
            st.markdown('<div class="settings-note">ⓘ Notification preferences are stored for this session.</div>', unsafe_allow_html=True)

    with lower_right:
        with st.container(border=True):
            st.markdown('<div class="settings-card-head"><div class="settings-icon">▤</div><div><div class="settings-card-title">Dataset Information</div><div class="settings-card-sub">Current project data overview</div></div></div>', unsafe_allow_html=True)
            info_rows = [
                ("Dataset name", "Air Quality + Traffic"),
                ("Total records", f"{len(df):,}"),
                ("Number of cities", f"{df['city'].nunique():,}"),
                ("Data format", "CSV files"),
                ("Project category", "Data Mining"),
                ("Last observation", df["date"].max().strftime("%d/%m/%Y")),
            ]
            for label, value in info_rows:
                st.markdown(f'<div class="settings-row"><span>{label}</span><b>{value}</b></div>', unsafe_allow_html=True)
            st.caption("Dataset information from the current project configuration.")

    st.markdown('<div class="info-panel" style="padding:10px 14px !important;margin-top:12px !important;"><span style="color:#42d6a8;font-size:9px;font-weight:700;">✓ All changes are saved</span><span style="color:#71889e;font-size:8px;display:block;margin-top:3px;">Your preferences are stored in the current Streamlit session.</span></div>', unsafe_allow_html=True)
    st.caption("Settings affect the dashboard interface only. They do not modify the original dataset or retrain machine learning models.")

    with st.expander("Project configuration & model files", expanded=False):
        st.caption(f"Dataset source: {data_source}")
        st.caption(f"Models directory: {MODEL_DIR}")
        status = display_model_status()
        st.dataframe(pd.DataFrame([{"File": name, "Status": "Available" if ok else "Missing"} for name, ok in status.items()]), use_container_width=True, hide_index=True)

    if st.button("Reset Preferences"):
        for key in ["ui_language", "settings_unit", "settings_compact", "settings_warning_notifications", "settings_info_notifications"]:
            st.session_state.pop(key, None)
        st.rerun()

st.markdown(
    """
    <div class="aq-footer"><span>© 2026 AirQuality Monitor</span><span>Data Mining Project · Project 12</span></div>
    """,
    unsafe_allow_html=True,
)
