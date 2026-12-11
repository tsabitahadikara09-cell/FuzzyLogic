import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from modules import fuzzy_logic as fuzzy_logic_backend

from modules.fuzzy_logic import (
    run_fuzzy_inference,
    plot_input_membership,
    plot_output_membership,
    plot_rule_inference,
)
from modules.fuzzy_clustering import (
    load_heart_disease_data,
    run_clustering,
)

from modules.genetic_algorithm import run_genetic_algorithm

# ============================================================
# PAGE CONFIGURATION
# ============================================================
st.set_page_config(
    page_title="Dasar Sistem Cerdas",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# GLOBAL COLORS
# ============================================================
NAVY = "#071D2B"
NAVY_2 = "#092638"
PANEL = "#0B2A3B"
PANEL_2 = "#103448"
TEAL = "#00B89C"
TEAL_LIGHT = "#42DCC6"
TEXT = "#F2F7FA"
MUTED = "#AFC4CF"
BORDER = "#24566A"

plt.rcParams.update({
    "figure.facecolor": PANEL,
    "axes.facecolor": PANEL_2,
    "axes.edgecolor": "#527487",
    "axes.labelcolor": TEXT,
    "axes.titlecolor": TEXT,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "text.color": TEXT,
    "grid.color": "#36586A",
    "grid.alpha": 0.35,
    "legend.facecolor": NAVY_2,
    "legend.edgecolor": BORDER,
    "savefig.facecolor": PANEL,
})

# ============================================================
# GLOBAL UI STYLE
# ============================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"], [data-testid="stAppViewContainer"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    .stApp, [data-testid="stAppViewContainer"] {
        background: linear-gradient(135deg, #061724 0%, #082334 55%, #092B3B 100%);
        color: #F2F7FA;
    }

    [data-testid="stHeader"] {
        background: rgba(6, 23, 36, 0.96);
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #061A29 0%, #082B3D 100%);
        border-right: 1px solid #24566A;
    }

    [data-testid="stSidebar"] > div:first-child {
        padding-top: 2rem;
    }

    [data-testid="stSidebar"] hr {
        border-color: #24566A;
        margin: 1.2rem 0;
    }

    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: #DDEAF0;
    }

    .brand-title {
        color: #FFFFFF;
        font-size: 1.55rem;
        font-weight: 800;
        line-height: 1.12;
        text-align: center;
        letter-spacing: -0.5px;
    }

    .brand-sub {
        color: #B6CBD5;
        font-size: 0.84rem;
        text-align: center;
        margin-top: 1.1rem;
        line-height: 1.5;
    }

    .student-line {
        color: #D7E5EB;
        font-size: 0.82rem;
        margin: 1.1rem 0 1.25rem;
        text-align: center;
    }

    /* Sidebar navigation */
    [data-testid="stSidebar"] [data-testid="stRadio"] > div {
        gap: 0.65rem;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        background: #0B3044;
        border: 1px solid #24566A;
        border-radius: 11px;
        padding: 0.72rem 0.85rem;
        margin: 0;
        transition: 0.15s ease;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
        background: linear-gradient(90deg, #00A98F, #078E89);
        border-color: #22D2B8;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] label p {
        color: #F3FAFC !important;
        font-weight: 700;
        margin: 0;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] input {
        accent-color: #00D0B0;
    }

    .hero {
        padding: 0.1rem 0 0.45rem;
    }

    .hero h1 {
        color: #F5FAFC;
        font-size: clamp(1.8rem, 2.6vw, 2.45rem);
        font-weight: 800;
        letter-spacing: -0.8px;
        line-height: 1.12;
        margin: 0;
    }

    .hero p {
        color: #B7CBD5;
        font-size: 1.02rem;
        margin: 0.35rem 0 0;
    }

    .section-title {
        color: #F2F8FA;
        font-size: 1.08rem;
        font-weight: 800;
        margin: 0.15rem 0 0.75rem;
    }

    .panel-title {
        color: #F1F8FA;
        font-size: 0.98rem;
        font-weight: 750;
        padding-bottom: 0.55rem;
        margin-bottom: 0.6rem;
        border-bottom: 1px solid #244B5D;
    }

    .panel-title span {
        color: #42DCC6;
        margin-right: 0.45rem;
    }

    .teal-heading {
        color: #42DCC6;
        font-size: 1rem;
        font-weight: 800;
        margin: 0 0 0.6rem;
    }

    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(9, 39, 56, 0.88);
        border: 1px solid #24566A;
        border-radius: 15px;
        padding: 0.7rem 0.8rem;
        box-shadow: 0 7px 22px rgba(0, 0, 0, 0.13);
    }

    div[data-testid="stTabs"] [data-baseweb="tab-list"] {
        background: transparent;
        border-bottom: 1px solid #24566A;
        gap: 1.1rem;
    }

    div[data-testid="stTabs"] button {
        color: #B8CDD6;
        font-weight: 650;
        font-size: 0.9rem;
    }

    div[data-testid="stTabs"] button[aria-selected="true"] {
        color: #42DCC6;
        border-bottom: 3px solid #00B89C;
    }

    .stButton > button {
        background: #0D3044;
        border: 1px solid #32677C;
        color: #F1F8FA;
        border-radius: 10px;
        min-height: 42px;
        font-weight: 700;
    }

    .stButton > button:hover {
        border-color: #42DCC6;
        color: #FFFFFF;
    }

    .stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #00A98F, #078D8A);
        border: 1px solid #20CDB4;
        color: #FFFFFF;
    }

    div[data-testid="stNumberInput"] input,
    div[data-testid="stSelectbox"] div[data-baseweb="select"] > div {
        background: #0C3043;
        color: #F2F8FA;
        border-color: #32677C;
        border-radius: 9px;
    }

    div[data-testid="stNumberInput"] button {
        background: #123B50;
        color: #E8FAFC;
        border-color: #32677C;
    }

    label, [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li, .stCaption {
        color: #D6E5EB;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid #2C5D70;
        border-radius: 10px;
        overflow: hidden;
    }

    [data-testid="stMetric"] {
        background: #0D3043;
        border: 1px solid #2B5B6F;
        border-radius: 12px;
        padding: 0.75rem;
    }

    [data-testid="stMetricLabel"] {
        color: #B7CCD5;
    }

    [data-testid="stMetricValue"] {
        color: #42DCC6;
    }

    [data-testid="stAlert"] {
        background: #0D3043;
        border: 1px solid #2B6472;
        color: #F1F8FA;
    }

    .result-header {
        background: linear-gradient(90deg, #0D5960, #123B56);
        color: #F4FFFF;
        padding: 0.7rem 0.85rem;
        border: 1px solid #247A7A;
        border-radius: 10px;
        font-weight: 750;
        margin-bottom: 0.55rem;
    }

    .result-value {
        background: linear-gradient(145deg, #123F4A, #104B50);
        border: 1px solid #267B78;
        border-radius: 12px;
        padding: 1.1rem 0.65rem;
        text-align: center;
        margin-bottom: 0.65rem;
    }

    .result-number {
        color: #5CE5D0;
        font-size: 2.3rem;
        font-weight: 800;
        line-height: 1.1;
    }

    .result-caption {
        color: #C2DCE1;
        font-size: 0.84rem;
        margin-top: 0.25rem;
    }

    .info-row {
        background: #102F43;
        border: 1px solid #234F63;
        border-radius: 9px;
        padding: 0.65rem 0.75rem;
        margin: 0.45rem 0;
        color: #DDEBF0;
        font-size: 0.86rem;
        overflow-wrap: anywhere;
    }

    .rule-summary {
        background: linear-gradient(145deg, #103B46, #102C40);
        border: 1px solid #28636B;
        border-radius: 12px;
        padding: 0.9rem;
        min-height: 175px;
        color: #EAF6F7;
    }

    .rule-chip {
        display: inline-block;
        background: #0D9488;
        color: #FFFFFF;
        border-radius: 7px;
        padding: 4px 10px;
        font-weight: 800;
        margin-bottom: 8px;
    }

    .alpha-chip {
        display: inline-block;
        background: #0B2638;
        border: 1px solid #327B7D;
        border-radius: 7px;
        color: #DDFBFA;
        font-weight: 800;
        padding: 5px 9px;
        margin-top: 8px;
    }

    .settings-card {
        background: rgba(9, 43, 60, 0.92);
        border: 1px solid #2C7180;
        border-radius: 15px;
        padding: 0.9rem 1rem 0.75rem;
        margin: 0.55rem 0 0.9rem;
    }

    .settings-title {
        color: #42DCC6;
        font-weight: 800;
        font-size: 1.05rem;
        margin-bottom: 0.45rem;
    }

    .small-muted {
        color: #9FB9C5;
        font-size: 0.8rem;
    }

    /* Sidebar navigation buttons: no native radio controls */
    [data-testid="stSidebar"] .stButton > button {
        min-height: 48px;
        justify-content: flex-start;
        text-align: left;
        padding: 0.72rem 0.9rem;
        border-radius: 11px;
        font-size: 0.94rem;
        font-weight: 750;
        letter-spacing: 0.1px;
    }
    [data-testid="stSidebar"] .stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #00A98F, #078D8A) !important;
        border: 1px solid #27D5BC !important;
        color: #FFFFFF !important;
        box-shadow: 0 4px 12px rgba(0, 184, 156, 0.15);
    }
    [data-testid="stSidebar"] .stButton > button:not([kind="primary"]),
    [data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] {
        background: #0B3044 !important;
        border: 1px solid #24566A !important;
        color: #EAF6F7 !important;
    }
    [data-testid="stSidebar"] [data-testid="stBaseButton-primary"] {
        background: linear-gradient(90deg, #00A98F, #078D8A) !important;
        border: 1px solid #27D5BC !important;
        color: #FFFFFF !important;
    }
    [data-testid="stSidebar"] [data-testid="stBaseButton-primary"] p,
    [data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] p {
        color: #FFFFFF !important;
    }

    /* Data tables: force dark cells and high-contrast text */
    [data-testid="stDataFrame"] {
        background: #0B2A3B !important;
        border: 1px solid #32677C !important;
        border-radius: 10px !important;
    }
    [data-testid="stDataFrame"] iframe {
        color-scheme: dark !important;
    }
    [data-testid="stDataFrame"] *,
    [data-testid="stTable"] *,
    .stDataFrame, .stTable {
        color: #EAF6F7 !important;
    }
    [data-testid="stTable"] table {
        background: #0B2A3B !important;
        color: #EAF6F7 !important;
        border-color: #32677C !important;
    }
    [data-testid="stTable"] th {
        background: #123B50 !important;
        color: #FFFFFF !important;
        border-color: #32677C !important;
    }
    [data-testid="stTable"] td {
        background: #0B2A3B !important;
        color: #EAF6F7 !important;
        border-color: #24566A !important;
    }

    /* Download and regular buttons */
    [data-testid="stDownloadButton"] > button {
        background: linear-gradient(90deg, #00A98F, #078D8A) !important;
        color: #FFFFFF !important;
        border: 1px solid #27D5BC !important;
        border-radius: 9px !important;
        font-weight: 750 !important;
    }
    [data-testid="stDownloadButton"] > button *,
    [data-testid="stDownloadButton"] > button p {
        color: #FFFFFF !important;
    }

    /* Keep tab labels readable in every state */
    [data-testid="stTabs"] button,
    [data-testid="stTabs"] button p {
        color: #D8E8ED !important;
        opacity: 1 !important;
    }
    [data-testid="stTabs"] button[aria-selected="true"],
    [data-testid="stTabs"] button[aria-selected="true"] p {
        color: #42DCC6 !important;
        opacity: 1 !important;
    }

    /* Streamlit success/info/warning messages */
    [data-testid="stAlert"] p,
    [data-testid="stAlert"] span,
    [data-testid="stAlert"] div {
        color: #F2F7FA !important;
    }

    @media (max-width: 900px) {
        .hero h1 { font-size: 1.7rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# SIDEBAR NAVIGATION
# ============================================================
with st.sidebar:
    st.markdown(
        "<div class='brand-title'>Dasar<br>Sistem Cerdas</div>",
        unsafe_allow_html=True,
    )
    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown(
        "<div class='student-line'>Tsabitah PMPA - 5023241047</div>",
        unsafe_allow_html=True,
    )

    if "main_navigation" not in st.session_state:
        st.session_state.main_navigation = "Fuzzy Logic"

    nav_logic_col = st.container()
    with nav_logic_col:
        if st.button(
            "Fuzzy Logic",
            icon=":material/tune:",
            key="nav_fuzzy_logic",
            type="primary" if st.session_state.main_navigation == "Fuzzy Logic" else "secondary",
            use_container_width=True,
        ):
            st.session_state.main_navigation = "Fuzzy Logic"
            st.rerun()

    nav_cluster_col = st.container()
    with nav_cluster_col:
        if st.button(
            "Fuzzy Clustering",
            icon=":material/hub:",
            key="nav_fuzzy_clustering",
            type="primary" if st.session_state.main_navigation == "Fuzzy Clustering" else "secondary",
            use_container_width=True,
        ):
            st.session_state.main_navigation = "Fuzzy Clustering"
            st.rerun()

    nav_ga_col = st.container()
    with nav_ga_col:
        if st.button(
            "Genetic Algorithm",
            icon=":material/biotech:",
            key="nav_genetic_algorithm",
            type="primary" if st.session_state.main_navigation == "Genetic Algorithm" else "secondary",
            use_container_width=True,
        ):
            st.session_state.main_navigation = "Genetic Algorithm"
            st.rerun()

    page = st.session_state.main_navigation

# ============================================================
# PAGE-SPECIFIC DARK THEME TOKENS
# ============================================================
THEMES = {
    "Fuzzy Logic": {
        "accent": "#4EA1FF", "accent_soft": "#183B65", "accent_glow": "rgba(78,161,255,.18)",
        "accent2": "#79D0FF", "plot": ["#4EA1FF", "#F2B45B", "#54D6A0"],
    },
    "Fuzzy Clustering": {
        "accent": "#20C997", "accent_soft": "#12483F", "accent_glow": "rgba(32,201,151,.18)",
        "accent2": "#68E0BD", "plot": ["#20C997", "#51B7E8", "#B38BFA", "#F2B45B", "#F08BB4", "#8BD46E"],
    },
    "Genetic Algorithm": {
        "accent": "#A78BFA", "accent_soft": "#38265F", "accent_glow": "rgba(167,139,250,.2)",
        "accent2": "#D0BCFF", "plot": ["#A78BFA", "#53D6C8", "#F2B45B"],
    },
}
ACTIVE_THEME = THEMES.get(page, THEMES["Fuzzy Logic"])
ACCENT = ACTIVE_THEME["accent"]
ACCENT_LIGHT = ACTIVE_THEME["accent2"]

# Matplotlib defaults follow the active method so charts remain consistent.
plt.rcParams.update({
    "figure.facecolor": "#0B1424", "axes.facecolor": "#101D31",
    "axes.edgecolor": "#34445D", "axes.labelcolor": "#E6EDF7",
    "axes.titlecolor": "#F5F7FC", "xtick.color": "#B7C3D5",
    "ytick.color": "#B7C3D5", "text.color": "#E6EDF7",
    "grid.color": "#34445D", "grid.alpha": 0.42,
    "legend.facecolor": "#142238", "legend.edgecolor": "#34445D",
    "savefig.facecolor": "#0B1424", "axes.prop_cycle": plt.cycler(color=ACTIVE_THEME["plot"]),
})
# Recolor the existing Fuzzy Logic plotting helpers without changing their calculations.
fuzzy_logic_backend.COLORS.update({
    "Low": ACTIVE_THEME["plot"][0],
    "Medium": ACTIVE_THEME["plot"][1 % len(ACTIVE_THEME["plot"])],
    "High": ACTIVE_THEME["plot"][2 % len(ACTIVE_THEME["plot"])],
    "Slow": ACTIVE_THEME["plot"][0],
    "Fast": ACTIVE_THEME["plot"][2 % len(ACTIVE_THEME["plot"])],
})

st.markdown(
    f"""
    <style>
    :root {{
      --accent: {ACCENT}; --accent-soft: {ACTIVE_THEME['accent_soft']};
      --accent-glow: {ACTIVE_THEME['accent_glow']}; --accent-light: {ACCENT_LIGHT};
      color-scheme: dark;
    }}
    html, body, [data-testid="stAppViewContainer"], .stApp {{
      background: #080F1D !important; color: #E8EEF8 !important;
      font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif !important;
      font-size: 15px !important;
    }}
    [data-testid="stMain"] {{ background: transparent !important; }}
    [data-testid="stHeader"] {{ background: rgba(8,15,29,.96) !important; }}
    [data-testid="stSidebar"] {{
      background: linear-gradient(180deg,#0B1424 0%,#0D192B 100%) !important;
      border-right: 1px solid #25334A !important;
    }}
    [data-testid="stSidebar"] > div:first-child {{ padding: 1.5rem .9rem 1rem !important; }}
    .brand-title {{ font-size: 1.42rem !important; letter-spacing: -.035em; }}
    .student-line {{ color:#AAB8CC !important; font-size:.78rem !important; }}
    [data-testid="stSidebar"] .stButton > button {{
      min-height: 48px !important; border-radius: 12px !important;
      display:flex !important; justify-content:flex-start !important; gap:.65rem !important;
      font-size:.91rem !important; font-weight:650 !important;
      background:#111F33 !important; border:1px solid #2B3A52 !important;
      color:#DCE6F4 !important; transition:all .18s ease !important;
    }}
    [data-testid="stSidebar"] .stButton > button[kind="primary"] {{
      background:linear-gradient(110deg,var(--accent-soft),#17243A) !important;
      border:1px solid var(--accent) !important; color:#FFFFFF !important;
      box-shadow:0 0 0 1px var(--accent-glow),0 8px 24px rgba(0,0,0,.16) !important;
    }}
    [data-testid="stSidebar"] .stButton > button:hover {{ border-color:var(--accent) !important; }}
    .hero {{ padding:.3rem 0 1rem !important; }}
    .hero h1 {{ font-size:clamp(1.75rem,2.3vw,2.25rem) !important; font-weight:750 !important; letter-spacing:-.045em !important; color:#F5F7FC !important; }}
    .hero p {{ color:#AAB8CC !important; font-size:.96rem !important; line-height:1.55 !important; }}
    .section-title {{ color:#F0F4FB !important; font-size:1.05rem !important; font-weight:700 !important; margin:.35rem 0 .8rem !important; }}
    .panel-title,.settings-title {{ color:#F3F6FC !important; font-size:.96rem !important; font-weight:700 !important; border-color:#293951 !important; }}
    .panel-title span,.teal-heading {{ color:var(--accent-light) !important; }}
    div[data-testid="stVerticalBlockBorderWrapper"] {{
      background:linear-gradient(145deg,#111E32 0%,#0E1A2C 100%) !important;
      border:1px solid #2A3951 !important; border-radius:15px !important;
      box-shadow:0 10px 28px rgba(0,0,0,.13) !important;
    }}
    .settings-card,.info-row,.rule-summary {{ background:#111F33 !important; border-color:#2B3A52 !important; color:#E1E9F5 !important; }}
    .result-header {{ background:linear-gradient(100deg,var(--accent-soft),#17243A) !important; border-color:var(--accent) !important; color:#FFFFFF !important; }}
    .result-value {{ background:linear-gradient(145deg,var(--accent-soft),#14243A) !important; border-color:var(--accent) !important; }}
    .result-number,.alpha-chip {{ color:var(--accent-light) !important; }}
    .rule-chip {{ background:var(--accent-soft) !important; border:1px solid var(--accent) !important; color:#FFFFFF !important; }}
    .alpha-chip {{ background:#0C1728 !important; border-color:var(--accent) !important; }}
    .stButton > button, [data-testid="stDownloadButton"] > button {{
      min-height:42px !important; border-radius:10px !important;
      background:#142238 !important; border:1px solid #34445D !important;
      color:#F0F4FA !important; font-weight:650 !important;
    }}
    .stButton > button[kind="primary"], [data-testid="stDownloadButton"] > button {{
      background:linear-gradient(105deg,var(--accent-soft),#1A2A43) !important;
      border:1px solid var(--accent) !important; color:#FFFFFF !important;
    }}
    .stButton > button:hover,[data-testid="stDownloadButton"] > button:hover {{ border-color:var(--accent-light) !important; color:#FFFFFF !important; }}
    label,[data-testid="stMarkdownContainer"] p,[data-testid="stMarkdownContainer"] li,
    [data-testid="stMarkdownContainer"] span,.stCaption {{ color:#D5DFED !important; }}
    [data-testid="stWidgetLabel"] p {{ color:#D5DFED !important; font-size:.83rem !important; font-weight:600 !important; }}
    input,textarea,[data-baseweb="select"] > div {{
      background:#101F34 !important; color:#F1F5FB !important;
      border-color:#3A4B65 !important; border-radius:9px !important;
    }}
    input:disabled {{ color:#9AAAC0 !important; -webkit-text-fill-color:#9AAAC0 !important; }}
    [data-testid="stNumberInput"] button {{ background:#1A2A41 !important; color:#EAF0F8 !important; border-color:#3A4B65 !important; }}
    [data-testid="stSlider"] [role="slider"] {{ background:var(--accent) !important; border-color:var(--accent) !important; }}
    [data-testid="stTabs"] [data-baseweb="tab-list"] {{ border-bottom:1px solid #2B3A52 !important; gap:.8rem !important; }}
    [data-testid="stTabs"] button,[data-testid="stTabs"] button p {{ color:#B8C5D8 !important; font-size:.87rem !important; font-weight:650 !important; opacity:1 !important; }}
    [data-testid="stTabs"] button[aria-selected="true"],[data-testid="stTabs"] button[aria-selected="true"] p {{ color:var(--accent-light) !important; border-color:var(--accent) !important; }}
    [data-testid="stMetric"] {{ background:#111F33 !important; border:1px solid #2B3A52 !important; border-radius:12px !important; padding:.75rem !important; }}
    [data-testid="stMetricLabel"] {{ color:#AAB8CC !important; }}
    [data-testid="stMetricValue"] {{ color:var(--accent-light) !important; font-size:1.55rem !important; }}
    [data-testid="stAlert"] {{ background:#111F33 !important; border:1px solid #34445D !important; border-radius:11px !important; }}
    [data-testid="stAlert"] * {{ color:#EDF3FA !important; }}
    [data-testid="stDataFrame"],[data-testid="stTable"] {{ background:#101D31 !important; border:1px solid #34445D !important; border-radius:10px !important; }}
    [data-testid="stDataFrame"] iframe {{ color-scheme:dark !important; }}
    [data-testid="stTable"] table,[data-testid="stTable"] td {{ background:#101D31 !important; color:#EAF0F8 !important; border-color:#34445D !important; }}
    [data-testid="stTable"] th {{ background:#1A2A41 !important; color:#FFFFFF !important; border-color:#34445D !important; }}
    [data-testid="stExpander"] {{ border:1px solid #2B3A52 !important; border-radius:11px !important; }}
    [data-testid="stExpander"] summary p {{ color:#E5ECF6 !important; }}
    [data-testid="stCaptionContainer"] p {{ color:#9EADC2 !important; font-size:.78rem !important; line-height:1.5 !important; }}
    [data-testid="stCode"] {{ background:#0B1627 !important; }}
    [data-testid="stSelectbox"] svg,[data-testid="stNumberInput"] svg {{ fill:#DCE6F4 !important; }}
    @media(max-width:900px) {{ .hero h1 {{font-size:1.65rem !important;}} [data-testid="stMetricValue"] {{font-size:1.25rem !important;}} }}
    </style>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# HELPER: PANEL HEADING
# ============================================================
def panel_heading(number, title):
    st.markdown(
        f"<div class='panel-title'><span>{number}</span>{title}</div>",
        unsafe_allow_html=True,
    )


def display_dataframe(dataframe, **kwargs):
    """Render tables with explicit dark cells and readable text."""
    styler = (
        dataframe.style
        .set_properties(
            **{
                "background-color": "#0B2A3B",
                "color": "#EAF6F7",
                "border-color": "#32677C",
            }
        )
        .set_table_styles(
            [
                {
                    "selector": "th",
                    "props": [
                        ("background-color", "#123B50"),
                        ("color", "#FFFFFF"),
                        ("border-color", "#32677C"),
                        ("font-weight", "700"),
                    ],
                },
                {
                    "selector": "td",
                    "props": [
                        ("background-color", "#0B2A3B"),
                        ("color", "#EAF6F7"),
                        ("border-color", "#24566A"),
                    ],
                },
            ]
        )
    )
    st.dataframe(styler, **kwargs)


# ============================================================
# FUZZY LOGIC PAGE
# ============================================================
def render_fuzzy_logic():
    st.markdown(
        """
        <div class="hero">
            <h1>Fuzzy Logic Controller</h1>
            <p>AC Fan Speed Prediction</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if "temperature" not in st.session_state:
        st.session_state.temperature = 32.9
    if "humidity" not in st.session_state:
        st.session_state.humidity = 64.0

    def reset_logic_inputs():
        st.session_state.temperature = 32.9
        st.session_state.humidity = 64.0

    input_col1, input_col2, run_col, reset_col = st.columns(
        [1.05, 1.05, 0.78, 0.58], gap="medium"
    )

    with input_col1:
        temperature = st.number_input(
            "Temperature (°C)",
            min_value=0.0,
            max_value=50.0,
            step=0.1,
            key="temperature",
        )

    with input_col2:
        humidity = st.number_input(
            "Humidity (%)",
            min_value=0.0,
            max_value=100.0,
            step=1.0,
            key="humidity",
        )

    with run_col:
        st.markdown("<div style='height:27px'></div>", unsafe_allow_html=True)
        run_clicked = st.button(
            "Run Inference",
            type="primary",
            use_container_width=True,
            key="run_fuzzy_inference",
        )

    with reset_col:
        st.markdown("<div style='height:27px'></div>", unsafe_allow_html=True)
        st.button(
            "Reset",
            on_click=reset_logic_inputs,
            use_container_width=True,
            key="reset_fuzzy_logic",
        )

    try:
        result = run_fuzzy_inference(float(temperature), float(humidity))
        if run_clicked:
            st.toast("Inferensi berhasil diperbarui.")
    except (ValueError, KeyError, TypeError) as exc:
        st.error(f"Terjadi kesalahan pada proses fuzzy logic: {exc}")
        return

    tab_knowledge, tab_calculation, tab_result = st.tabs(
        [
            "Knowledge Base & Membership Functions",
            "Perhitungan Fuzzy",
            "Hasil Inferensi",
        ]
    )

    # --------------------------------------------------------
    # TAB 1: KNOWLEDGE BASE & MEMBERSHIP FUNCTIONS
    # --------------------------------------------------------
    with tab_knowledge:
        st.markdown("<div class='section-title'>Fuzzy Rule Base</div>", unsafe_allow_html=True)

        rule_df = pd.DataFrame(
            [
                ["FS_Slow", "FS_Slow", "FS_Med"],
                ["FS_Slow", "FS_Med", "FS_Fast"],
                ["FS_Med", "FS_Fast", "FS_Fast"],
            ],
            index=["Low", "Medium", "High"],
            columns=["H_Low", "H_Medium", "H_High"],
        )
        rule_df.index.name = "Temperature / Humidity"

        left, right = st.columns([1, 1], gap="medium")

        with left:
            with st.container(border=True):
                panel_heading("01", "Fuzzy Rule Table")
                display_dataframe(
                    rule_df,
                    use_container_width=True,
                    height=205,
                )

        with right:
            with st.container(border=True):
                panel_heading("02", "Temperature Membership Function")
                fig = plot_input_membership(
                    "temperature",
                    float(temperature),
                    show_input=True,
                )
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)

        lower_left, lower_right = st.columns(2, gap="medium")

        with lower_left:
            with st.container(border=True):
                panel_heading("03", "Humidity Membership Function")
                fig = plot_input_membership(
                    "humidity",
                    float(humidity),
                    show_input=True,
                )
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)

        with lower_right:
            with st.container(border=True):
                panel_heading("04", "Fan Speed Membership Function")
                fig = plot_input_membership("fan", show_input=False)
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)

        st.caption(
            "Garis vertikal putus-putus menunjukkan nilai input saat ini. "
            "Rentang sumbu grafik tetap agar ukuran grafik tidak berubah "
            "ketika nilai input diperbarui."
        )

    # --------------------------------------------------------
    # TAB 2: FUZZY CALCULATION
    # --------------------------------------------------------
    with tab_calculation:
        st.markdown(
            "<div class='section-title'>1. Fuzzification (Crisp ke Fuzzy)</div>",
            unsafe_allow_html=True,
        )

        fuzz_col1, fuzz_col2 = st.columns(2, gap="medium")

        with fuzz_col1:
            with st.container(border=True):
                st.markdown("**Temperature Membership Degrees**")
                display_dataframe(
                    pd.DataFrame(
                        {
                            "Fuzzy Set": ["T_Low", "T_Medium", "T_High"],
                            "Membership (μ)": [
                                result["temperature_membership"]["Low"],
                                result["temperature_membership"]["Medium"],
                                result["temperature_membership"]["High"],
                            ],
                        }
                    ).round(4),
                    hide_index=True,
                    use_container_width=True,
                )

        with fuzz_col2:
            with st.container(border=True):
                st.markdown("**Humidity Membership Degrees**")
                display_dataframe(
                    pd.DataFrame(
                        {
                            "Fuzzy Set": ["H_Low", "H_Medium", "H_High"],
                            "Membership (μ)": [
                                result["humidity_membership"]["Low"],
                                result["humidity_membership"]["Medium"],
                                result["humidity_membership"]["High"],
                            ],
                        }
                    ).round(4),
                    hide_index=True,
                    use_container_width=True,
                )

        st.markdown(
            "<div class='section-title'>2. Inference (Mamdani Max–Min)</div>",
            unsafe_allow_html=True,
        )

        inference_rows = []
        for item in result["active_rules"]:
            inference_rows.append(
                {
                    "Rule": (
                        f"IF T_{item['temperature_set']} AND "
                        f"H_{item['humidity_set']} THEN FS_{item['fan_set']}"
                    ),
                    "α-predicate = min(μT, μH)": item["alpha"],
                }
            )

        if inference_rows:
            display_dataframe(
                pd.DataFrame(inference_rows).round(4),
                hide_index=True,
                use_container_width=True,
            )
        else:
            st.info("Tidak ada aturan aktif untuk kombinasi input ini.")

        st.latex(
            r"\alpha_k = \min\left(\mu_{T_i}(T),\mu_{H_j}(H)\right)"
        )
        st.latex(
            r"\mu_{B^*}(z)=\max_k\left[\min\left(\alpha_k,\mu_{FS_k}(z)\right)\right]"
        )

        with st.expander("Lihat evaluasi seluruh 9 aturan"):
            display_dataframe(
                pd.DataFrame(result["rule_evaluations"]).round(4),
                use_container_width=True,
                hide_index=True,
            )

        st.markdown(
            "<div class='section-title'>3. Defuzzification (Centroid)</div>",
            unsafe_allow_html=True,
        )

        centroid_col1, centroid_col2, centroid_col3 = st.columns(3)
        centroid_col1.metric("Luas agregasi", f"{result['area']:.6f}")
        centroid_col2.metric("Momen", f"{result['moment']:.6f}")
        centroid_col3.metric("Hasil centroid (z*)", f"{result['crisp']:.4f}")

        st.latex(
            r"z^*=\frac{\int \mu_C(z)\cdot z\,dz}{\int \mu_C(z)\,dz}"
        )
        st.caption(
            "Metode yang digunakan adalah Mamdani Max–Min untuk inferensi "
            "dan Centroid untuk defuzzifikasi."
        )

        st.markdown(
            "<div class='section-title'>Grafik Inferensi per Aturan Aktif</div>",
            unsafe_allow_html=True,
        )

        active_rules = result["active_rules"]
        if active_rules:
            rule_tabs = st.tabs(
                [
                    f"{item['rule']} | α = {item['alpha']:.2f}"
                    for item in active_rules
                ]
            )

            for rule_tab, item in zip(rule_tabs, active_rules):
                with rule_tab:
                    summary_col, charts_col = st.columns(
                        [0.75, 3.0],
                        gap="medium",
                    )

                    with summary_col:
                        st.markdown(
                            f"""
                            <div class='rule-summary'>
                                <div class='rule-chip'>{item['rule']}</div>
                                <div><b>IF</b> T_{item['temperature_set']}</div>
                                <div><b>AND</b> H_{item['humidity_set']}</div>
                                <div><b>THEN</b> FS_{item['fan_set']}</div>
                                <div class='alpha-chip'>α = {item['alpha']:.3f}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                    with charts_col:
                        chart_cols = st.columns(3, gap="small")
                        for chart_col, variable in zip(
                            chart_cols,
                            ["temperature", "humidity", "fan"],
                        ):
                            with chart_col:
                                fig = plot_rule_inference(
                                    item,
                                    variable,
                                    float(temperature),
                                    float(humidity),
                                )
                                st.pyplot(fig, use_container_width=True)
                                plt.close(fig)
        else:
            st.info(
                "Tidak ada grafik aturan aktif karena seluruh nilai "
                "α-predikat bernilai nol."
            )

    # --------------------------------------------------------
    # TAB 3: INFERENCE RESULT
    # --------------------------------------------------------
    with tab_result:
        st.markdown(
            "<div class='section-title'>Hasil Prediksi Kecepatan Kipas AC</div>",
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
            <div class='info-row'>
                <b>Input:</b> Temperature {temperature:.1f} °C
                &nbsp; | &nbsp; Humidity {humidity:.1f}%
            </div>
            """,
            unsafe_allow_html=True,
        )

        graph_col, output_col = st.columns([1.8, 1.0], gap="medium")

        with graph_col:
            with st.container(border=True):
                panel_heading("01", "Output Aggregation & Centroid")
                fig = plot_output_membership(result)
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)

        with output_col:
            with st.container(border=True):
                st.markdown(
                    "<div class='result-header'>Predicted Fan Speed</div>",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f"""
                    <div class='result-value'>
                        <div class='result-number'>{result['crisp']:.3f}</div>
                        <div class='result-caption'>Fan Speed (Centroid)</div>
                        <b>{result['label']}</b>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                active_text = ", ".join(
                    item["rule"] for item in result["active_rules"]
                ) or "Tidak ada"

                st.markdown(
                    f"<div class='info-row'><b>Aturan aktif:</b><br>{active_text}</div>",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f"<div class='info-row'><b>Luas agregasi:</b> {result['area']:.5f}</div>",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f"<div class='info-row'><b>Momen:</b> {result['moment']:.5f}</div>",
                    unsafe_allow_html=True,
                )

        st.markdown(
            "<div class='section-title'>Derajat Keanggotaan Input</div>",
            unsafe_allow_html=True,
        )

        degree_col1, degree_col2 = st.columns(2, gap="medium")

        with degree_col1:
            st.markdown(f"**Temperature: {temperature:.1f} °C**")
            display_dataframe(
                pd.DataFrame([result["temperature_membership"]]).rename(
                    columns={
                        "Low": "T_Low",
                        "Medium": "T_Medium",
                        "High": "T_High",
                    }
                ).round(3),
                hide_index=True,
                use_container_width=True,
            )

        with degree_col2:
            st.markdown(f"**Humidity: {humidity:.1f}%**")
            display_dataframe(
                pd.DataFrame([result["humidity_membership"]]).rename(
                    columns={
                        "Low": "H_Low",
                        "Medium": "H_Medium",
                        "High": "H_High",
                    }
                ).round(3),
                hide_index=True,
                use_container_width=True,
            )

    st.caption(
        "Metode: Mamdani Max–Min dan Centroid. Perubahan nilai temperature "
        "atau humidity akan memperbarui hasil inferensi secara otomatis."
    )


# ============================================================
# FUZZY CLUSTERING PAGE
# ============================================================
@st.cache_data(show_spinner=False)
def get_heart_disease_data():
    """Memuat dataset melalui backend fuzzy_clustering."""
    return load_heart_disease_data()


def reset_clustering_controls():
    """Reset parameter controls and invalidate all previous FCM results."""
    st.session_state.cluster_count = 3
    st.session_state.fuzzifier_value = 2.0
    st.session_state.clustering_result = None
    st.session_state.cluster_count_used = None
    st.session_state.fuzzifier_used = None


def render_fuzzy_clustering():
    st.markdown(
        """
        <div class="hero">
            <h1>Fuzzy Clustering</h1>
            <p>Fuzzy C-Means (FCM) pada UCI Heart Disease</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if "cluster_count" not in st.session_state:
        st.session_state.cluster_count = 3
    if "fuzzifier_value" not in st.session_state:
        st.session_state.fuzzifier_value = 2.0
    if "clustering_result" not in st.session_state:
        st.session_state.clustering_result = None
    if "cluster_count_used" not in st.session_state:
        st.session_state.cluster_count_used = None
    if "fuzzifier_used" not in st.session_state:
        st.session_state.fuzzifier_used = None

    with st.container(border=True):
        st.markdown(
            "<div class='settings-title'>Pengaturan Clustering</div>",
            unsafe_allow_html=True,
        )

        control_cols = st.columns([1.55, 1.0, 1.0, 0.85, 0.85], gap="medium")

        with control_cols[0]:
            st.selectbox(
                "Dataset",
                ["UCI Heart Disease (Cleveland)"],
                key="dataset_choice",
                help="Dataset Cleveland dari UCI Machine Learning Repository.",
            )

        with control_cols[1]:
            st.selectbox(
                "Fitur X",
                ["Thalach"],
                key="feature_x_choice",
                disabled=True,
            )

        with control_cols[2]:
            st.selectbox(
                "Fitur Y",
                ["Oldpeak"],
                key="feature_y_choice",
                disabled=True,
            )

        with control_cols[3]:
            st.number_input(
                "Jumlah Cluster (c)",
                min_value=2,
                max_value=10,
                step=1,
                key="cluster_count",
            )

        with control_cols[4]:
            st.number_input(
                "Fuzzifier (m)",
                min_value=1.1,
                max_value=5.0,
                step=0.1,
                format="%.2f",
                key="fuzzifier_value",
            )

        action_cols = st.columns([2.0, 0.8], gap="medium")

        with action_cols[0]:
            run_cluster = st.button(
                "Run Clustering",
                type="primary",
                use_container_width=True,
                key="run_fuzzy_clustering",
            )

        with action_cols[1]:
            st.button(
                "Reset",
                use_container_width=True,
                on_click=reset_clustering_controls,
                key="reset_fuzzy_clustering",
            )

    if run_cluster:
        try:
            with st.spinner("Memuat dataset dan menjalankan Fuzzy C-Means..."):
                heart_df = get_heart_disease_data()
                clustering_result = run_clustering(
                    heart_df,
                    n_clusters=int(st.session_state.cluster_count),
                    fuzzifier=float(st.session_state.fuzzifier_value),
                )
                st.session_state.clustering_result = clustering_result
                # Simpan parameter yang benar-benar dipakai untuk hasil ini.
                st.session_state.cluster_count_used = int(
                    st.session_state.cluster_count
                )
                st.session_state.fuzzifier_used = float(
                    st.session_state.fuzzifier_value
                )
            st.markdown(
                "<div style='background:#0B5148;border:1px solid #19B99E;"
                "color:#EFFFFB;padding:11px 14px;border-radius:9px;"
                "font-weight:700;margin:8px 0 12px;'>"
                "Fuzzy C-Means berhasil dijalankan.</div>",
                unsafe_allow_html=True,
            )
        except Exception as exc:
            st.error(f"Clustering gagal dijalankan: {exc}")
            return

    clustering_result = st.session_state.clustering_result

    if clustering_result is None:
        st.info(
            "Atur jumlah cluster dan fuzzifier, kemudian tekan "
            "**Run Clustering** untuk menampilkan hasil."
        )
        return

    # Jangan tampilkan hasil lama jika pengguna mengubah parameter tetapi
    # belum menekan Run Clustering kembali.
    current_cluster_count = int(st.session_state.cluster_count)
    current_fuzzifier = float(st.session_state.fuzzifier_value)
    if (
        st.session_state.cluster_count_used != current_cluster_count
        or st.session_state.fuzzifier_used != current_fuzzifier
    ):
        st.warning(
            "Parameter berubah dari hasil terakhir. Tekan **Run Clustering** "
            "agar membership, grafik, dan pusat cluster dihitung ulang."
        )
        return

    tab_results, tab_membership, tab_centers = st.tabs(
        ["Hasil Clustering", "Membership Matrix", "Pusat Cluster"]
    )

    # --------------------------------------------------------
    # TAB 1: RAW DATA AND CLUSTERED DATA
    # --------------------------------------------------------
    with tab_results:
        plot_left, plot_right = st.columns(2, gap="medium")

        raw_df = clustering_result["data"]
        clustered_df = clustering_result["features"]
        x_feature = "thalach"
        y_feature = "oldpeak"
        # Gunakan jumlah cluster dari hasil yang benar-benar dihitung.
        cluster_count = len(clustering_result["centers"])

        with plot_left:
            with st.container(border=True):
                st.markdown(
                    f"<div class='panel-title'>Data ({x_feature.title()} vs {y_feature.title()})</div>",
                    unsafe_allow_html=True,
                )
                fig, ax = plt.subplots(figsize=(7.0, 4.7))
                ax.scatter(
                    raw_df[x_feature],
                    raw_df[y_feature],
                    s=34,
                    color=ACCENT,
                    alpha=0.88,
                    edgecolors="none",
                )
                ax.set_xlabel("Thalach")
                ax.set_ylabel("Oldpeak")
                ax.grid(True, alpha=0.3)
                fig.tight_layout()
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)

        with plot_right:
            with st.container(border=True):
                st.markdown(
                    f"<div class='panel-title'>Hasil Fuzzy C-Means (c = {cluster_count})</div>",
                    unsafe_allow_html=True,
                )
                fig, ax = plt.subplots(figsize=(7.0, 4.7))
                cluster_colors = [
                    "#20C997", "#51B7E8", "#B38BFA", "#F2B45B",
                    "#F08BB4", "#8BD46E", "#62C5D8", "#D69AE8",
                    "#A8C7E8", "#C5D2E4",
                ]

                for cluster_id in range(cluster_count):
                    subset = clustered_df[
                        clustered_df["Cluster"] == cluster_id
                    ]
                    ax.scatter(
                        subset[x_feature],
                        subset[y_feature],
                        s=34,
                        color=cluster_colors[cluster_id % len(cluster_colors)],
                        alpha=0.9,
                        edgecolors="none",
                        label=f"Cluster {cluster_id}",
                    )

                centers = clustering_result["centers_original"]
                ax.scatter(
                    centers[:, 0],
                    centers[:, 1],
                    marker="X",
                    s=150,
                    c="#FFFFFF",
                    edgecolors="#092638",
                    linewidths=1.2,
                    label="Pusat Cluster",
                    zorder=5,
                )

                ax.set_xlabel("Thalach")
                ax.set_ylabel("Oldpeak")
                ax.grid(True, alpha=0.3)
                ax.legend(loc="best", fontsize=8, framealpha=0.75)
                fig.tight_layout()
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)

        # Compact summary row
        metric_cols = st.columns(4)
        metric_cols[0].metric("Jumlah Data", f"{clustering_result['n_samples']}")
        metric_cols[1].metric("Jumlah Cluster", f"{cluster_count}")
        metric_cols[2].metric("Iterasi", f"{clustering_result['n_iter']}")
        metric_cols[3].metric(
            "Status",
            "Konvergen" if clustering_result["converged"] else "Batas iterasi",
        )

        st.caption(
            "Setiap titik kecil merepresentasikan satu pasien pada koordinat "
            "(Thalach, Oldpeak). Warna menunjukkan cluster dengan membership "
            "tertinggi (label dominan), sedangkan tanda X putih adalah pusat "
            "cluster hasil perhitungan FCM. Satu data tetap dapat memiliki "
            "membership pada semua cluster."
        )

    # --------------------------------------------------------
    # TAB 2: MEMBERSHIP MATRIX
    # --------------------------------------------------------
    with tab_membership:
        st.markdown(
            "<div class='section-title'>Membership Matrix</div>",
            unsafe_allow_html=True,
        )
        st.write(
            "Matriks derajat keanggotaan setiap data terhadap seluruh cluster. "
            "Jumlah derajat keanggotaan pada setiap baris bernilai 1."
        )

        feature_result = clustering_result["features"].copy()
        expected_count = len(clustering_result["centers"])

        # Pastikan kolom membership tersedia. Backend versi lama mungkin hanya
        # mengembalikan matriks membership, sehingga kolom dibuat dari matriks
        # tersebut. Jumlah cluster selalu mengikuti hasil FCM, bukan kontrol UI.
        membership_columns = sorted(
            [
                col for col in feature_result.columns
                if str(col).startswith("Membership C")
            ],
            key=lambda col: int(str(col).rsplit("C", 1)[-1]),
        )

        if len(membership_columns) != expected_count:
            membership_values = clustering_result.get("membership")
            if membership_values is None:
                membership_values = clustering_result.get("membership_matrix")

            if membership_values is not None:
                membership_values = pd.DataFrame(membership_values)
                # FCM dari backend mengembalikan membership dalam orientasi
                # jumlah_data x jumlah_cluster untuk kebutuhan tampilan.
                if membership_values.shape == (expected_count, len(feature_result)):
                    membership_values = membership_values.T

                if membership_values.shape == (len(feature_result), expected_count):
                    membership_columns = [
                        f"Membership C{i}" for i in range(expected_count)
                    ]
                    for index, column in enumerate(membership_columns):
                        feature_result[column] = pd.to_numeric(
                            membership_values.iloc[:, index], errors="coerce"
                        ).to_numpy()
                else:
                    st.error(
                        "Ukuran matriks membership tidak cocok dengan jumlah "
                        "data dan cluster. Jalankan ulang clustering."
                    )
                    st.stop()
            else:
                st.error(
                    "Kolom membership tidak ditemukan pada hasil backend. "
                    "Pastikan modules/fuzzy_clustering.py yang terbaru sudah "
                    "diunggah ke GitHub, lalu jalankan ulang clustering."
                )
                st.stop()

        required_columns = ["thalach", "oldpeak", "Cluster"] + membership_columns
        missing_columns = [
            column for column in required_columns
            if column not in feature_result.columns
        ]
        if missing_columns:
            st.error(
                "Kolom hasil clustering tidak lengkap: "
                + ", ".join(missing_columns)
            )
            st.stop()

        membership_df = feature_result[required_columns].copy()
        membership_df.insert(
            0,
            "Data",
            range(1, len(membership_df) + 1),
        )
        membership_df = membership_df.rename(
            columns={
                "thalach": "Thalach",
                "oldpeak": "Oldpeak",
                "Cluster": "Cluster Dominan",
            }
        )
        membership_df["Cluster Dominan"] = membership_df[
            "Cluster Dominan"
        ].map(lambda value: f"Cluster {int(value)}")

        st.caption(
            "Setiap baris adalah satu titik/pasien pada grafik. "
            "Cluster Dominan adalah cluster dengan nilai membership tertinggi; "
            "kolom Membership C0, C1, dan seterusnya tetap menunjukkan "
            "derajat keanggotaan fuzzy pada semua cluster."
        )
        display_dataframe(
            membership_df.round(4),
            use_container_width=True,
            height=470,
        )

        # Pemeriksaan jumlah membership setiap data harus mendekati 1.
        row_totals = feature_result[membership_columns].sum(axis=1)
        st.caption(
            "Jumlah membership per data mendekati 1. "
            f"Rentang hasil pemeriksaan: {row_totals.min():.6f}–"
            f"{row_totals.max():.6f}."
        )

        csv_membership = membership_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Membership Matrix (CSV)",
            data=csv_membership,
            file_name="membership_matrix_fcm.csv",
            mime="text/csv",
            use_container_width=False,
        )

    # --------------------------------------------------------
    # TAB 3: CLUSTER CENTERS
    # --------------------------------------------------------
    with tab_centers:
        st.markdown(
            "<div class='section-title'>Pusat Cluster</div>",
            unsafe_allow_html=True,
        )
        st.write(
            "Koordinat pusat setiap cluster ditampilkan kembali dalam satuan "
            "asli fitur Thalach dan Oldpeak."
        )

        centers_df = clustering_result["centers_df"].copy()
        display_dataframe(
            centers_df.round(4),
            use_container_width=True,
            hide_index=True,
        )

        center_left, center_right = st.columns(2, gap="medium")
        with center_left:
            st.metric(
                "Objective Function",
                f"{clustering_result['objective']:.6f}",
            )
        with center_right:
            st.metric(
                "Jumlah Iterasi",
                f"{clustering_result['n_iter']}",
            )

        centers_csv = centers_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Pusat Cluster (CSV)",
            data=centers_csv,
            file_name="pusat_cluster_fcm.csv",
            mime="text/csv",
        )




# ============================================================
# GENETIC ALGORITHM PAGE
# ============================================================
def render_genetic_algorithm():
    st.markdown(
        """
        <div class="hero">
            <h1>Genetic Algorithm (GA)</h1>
            <p>Optimasi nilai variabel x dan y menggunakan Genetic Algorithm
            untuk meminimalkan persamaan.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        r"""
        <div class="info-row" style="text-align:center;font-size:1.15rem;font-weight:750;">
            (x + 2y − 7)² + (2x + y − 5)² = 0
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        st.markdown("<div class='panel-title'><span>GA</span>Pengaturan Genetic Algorithm</div>",
                    unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            population_size = st.number_input("Ukuran Populasi", min_value=2, max_value=500,
                                              value=50, step=1, key="ga_population")
        with c2:
            generations = st.number_input("Jumlah Generasi (Max)", min_value=1, max_value=5000,
                                          value=100, step=10, key="ga_generations")
        with c3:
            crossover_rate = st.number_input("Crossover Rate (Pc)", min_value=0.0, max_value=1.0,
                                              value=0.80, step=0.05, format="%.2f", key="ga_pc")
        with c4:
            mutation_rate = st.number_input("Mutation Rate (Pm)", min_value=0.0, max_value=1.0,
                                             value=0.03125, step=0.001, format="%.5f", key="ga_pm")

        c5, c6, c7, c8 = st.columns(4)
        with c5:
            representation = st.selectbox("Representasi", ["Biner (Binary-coded)"], key="ga_representation")
        with c6:
            bits_per_variable = st.selectbox("Panjang Gen per Variabel", [8, 10, 12, 16, 20, 24],
                                             index=3, format_func=lambda v: f"{v} bit",
                                             key="ga_bits")
        with c7:
            st.markdown("**Rentang x**")
            x_min_col, x_max_col = st.columns(2)
            with x_min_col:
                x_min = st.number_input("Min x", value=-10.0, step=1.0, key="ga_xmin", label_visibility="collapsed")
            with x_max_col:
                x_max = st.number_input("Max x", value=10.0, step=1.0, key="ga_xmax", label_visibility="collapsed")
        with c8:
            st.markdown("**Rentang y**")
            y_min_col, y_max_col = st.columns(2)
            with y_min_col:
                y_min = st.number_input("Min y", value=-10.0, step=1.0, key="ga_ymin", label_visibility="collapsed")
            with y_max_col:
                y_max = st.number_input("Max y", value=10.0, step=1.0, key="ga_ymax", label_visibility="collapsed")

        c9, c10, c11, c12 = st.columns([1, 1, 3, 1])
        with c9:
            elitism_count = st.number_input("Jumlah Elitism", min_value=0,
                                             max_value=int(population_size) - 1,
                                             value=min(1, int(population_size) - 1),
                                             step=1, key="ga_elitism")
        with c10:
            stagnation_limit = st.number_input("Batas Stagnasi", min_value=1,
                                                max_value=500, value=20,
                                                step=1, key="ga_stagnation")
        with c11:
            run_ga = st.button("Jalankan Genetic Algorithm", icon=":material/play_arrow:", type="primary",
                               use_container_width=True, key="run_ga")
        with c12:
            reset_ga = st.button("Reset", use_container_width=True, key="reset_ga")

        if reset_ga:
            st.session_state.pop("genetic_algorithm_result", None)
            st.rerun()

        if run_ga:
            try:
                with st.spinner("Menjalankan proses Genetic Algorithm..."):
                    ga_result = run_genetic_algorithm(
                        population_size=int(population_size),
                        generations=int(generations),
                        crossover_rate=float(crossover_rate),
                        mutation_rate=float(mutation_rate),
                        x_min=float(x_min),
                        x_max=float(x_max),
                        y_min=float(y_min),
                        y_max=float(y_max),
                        bits_per_variable=int(bits_per_variable),
                        target_objective=1e-6,
                        random_state=42,
                        elitism_count=int(elitism_count),
                        stagnation_limit=int(stagnation_limit),
                    )
                st.session_state.genetic_algorithm_result = ga_result
                st.session_state.genetic_algorithm_settings = {
                    "population_size": int(population_size),
                    "generations": int(generations),
                    "crossover_rate": float(crossover_rate),
                    "mutation_rate": float(mutation_rate),
                    "elitism_count": int(elitism_count),
                    "stagnation_limit": int(stagnation_limit),
                    "bits_per_variable": int(bits_per_variable),
                    "x_min": float(x_min), "x_max": float(x_max),
                    "y_min": float(y_min), "y_max": float(y_max),
                }
                st.success("Proses Genetic Algorithm selesai.")
            except Exception as exc:
                st.error(f"Genetic Algorithm gagal dijalankan: {exc}")

    info_col = st.container()
    with info_col:
        with st.container(border=True):
            st.markdown("<div class='panel-title'><span>INFO</span>Informasi GA</div>",
                        unsafe_allow_html=True)
            st.markdown(
                """
                - **Kromosom:** `[x_bits | y_bits]` (dikodekan biner)
                - **Fungsi objektif:** `f(x,y) = (x + 2y − 7)² + (2x + y − 5)²`
                - **Tujuan:** Minimisasi `f(x,y)`
                - **Fitness:** `1 / (1 + f(x,y))` (transformasi untuk minimisasi)
                - **Seleksi parent:** Roulette-wheel selection
                - **Crossover:** One-point crossover
                - **Mutasi:** Bit-flip mutation
                - **Replacement:** Generational replacement + elitism
                - **Terminasi:** Maksimum generasi, target objektif, atau stagnasi
                - **Mutation rate acuan:** `1/L`, dengan `L` panjang kromosom total
                """
            )

    ga_result = st.session_state.get("genetic_algorithm_result")
    if ga_result is None:
        st.info("Atur parameter GA, lalu tekan **Jalankan Genetic Algorithm** untuk melihat hasil optimasi dan proses setiap generasi.")
        return

    # Prevent displaying an old result as if it used newly edited parameters.
    current_settings = {
        "population_size": int(population_size),
        "generations": int(generations),
        "crossover_rate": float(crossover_rate),
        "mutation_rate": float(mutation_rate),
        "elitism_count": int(elitism_count),
        "stagnation_limit": int(stagnation_limit),
        "bits_per_variable": int(bits_per_variable),
        "x_min": float(x_min), "x_max": float(x_max),
        "y_min": float(y_min), "y_max": float(y_max),
    }
    if current_settings != st.session_state.get("genetic_algorithm_settings"):
        st.warning("Pengaturan berubah. Tekan **Jalankan Genetic Algorithm** kembali untuk memperbarui hasil.")
        return

    best = ga_result["best_individual"]
    best_history = ga_result["best_history"]
    history = ga_result["history"]

    tab_result, tab_process, tab_final = st.tabs(
        ["Hasil Optimasi", "Proses per Generasi", "Populasi Akhir"]
    )

    with tab_result:
        st.markdown("<div class='section-title'>Hasil Optimasi (Solusi Terbaik)</div>",
                    unsafe_allow_html=True)
        r1, r2, r3, r4, r5 = st.columns(5)
        r1.metric("Nilai x (terbaik)", f"{best['x (dec)']:.6f}")
        r2.metric("Nilai y (terbaik)", f"{best['y (dec)']:.6f}")
        r3.metric("f(x, y)", f"{best['f(x, y)']:.8f}")
        r4.metric("Fitness (terbaik)", f"{best['Fitness']:.8f}")
        r5.metric("Generasi konvergen", f"{ga_result['generations_completed']} / {generations}")

        st.caption(f"Alasan berhenti: {ga_result['stop_reason']}. "
                   f"Riwayat mencakup generasi 0 sampai {ga_result['generations_completed']}.")
        if ga_result["converged"]:
            st.success("Target fungsi objektif tercapai.")
        else:
            st.info("Proses berhenti sesuai kondisi terminasi yang dipilih.")

        chart1, chart2 = st.columns(2)
        with chart1:
            st.markdown("**Perkembangan Fitness Terbaik**")
            fig, ax = plt.subplots(figsize=(7, 3.4))
            ax.plot(best_history["Generasi"], best_history["Fitness terbaik"],
                    color=ACCENT_LIGHT, marker="o", markersize=3, linewidth=2,
                    label="Fitness terbaik")
            ax.plot(best_history["Generasi"], best_history["Fitness rata-rata"],
                    color="#53D6C8", marker=".", markersize=3, linewidth=1.5,
                    label="Fitness rata-rata")
            ax.set_xlabel("Generasi")
            ax.set_ylabel("Fitness")
            ax.set_ylim(0, 1.05)
            ax.grid(True, alpha=0.25)
            ax.legend()
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
        with chart2:
            st.markdown("**Perkembangan Nilai Fungsi Objektif**")
            fig, ax = plt.subplots(figsize=(7, 3.4))
            objective_values = best_history["f(x, y) terbaik"].clip(lower=1e-15)
            ax.plot(best_history["Generasi"], objective_values,
                    color=ACCENT, marker="o", markersize=3, linewidth=2,
                    label="f(x, y) terbaik")
            ax.set_xlabel("Generasi")
            ax.set_ylabel("f(x, y)")
            ax.set_yscale("log")
            ax.grid(True, alpha=0.25)
            ax.legend()
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        st.markdown("**Riwayat Solusi Terbaik**")
        display_dataframe(best_history, use_container_width=True, hide_index=True)

    with tab_process:
        st.markdown("<div class='section-title'>Detail Proses per Generasi</div>",
                    unsafe_allow_html=True)
        available_generations = sorted(history["Generasi"].unique().tolist())
        selected_generation = st.selectbox(
            "Tampilkan Generasi",
            available_generations,
            format_func=lambda value: f"Generasi {value}",
            key="ga_selected_generation",
        )
        generation_df = history[history["Generasi"] == selected_generation].drop(
            columns=["Generasi"]
        ).reset_index(drop=True)
        st.caption(
            f"Generasi {selected_generation}: menampilkan {len(generation_df)} individu "
            f"dengan kromosom biner, hasil decoding x dan y, fungsi objektif, dan fitness."
        )
        display_dataframe(generation_df, use_container_width=True, hide_index=True, height=440)
        csv_data = generation_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Unduh Generasi Ini (CSV)",
            data=csv_data,
            file_name=f"ga_generasi_{selected_generation}.csv",
            mime="text/csv",
            key="download_ga_generation",
        )
        all_csv = history.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Unduh Semua Generasi (CSV)",
            data=all_csv,
            file_name="ga_semua_generasi.csv",
            mime="text/csv",
            key="download_ga_all",
        )

    with tab_final:
        st.markdown("<div class='section-title'>Populasi Akhir</div>",
                    unsafe_allow_html=True)
        st.caption("Seluruh individu pada generasi terakhir setelah proses seleksi, crossover, mutasi, dan replacement.")
        display_dataframe(ga_result["final_population"], use_container_width=True,
                          hide_index=True, height=440)
        final_csv = ga_result["final_population"].to_csv(index=False).encode("utf-8")
        st.download_button(
            "Unduh Populasi Akhir (CSV)",
            data=final_csv,
            file_name="ga_populasi_akhir.csv",
            mime="text/csv",
            key="download_ga_final",
        )


# ============================================================
# ROUTER
# ============================================================
if page == "Fuzzy Logic":
    render_fuzzy_logic()
elif page == "Fuzzy Clustering":
    render_fuzzy_clustering()
else:
    render_genetic_algorithm()
