import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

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
            ("•  " if st.session_state.main_navigation == "Fuzzy Logic" else "")
            + "Fuzzy Logic",
            key="nav_fuzzy_logic",
            type="primary" if st.session_state.main_navigation == "Fuzzy Logic" else "secondary",
            use_container_width=True,
        ):
            st.session_state.main_navigation = "Fuzzy Logic"
            st.rerun()

    nav_cluster_col = st.container()
    with nav_cluster_col:
        if st.button(
            ("•  " if st.session_state.main_navigation == "Fuzzy Clustering" else "")
            + "Fuzzy Clustering",
            key="nav_fuzzy_clustering",
            type="primary" if st.session_state.main_navigation == "Fuzzy Clustering" else "secondary",
            use_container_width=True,
        ):
            st.session_state.main_navigation = "Fuzzy Clustering"
            st.rerun()

    page = st.session_state.main_navigation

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
                    color="#168FE0",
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
                    "#FF3434", "#FFAA16", "#12C96B", "#25A7E8",
                    "#B46BEB", "#E65CA8", "#C6D92D", "#E87935",
                    "#56C7C7", "#A8B2C0",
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
    # TAB 2: MEMBERSHIP MATRIX PER ITERATION
    # --------------------------------------------------------
    with tab_membership:
        st.markdown(
            "<div class='section-title'>Membership Matrix Setiap Iterasi</div>",
            unsafe_allow_html=True,
        )
        st.write(
            "Pilih iterasi untuk melihat seluruh nilai membership setiap data "
            "terhadap semua cluster. Setiap iterasi menampilkan matriks lengkap, "
            "bukan hanya beberapa sampel."
        )

        membership_history = clustering_result.get("membership_history", [])
        if not membership_history:
            st.error(
                "Riwayat membership per iterasi belum tersedia. Pastikan "
                "modules/fuzzy_clustering.py sudah diperbarui, lalu jalankan "
                "Run Clustering kembali."
            )
            st.stop()

        iteration_count = len(membership_history)
        cluster_count = len(clustering_result["centers"])
        sample_count = len(clustering_result["data"])
        cluster_columns = [f"Membership C{i}" for i in range(cluster_count)]

        info_cols = st.columns(3)
        info_cols[0].metric("Total Iterasi", iteration_count)
        info_cols[1].metric("Jumlah Data", sample_count)
        info_cols[2].metric("Jumlah Cluster", cluster_count)

        selected_iteration = st.selectbox(
            "Pilih Iterasi",
            options=list(range(1, iteration_count + 1)),
            format_func=lambda value: f"Iterasi {value} dari {iteration_count}",
            key="membership_iteration_choice",
        )

        selected_membership = pd.DataFrame(
            membership_history[selected_iteration - 1],
            columns=cluster_columns,
        )
        iteration_data = clustering_result["data"][["thalach", "oldpeak"]].reset_index(drop=True)
        iteration_table = pd.concat(
            [iteration_data, selected_membership],
            axis=1,
        )
        iteration_table.insert(0, "Data", range(1, sample_count + 1))
        iteration_table.insert(
            3,
            "Cluster Dominan",
            [f"Cluster {int(value)}" for value in selected_membership.to_numpy().argmax(axis=1)],
        )
        iteration_table = iteration_table.rename(
            columns={"thalach": "Thalach", "oldpeak": "Oldpeak"}
        )

        st.markdown(f"**Membership Matrix — Iterasi {selected_iteration}**")
        st.caption(
            f"Menampilkan {len(iteration_table)} data × {cluster_count} kolom membership. "
            "Cluster Dominan hanya menunjukkan nilai membership terbesar pada iterasi terpilih."
        )
        display_dataframe(
            iteration_table.round(6),
            use_container_width=True,
            height=520,
        )

        row_totals = selected_membership.sum(axis=1)
        st.caption(
            "Pemeriksaan normalisasi: jumlah membership setiap data seharusnya mendekati 1. "
            f"Rentang pada iterasi ini: {row_totals.min():.8f}–{row_totals.max():.8f}."
        )

        selected_csv = iteration_table.to_csv(index=False).encode("utf-8")
        st.download_button(
            f"Download Membership Iterasi {selected_iteration} (CSV)",
            data=selected_csv,
            file_name=f"membership_matrix_iterasi_{selected_iteration}.csv",
            mime="text/csv",
        )

        # Gabungkan semua iterasi ke satu file agar dosen dapat memeriksa
        # seluruh data dan seluruh nilai membership dari iterasi 1 sampai akhir.
        all_iterations = []
        for iteration_index, matrix_values in enumerate(membership_history, start=1):
            membership_frame = pd.DataFrame(matrix_values, columns=cluster_columns)
            full_frame = pd.concat(
                [
                    clustering_result["data"][["thalach", "oldpeak"]].reset_index(drop=True),
                    membership_frame,
                ],
                axis=1,
            )
            full_frame.insert(0, "Iterasi", iteration_index)
            full_frame.insert(1, "Data", range(1, sample_count + 1))
            full_frame.insert(
                4,
                "Cluster Dominan",
                [f"Cluster {int(value)}" for value in membership_frame.to_numpy().argmax(axis=1)],
            )
            all_iterations.append(full_frame)

        all_iterations_df = pd.concat(all_iterations, ignore_index=True)
        all_iterations_df = all_iterations_df.rename(
            columns={"thalach": "Thalach", "oldpeak": "Oldpeak"}
        )
        all_iterations_csv = all_iterations_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Semua Membership Matrix (Iterasi 1–akhir)",
            data=all_iterations_csv,
            file_name="seluruh_membership_matrix_semua_iterasi.csv",
            mime="text/csv",
        )
        st.caption(
            f"File gabungan berisi {len(all_iterations_df)} baris "
            f"({iteration_count} iterasi × {sample_count} data). "
            "Jumlah kolom Membership C mengikuti jumlah cluster yang dipilih."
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
# ROUTER
# ============================================================
if page == "Fuzzy Logic":
    render_fuzzy_logic()
else:
    render_fuzzy_clustering()
