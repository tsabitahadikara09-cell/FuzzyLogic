import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from modules.fuzzy_logic import (
    run_fuzzy_inference,
    plot_input_membership,
    plot_output_membership,
    plot_rule_inference,
)

# ---------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="Fuzzy Logic Controller | Intelligent Systems Lab",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    .stApp {
        background: #F4F8FC;
        color: #102A43;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #102A43 0%, #0B2944 100%);
    }
    [data-testid="stSidebar"] * {
        color: #F4FAFF !important;
    }
    [data-testid="stSidebar"] hr {
        border-color: #8AA4B8;
    }
    .brand-title {
        color: #FFFFFF;
        font-size: 1.48rem;
        font-weight: 800;
        line-height: 1.15;
        text-align: center;
    }
    .brand-sub {
        color: #D7E7F4;
        font-size: .84rem;
        line-height: 1.45;
    }
    .hero {
        display: flex;
        align-items: center;
        gap: 16px;
        padding: 2px 0 12px 0;
    }
    .hero-icon {
        display: flex;
        align-items: center;
        justify-content: center;
        width: 62px;
        height: 62px;
        border-radius: 16px;
        background: #DDF5F1;
        font-size: 33px;
        flex-shrink: 0;
    }
    .hero h1 {
        color: #102A43;
        font-size: clamp(1.45rem, 2.3vw, 2rem);
        font-weight: 800;
        margin: 0;
        line-height: 1.15;
    }
    .hero p {
        color: #486581;
        font-size: 1rem;
        margin: 4px 0 0 0;
    }
    .section-heading {
        color: #102A43;
        font-size: 1.08rem;
        font-weight: 800;
        margin: 0 0 10px 0;
    }
    .panel-heading {
        color: #102A43;
        font-size: .98rem;
        font-weight: 750;
        padding-bottom: 8px;
        margin-bottom: 8px;
        border-bottom: 1px solid #E3EBF3;
    }
    .panel-heading span {
        color: #0D9488;
        margin-right: 7px;
    }
    .step-card {
        background: #E5F7F4;
        border: 1px solid #D0EFEB;
        border-radius: 12px;
        padding: 12px;
        min-height: 112px;
        height: 100%;
    }
    .step-number {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 27px;
        height: 27px;
        border-radius: 50%;
        color: #FFFFFF;
        background: #0D9488;
        font-weight: 800;
        margin-right: 7px;
    }
    .step-heading {
        color: #102A43;
        font-weight: 750;
    }
    .step-desc {
        color: #243B53;
        font-size: .80rem;
        line-height: 1.4;
        margin: 7px 0 0 34px;
    }
    .result-header {
        background: #123553;
        color: #FFFFFF;
        padding: 10px 13px;
        border-radius: 10px;
        font-weight: 750;
        margin-bottom: 8px;
    }
    .result-value {
        background: #DDF5F1;
        border-radius: 12px;
        padding: 14px 8px;
        text-align: center;
        margin-bottom: 9px;
    }
    .result-number {
        color: #087F78;
        font-size: 2.25rem;
        font-weight: 800;
        line-height: 1.1;
    }
    .result-caption {
        color: #334E68;
        font-size: .84rem;
    }
    .info-row {
        background: #F0F5FA;
        border-radius: 9px;
        padding: 9px 10px;
        margin: 6px 0;
        color: #102A43;
        font-size: .88rem;
    }
    .rule-summary {
        background: #E5F7F4;
        border: 1px solid #CDEBE5;
        border-radius: 12px;
        padding: 14px;
        height: 100%;
    }
    .rule-chip {
        display: inline-block;
        background: #0D9488;
        color: white;
        border-radius: 7px;
        padding: 4px 10px;
        font-weight: 800;
        margin-bottom: 8px;
    }
    .alpha-chip {
        display: inline-block;
        background: #FFFFFF;
        border: 1px solid #B7DCD5;
        border-radius: 7px;
        color: #102A43;
        font-weight: 800;
        padding: 5px 9px;
        margin-top: 8px;
    }
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: #FFFFFF;
        border: 1px solid #D6E1EE;
        border-radius: 14px;
        padding: 12px 13px;
        box-shadow: 0 1px 2px rgba(16,42,67,.035);
    }
    div[data-testid="stTabs"] button {
        font-weight: 700;
        border-radius: 9px 9px 0 0;
    }
    div[data-testid="stTabs"] button[aria-selected="true"] {
        color: #087F78;
        border-bottom-color: #0D9488;
    }
    .stButton > button {
        border-radius: 10px;
        min-height: 42px;
        font-weight: 700;
    }
    .stButton > button[kind="primary"] {
        background: #079783;
        border-color: #079783;
        color: white;
    }
    div[data-testid="stNumberInput"] input {
        font-weight: 650;
    }
    [data-testid="stDataFrame"] {
        border: 1px solid #DCE6EF;
        border-radius: 9px;
        overflow: hidden;
    }
    .small-note {
        color: #627D98;
        font-size: .80rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        "<div style='text-align:center;font-size:43px;margin-top:8px'>🧠</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<div class='brand-title'>Intelligent<br>Systems Lab</div>",
        unsafe_allow_html=True,
    )
    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown(
        "<div class='brand-sub'>EB4504 – Fundamentals of Intelligent Systems</div>",
        unsafe_allow_html=True,
    )
    st.write("")
    st.markdown(
        """
        <div style="padding:9px 12px;border:1px solid #55738B;border-radius:10px;
                    background:#1B405D;font-weight:700;margin-bottom:8px">
            🏠 &nbsp; Overview
        </div>
        <div style="padding:10px 12px;border-radius:10px;
                    background:#079783;font-weight:800">
            ⚙️ &nbsp; Fuzzy Logic
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("<div style='height:28vh'></div>", unsafe_allow_html=True)
    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown(
        "<div class='brand-sub'>Biomedical Engineering Department<br>"
        "Institut Teknologi Sepuluh Nopember</div>",
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
      <div class="hero-icon">❄️</div>
      <div>
        <h1>Fuzzy Logic Controller</h1>
        <p>AC Fan Speed Prediction</p>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------
# Inputs and actions
# ---------------------------------------------------------------------
if "temperature" not in st.session_state:
    st.session_state.temperature = 32.9
if "humidity" not in st.session_state:
    st.session_state.humidity = 64.0


def reset_inputs():
    st.session_state.temperature = 32.9
    st.session_state.humidity = 64.0


input_col1, input_col2, run_col, reset_col = st.columns(
    [1.05, 1.05, 0.78, 0.58], gap="small"
)
with input_col1:
    temperature = st.number_input(
        "🌡️ Temperature (°C)",
        min_value=0.0,
        max_value=50.0,
        step=0.1,
        key="temperature",
    )
with input_col2:
    humidity = st.number_input(
        "💧 Humidity (%)",
        min_value=0.0,
        max_value=100.0,
        step=1.0,
        key="humidity",
    )
with run_col:
    st.write("")
    run_clicked = st.button(
        "▶ Run Inference", type="primary", use_container_width=True
    )
with reset_col:
    st.write("")
    st.button("↻ Reset", on_click=reset_inputs, use_container_width=True)

# Always calculate for the currently displayed inputs. This ensures the
# active-rule tabs are visible on first load and update when inputs change.
try:
    result = run_fuzzy_inference(float(temperature), float(humidity))
    if run_clicked:
        st.toast("Inferensi berhasil diperbarui.", icon="✅")
except ValueError as exc:
    st.error(str(exc))
    st.stop()

# ---------------------------------------------------------------------
# Rule table and membership functions
# ---------------------------------------------------------------------
st.write("")
rule_col, temp_col, hum_col, fan_col = st.columns(
    [1.12, 1.0, 1.0, 1.0], gap="small"
)

rule_df = pd.DataFrame(
    [
        ["FS_Slow", "FS_Slow", "FS_Med"],
        ["FS_Slow", "FS_Med", "FS_Fast"],
        ["FS_Med", "FS_Fast", "FS_Fast"],
    ],
    index=["Low", "Medium", "High"],
    columns=["Low", "Medium", "High"],
)
rule_df.index.name = "Temperature"

with rule_col:
    with st.container(border=True):
        st.markdown(
            "<div class='panel-heading'><span>▦</span> Fuzzy Rule Table</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            "<div style='text-align:center;background:#DDF5F1;padding:6px;"
            "border-radius:7px;font-weight:750;margin-bottom:5px'>Humidity</div>",
            unsafe_allow_html=True,
        )
        st.dataframe(
            rule_df,
            use_container_width=True,
            height=188,
        )

with temp_col:
    with st.container(border=True):
        st.markdown(
            "<div class='panel-heading'><span>🌡</span> Temperature Membership Function</div>",
            unsafe_allow_html=True,
        )
        fig = plot_input_membership("temperature", float(temperature))
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

with hum_col:
    with st.container(border=True):
        st.markdown(
            "<div class='panel-heading'><span>💧</span> Humidity Membership Function</div>",
            unsafe_allow_html=True,
        )
        fig = plot_input_membership("humidity", float(humidity))
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

with fan_col:
    with st.container(border=True):
        st.markdown(
            "<div class='panel-heading'><span>❄</span> Fan Speed Membership Function</div>",
            unsafe_allow_html=True,
        )
        fig = plot_input_membership("fan")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

# ---------------------------------------------------------------------
# Mamdani process
# ---------------------------------------------------------------------
st.write("")
with st.container(border=True):
    st.markdown(
        "<div class='section-heading'>▱ &nbsp; Mamdani Inference Process</div>",
        unsafe_allow_html=True,
    )
    steps = st.columns(4, gap="medium")
    step_data = [
        ("1", "Fuzzification", "Convert crisp inputs (Temperature, Humidity) to fuzzy membership values."),
        ("2", "Rule Evaluation<br>(Max–Min)", "Evaluate all fuzzy rules using min (AND) and max (OR) operators."),
        ("3", "Aggregation", "Combine the clipped outputs of all active rules."),
        ("4", "Defuzzification<br>(Centroid)", "Compute a crisp fan-speed output using the centroid method."),
    ]
    for col, (number, heading, description) in zip(steps, step_data):
        with col:
            st.markdown(
                f"<div class='step-card'><span class='step-number'>{number}</span>"
                f"<span class='step-heading'>{heading}</span>"
                f"<div class='step-desc'>{description}</div></div>",
                unsafe_allow_html=True,
            )

# ---------------------------------------------------------------------
# Output visualization, predicted speed, membership degrees
# ---------------------------------------------------------------------
st.write("")
out_col, result_col, degree_col = st.columns(
    [1.75, 0.85, 0.9], gap="small"
)

with out_col:
    with st.container(border=True):
        st.markdown(
            "<div class='panel-heading'><span>▥</span> Output / Inference Visualization</div>",
            unsafe_allow_html=True,
        )
        fig = plot_output_membership(result)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

with result_col:
    with st.container(border=True):
        st.markdown(
            "<div class='result-header'>❄ &nbsp; Predicted Fan Speed</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"<div class='result-value'>"
            f"<div class='result-number'>{result['crisp']:.3f}</div>"
            f"<div class='result-caption'>Fan Speed (Centroid)</div>"
            f"<b>{result['label']}</b></div>",
            unsafe_allow_html=True,
        )
        active_text = ", ".join(
            item["rule"] for item in result["active_rules"]
        ) or "None"
        st.markdown(
            f"<div class='info-row'>▤ &nbsp; <b>Active Rules</b> : {active_text}</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            "<div class='info-row'>⚙ &nbsp; <b>Defuzzification</b> : Centroid</div>",
            unsafe_allow_html=True,
        )

with degree_col:
    with st.container(border=True):
        st.markdown(
            "<div class='panel-heading'><span>▦</span> Input Membership Degrees</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"<div style='background:#DDF5F1;text-align:center;padding:6px;"
            f"border-radius:7px;font-weight:750'>Temperature ({temperature:.2f} °C)</div>",
            unsafe_allow_html=True,
        )
        temp_degrees = pd.DataFrame(
            [[
                result["temperature_membership"]["Low"],
                result["temperature_membership"]["Medium"],
                result["temperature_membership"]["High"],
            ]],
            columns=["T_Low", "T_Medium", "T_High"],
        ).round(3)
        st.dataframe(temp_degrees, hide_index=True, use_container_width=True)
        st.markdown(
            f"<div style='background:#DDF5F1;text-align:center;padding:6px;"
            f"border-radius:7px;font-weight:750'>Humidity ({humidity:.2f} %)</div>",
            unsafe_allow_html=True,
        )
        hum_degrees = pd.DataFrame(
            [[
                result["humidity_membership"]["Low"],
                result["humidity_membership"]["Medium"],
                result["humidity_membership"]["High"],
            ]],
            columns=["H_Low", "H_Medium", "H_High"],
        ).round(3)
        st.dataframe(hum_degrees, hide_index=True, use_container_width=True)

# ---------------------------------------------------------------------
# Per-rule inference plots: one tab per active rule, never stacked together
# ---------------------------------------------------------------------
st.write("")
with st.container(border=True):
    st.markdown(
        "<div class='section-heading'>▥ &nbsp; Grafik Inferensi per Aturan (Aturan Aktif)</div>",
        unsafe_allow_html=True,
    )

    active_rules = result["active_rules"]
    if active_rules:
        tab_labels = [
            f"{item['rule']}  |  α = {item['alpha']:.2f}"
            for item in active_rules
        ]
        rule_tabs = st.tabs(tab_labels)

        for tab, item in zip(rule_tabs, active_rules):
            with tab:
                summary_col, charts_col = st.columns([0.65, 3.0], gap="medium")
                with summary_col:
                    st.markdown(
                        f"<div class='rule-summary'>"
                        f"<div class='rule-chip'>{item['rule']}</div>"
                        f"<div><b>IF</b> T_{item['temperature_set']}</div>"
                        f"<div><b>AND</b> H_{item['humidity_set']}</div>"
                        f"<div><b>THEN</b> FS_{item['fan_set']}</div>"
                        f"<div class='alpha-chip'>α = {item['alpha']:.2f}</div>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )
                with charts_col:
                    chart_cols = st.columns(3, gap="small")
                    for chart_col, variable in zip(
                        chart_cols, ["temperature", "humidity", "fan"]
                    ):
                        with chart_col:
                            fig = plot_rule_inference(
                                rule=item,
                                variable=variable,
                                temperature=float(temperature),
                                humidity=float(humidity),
                            )
                            st.pyplot(fig, use_container_width=True)
                            plt.close(fig)
    else:
        st.info("Tidak ada aturan aktif untuk kombinasi input ini.")

# ---------------------------------------------------------------------
# Full rule evaluation table
# ---------------------------------------------------------------------
with st.expander("Lihat detail evaluasi seluruh 9 aturan"):
    st.dataframe(
        pd.DataFrame(result["rule_evaluations"]),
        use_container_width=True,
        hide_index=True,
    )
    st.markdown(
        f"**Luas agregasi:** {result['area']:.6f} &nbsp; | &nbsp; "
        f"**Momen:** {result['moment']:.6f} &nbsp; | &nbsp; "
        f"**Centroid:** {result['crisp']:.6f}"
    )

st.caption(
    "Metode: Mamdani Max–Min dan Centroid. Input diperbarui secara langsung; "
    "tab hanya menampilkan aturan dengan α-predikat lebih besar dari nol."
)
