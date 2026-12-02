import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from modules.fuzzy_logic import (
    run_fuzzy_inference,
    plot_input_membership,
    plot_output_membership,
    plot_rule_inference,
    RULES,
)

st.set_page_config(
    page_title="Fuzzy Logic Controller | Intelligent Systems Lab",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------- Styling ---------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .stApp { background: #F5F8FC; color: #102A43; }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #102A43 0%, #0B2944 100%);
    }
    [data-testid="stSidebar"] * { color: #F4FAFF !important; }
    [data-testid="stSidebar"] .stRadio label { font-weight: 600; }
    .brand-title { color:#FFFFFF; font-size:1.55rem; font-weight:800; line-height:1.15; }
    .brand-sub { color:#D7E7F4; font-size:.86rem; line-height:1.45; }
    .hero {
        display:flex; align-items:center; gap:16px; padding:2px 0 12px 0;
    }
    .hero-icon {
        display:flex; align-items:center; justify-content:center;
        width:64px; height:64px; border-radius:16px;
        background:#DDF5F1; font-size:34px;
    }
    .hero h1 { color:#102A43; font-size:2rem; font-weight:800; margin:0; line-height:1.15; }
    .hero p { color:#486581; font-size:1.05rem; margin:4px 0 0 0; }
    .panel {
        background:#FFFFFF; border:1px solid #D6E1EE;
        border-radius:14px; padding:12px 13px; height:100%;
        box-shadow:0 1px 2px rgba(16,42,67,.035);
    }
    .panel-title {
        color:#102A43; font-weight:750; font-size:1rem;
        padding:0 0 8px 0; margin-bottom:8px;
        border-bottom:1px solid #E3EBF3;
    }
    .panel-title span { color:#0D9488; margin-right:7px; }
    .section-title {
        color:#102A43; font-size:1.12rem; font-weight:800;
        margin:3px 0 10px 0;
    }
    .step-card {
        background:#E5F7F4; border:1px solid #D0EFEB;
        border-radius:12px; padding:12px 13px; min-height:112px;
    }
    .step-number {
        display:inline-flex; align-items:center; justify-content:center;
        width:27px; height:27px; border-radius:50%;
        color:white; background:#0D9488; font-weight:800; margin-right:7px;
    }
    .step-heading { color:#102A43; font-weight:750; }
    .step-desc { color:#243B53; font-size:.82rem; line-height:1.4; margin:7px 0 0 34px; }
    .result-header {
        background:#123553; color:white; padding:10px 13px;
        border-radius:10px; font-weight:750; margin-bottom:8px;
    }
    .result-value {
        background:#DDF5F1; border-radius:12px; padding:14px 8px;
        text-align:center; margin-bottom:9px;
    }
    .result-number { color:#102A43; font-size:2.3rem; font-weight:800; line-height:1.1; }
    .result-caption { color:#334E68; font-size:.86rem; }
    .info-row {
        background:#F0F5FA; border-radius:9px; padding:9px 10px;
        margin:6px 0; color:#102A43; font-size:.9rem;
    }
    div[data-testid="stMetric"] {
        background:#F0F8F7; border:1px solid #D5EBE7;
        border-radius:10px; padding:10px 12px;
    }
    .stButton > button[kind="primary"] {
        background:#079783; border-color:#079783; color:white;
        font-weight:700; min-height:42px;
    }
    .stButton > button { border-radius:10px; min-height:42px; font-weight:650; }
    div[data-testid="stNumberInput"] input { font-weight:650; }
    .muted { color:#627D98; font-size:.82rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ----------------------------- Sidebar ---------------------------------
with st.sidebar:
    st.markdown("<div style='text-align:center;font-size:42px'>🧠</div>", unsafe_allow_html=True)
    st.markdown("<div class='brand-title' style='text-align:center'>Intelligent<br>Systems Lab</div>", unsafe_allow_html=True)
    st.markdown("<hr style='border-color:#8AA4B8;margin:14px 0'>", unsafe_allow_html=True)
    st.markdown("<div class='brand-sub'>EB4504 – Fundamentals of Intelligent Systems</div>", unsafe_allow_html=True)
    st.write("")
    st.radio(
        "NAVIGATION",
        ["Overview", "Fuzzy Logic"],
        index=1,
        key="navigation",
        label_visibility="collapsed",
        disabled=True,
    )
    st.markdown("<div style='height:30vh'></div>", unsafe_allow_html=True)
    st.markdown("<hr style='border-color:#8AA4B8'>", unsafe_allow_html=True)
    st.markdown(
        "<div class='brand-sub'>Biomedical Engineering Department<br>Institut Teknologi Sepuluh Nopember</div>",
        unsafe_allow_html=True,
    )

# ----------------------------- Header ----------------------------------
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

# State initialization.
if "temperature" not in st.session_state:
    st.session_state.temperature = 32.9
if "humidity" not in st.session_state:
    st.session_state.humidity = 64.0
if "fuzzy_result" not in st.session_state:
    st.session_state.fuzzy_result = None

def reset_inputs():
    # Streamlit callbacks run before the next script pass, so widget state
    # can safely be reset here.
    st.session_state.temperature = 32.9
    st.session_state.humidity = 64.0
    st.session_state.fuzzy_result = None

input_col1, input_col2, run_col, reset_col = st.columns([1.05, 1.05, 0.78, 0.58], gap="small")
with input_col1:
    temperature = st.number_input(
        "🌡️  Temperature (°C)", min_value=0.0, max_value=50.0,
        step=0.1, key="temperature",
    )
with input_col2:
    humidity = st.number_input(
        "💧  Humidity (%)", min_value=0.0, max_value=100.0,
        step=1.0, key="humidity",
    )
with run_col:
    st.write("")
    run_clicked = st.button("▶ Run Inference", type="primary", use_container_width=True)
with reset_col:
    st.write("")
    st.button("↻ Reset", on_click=reset_inputs, use_container_width=True)

if run_clicked:
    st.session_state.fuzzy_result = run_fuzzy_inference(float(temperature), float(humidity))

result = st.session_state.fuzzy_result

# ------------------------- Rule table + MF plots ------------------------
st.write("")
rule_col, temp_col, hum_col, fan_col = st.columns([1.12, 1, 1, 1], gap="small")

rule_df = pd.DataFrame(
    [
        ["FS_Slow", "FS_Slow", "FS_Med"],
        ["FS_Slow", "FS_Med", "FS_Fast"],
        ["FS_Med", "FS_Fast", "FS_Fast"],
    ],
    index=["Low", "Medium", "High"],
    columns=["Low", "Medium", "High"],
)
with rule_col:
    st.markdown("<div class='panel'>", unsafe_allow_html=True)
    st.markdown("<div class='panel-title'><span>▦</span> Fuzzy Rule Table</div>", unsafe_allow_html=True)
    st.markdown("<div style='text-align:center;background:#DDF5F1;padding:5px;border-radius:7px;font-weight:700'>Humidity</div>", unsafe_allow_html=True)
    st.dataframe(
        rule_df,
        use_container_width=True,
        height=185,
    )
    st.markdown("</div>", unsafe_allow_html=True)

with temp_col:
    st.markdown("<div class='panel'>", unsafe_allow_html=True)
    st.markdown("<div class='panel-title'><span>🌡</span> Temperature Membership Function</div>", unsafe_allow_html=True)
    fig = plot_input_membership("temperature", float(temperature) if result else None)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    st.markdown("</div>", unsafe_allow_html=True)

with hum_col:
    st.markdown("<div class='panel'>", unsafe_allow_html=True)
    st.markdown("<div class='panel-title'><span>💧</span> Humidity Membership Function</div>", unsafe_allow_html=True)
    fig = plot_input_membership("humidity", float(humidity) if result else None)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    st.markdown("</div>", unsafe_allow_html=True)

with fan_col:
    st.markdown("<div class='panel'>", unsafe_allow_html=True)
    st.markdown("<div class='panel-title'><span>❄</span> Fan Speed Membership Function</div>", unsafe_allow_html=True)
    fig = plot_input_membership("fan", None)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    st.markdown("</div>", unsafe_allow_html=True)

# ------------------------- Mamdani process ------------------------------
st.write("")
st.markdown("<div class='panel'>", unsafe_allow_html=True)
st.markdown("<div class='section-title'>▱ &nbsp; Mamdani Inference Process</div>", unsafe_allow_html=True)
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
st.markdown("</div>", unsafe_allow_html=True)

# ------------------------- Output + result + memberships ---------------
st.write("")
out_col, result_col, degree_col = st.columns([1.75, 0.85, 0.9], gap="small")

with out_col:
    st.markdown("<div class='panel'>", unsafe_allow_html=True)
    st.markdown("<div class='panel-title'><span>▥</span> Output / Inference Visualization</div>", unsafe_allow_html=True)
    fig = plot_output_membership(result)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    st.markdown("</div>", unsafe_allow_html=True)

with result_col:
    st.markdown("<div class='panel'>", unsafe_allow_html=True)
    st.markdown("<div class='result-header'>❄ &nbsp; Predicted Fan Speed</div>", unsafe_allow_html=True)
    if result is None:
        st.markdown(
            "<div class='result-value'><div class='result-caption'>Run inference to calculate</div></div>",
            unsafe_allow_html=True,
        )
        active_text = "—"
    else:
        st.markdown(
            f"<div class='result-value'><div class='result-number'>{result['crisp']:.3f}</div>"
            f"<div class='result-caption'>Fan speed (0–3 domain)</div>"
            f"<b>{result['label']}</b></div>",
            unsafe_allow_html=True,
        )
        active_text = ", ".join(str(item["rule"]) for item in result["active_rules"]) or "None"
    st.markdown(f"<div class='info-row'>▤ &nbsp; <b>Active Rules</b> &nbsp; : &nbsp; {active_text}</div>", unsafe_allow_html=True)
    st.markdown("<div class='info-row'>⚙ &nbsp; <b>Defuzzification</b> &nbsp; : &nbsp; Centroid</div>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

with degree_col:
    st.markdown("<div class='panel'>", unsafe_allow_html=True)
    st.markdown("<div class='panel-title'><span>▦</span> Input Membership Degrees</div>", unsafe_allow_html=True)
    if result is None:
        temp_values = ["—", "—", "—"]
        hum_values = ["—", "—", "—"]
    else:
        temp_values = [f"{result['temperature_membership'][name]:.3f}" for name in ["Low", "Medium", "High"]]
        hum_values = [f"{result['humidity_membership'][name]:.3f}" for name in ["Low", "Medium", "High"]]

    st.markdown(
        f"<div style='background:#DDF5F1;text-align:center;padding:6px;border-radius:7px;font-weight:700'>"
        f"Temperature ({temperature:.1f} °C)</div>",
        unsafe_allow_html=True,
    )
    st.dataframe(
        pd.DataFrame([temp_values], columns=["T_Low", "T_Medium", "T_High"]),
        hide_index=True, use_container_width=True,
    )
    st.markdown(
        f"<div style='background:#DDF5F1;text-align:center;padding:6px;border-radius:7px;font-weight:700'>"
        f"Humidity ({humidity:.1f} %)</div>",
        unsafe_allow_html=True,
    )
    st.dataframe(
        pd.DataFrame([hum_values], columns=["H_Low", "H_Medium", "H_High"]),
        hide_index=True, use_container_width=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)

# ------------------------- Detailed inference ---------------------------
if result is not None:
    st.write("")
    with st.expander("Lihat detail evaluasi seluruh 9 aturan"):
        st.dataframe(
            pd.DataFrame(result["rule_evaluations"]),
            use_container_width=True,
            hide_index=True,
        )
        st.markdown(
            f"**Hasil centroid:** {result['crisp']:.6f} pada domain fan speed 0–3. "
            f"Kategori dengan derajat keanggotaan terbesar: **{result['label']}**."
        )


# ------------------------- Rule inference tabs --------------------------
if result is not None:
    st.write("")
    st.markdown(
        "<div class='panel'>"
        "<div class='panel-title'><span>▥</span> Grafik Inferensi per Aturan (Aturan Aktif)</div>",
        unsafe_allow_html=True,
    )
    active_rules = result["active_rules"]

    if not active_rules:
        st.info("Tidak ada aturan yang aktif untuk kombinasi input ini.")
    else:
        # Each active rule gets its own tab; the three plots are shown side by side.
        tab_labels = [
            f"{item['rule']}  |  α = {item['alpha']:.2f}"
            for item in active_rules
        ]
        rule_tabs = st.tabs(tab_labels)

        for tab, item in zip(rule_tabs, active_rules):
            with tab:
                st.markdown(
                    f"**{item['rule']}** &nbsp; "
                    f"IF Temperature = **{item['temperature_set']}** "
                    f"AND Humidity = **{item['humidity_set']}** "
                    f"THEN Fan = **{item['fan_set']}** "
                    f"(α = **{item['alpha']:.2f}**)",
                    unsafe_allow_html=True,
                )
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

    st.markdown("</div>", unsafe_allow_html=True)


st.caption(
    "Metode: Mamdani Max–Min dan Centroid. Bentuk membership function mengikuti grafik IMF/OMF "
    "pada HW#1 DSC; titik breakpoint numerik merupakan pembacaan pendekatan dari grafik PDF."
)
