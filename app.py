import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

# Tema grafik dark navy dan teal (perhitungan fuzzy tetap menggunakan modul yang sama).
plt.rcParams.update({
    "figure.facecolor": "#0C2233",
    "axes.facecolor": "#102B3D",
    "axes.edgecolor": "#5B7D8A",
    "axes.labelcolor": "#E2F0F3",
    "axes.titlecolor": "#F0FAFC",
    "xtick.color": "#C7DCE2",
    "ytick.color": "#C7DCE2",
    "text.color": "#EAF6F7",
    "grid.color": "#355565",
    "grid.alpha": 0.45,
    "legend.facecolor": "#0B2030",
    "legend.edgecolor": "#426273",
    "savefig.facecolor": "#0C2233",
})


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
    page_title="Dasar Sistem Cerdas",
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
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .stApp, [data-testid="stAppViewContainer"] {
        background: linear-gradient(135deg, #071827 0%, #0A2030 58%, #0B2937 100%) !important;
        color: #E7F2F5 !important;
    }
    [data-testid="stHeader"] { background: rgba(7,24,39,.94) !important; }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #061A2B 0%, #0A2B3E 100%) !important;
        border-right: 1px solid #1B5260;
    }
    [data-testid="stSidebar"] * { color: #EAF6F7 !important; }
    [data-testid="stSidebar"] hr { border-color: #326171 !important; }
    .brand-title { color:#FFFFFF; font-size:1.48rem; font-weight:800; line-height:1.15; text-align:center; }
    .brand-sub { color:#B9D2DC; font-size:.84rem; line-height:1.45; }
    .hero { display:flex; align-items:center; gap:16px; padding:2px 0 12px; }
    .hero h1 { color:#F0FAFC; font-size:clamp(1.45rem,2.3vw,2rem); font-weight:800; margin:0; line-height:1.15; }
    .hero p { color:#A9C5D0; font-size:1rem; margin:4px 0 0; }
    .section-heading { color:#EAF6F7; font-size:1.08rem; font-weight:800; margin:0 0 10px; }
    .panel-heading { color:#EAF6F7; font-size:.98rem; font-weight:750; padding-bottom:8px; margin-bottom:8px; border-bottom:1px solid #244858; }
    .panel-heading span { color:#42D6C2; margin-right:7px; }
    .step-card { background:linear-gradient(145deg,#103B46,#102C40); border:1px solid #28636B; border-radius:12px; padding:12px; min-height:112px; height:100%; }
    .step-number { display:inline-flex; align-items:center; justify-content:center; width:27px; height:27px; border-radius:50%; color:#06232D; background:#45D6C1; font-weight:800; margin-right:7px; }
    .step-heading { color:#EAF6F7; font-weight:750; }
    .step-desc { color:#C0D5DC; font-size:.80rem; line-height:1.4; margin:7px 0 0 34px; }
    .result-header { background:linear-gradient(90deg,#0D5960,#123B56); color:#F4FFFF; padding:10px 13px; border:1px solid #247A7A; border-radius:10px; font-weight:750; margin-bottom:8px; }
    .result-value { background:linear-gradient(145deg,#123F4A,#104B50); border:1px solid #267B78; border-radius:12px; padding:14px 8px; text-align:center; margin-bottom:9px; }
    .result-number { color:#5CE5D0; font-size:2.25rem; font-weight:800; line-height:1.1; }
    .result-caption { color:#C2DCE1; font-size:.84rem; }
    .info-row { background:#102B3D; border:1px solid #23485A; border-radius:9px; padding:9px 10px; margin:6px 0; color:#DDEBF0; font-size:.88rem; }
    .rule-summary { background:linear-gradient(145deg,#103B46,#102C40); border:1px solid #28636B; border-radius:12px; padding:14px; height:100%; color:#EAF6F7; }
    .rule-chip { display:inline-block; background:#0D9488; color:#FFFFFF; border-radius:7px; padding:4px 10px; font-weight:800; margin-bottom:8px; }
    .alpha-chip { display:inline-block; background:#0B2638; border:1px solid #327B7D; border-radius:7px; color:#DDFBFA; font-weight:800; padding:5px 9px; margin-top:8px; }
    div[data-testid="stVerticalBlockBorderWrapper"] { background:#0C2233 !important; border:1px solid #24485A !important; border-radius:14px; padding:12px 13px; box-shadow:0 5px 18px rgba(0,0,0,.16); }
    div[data-testid="stTabs"] [data-baseweb="tab-list"] { background:#0B2030 !important; border-bottom:1px solid #285061 !important; gap:8px; }
    div[data-testid="stTabs"] button { color:#BBD1D9 !important; font-weight:700; }
    div[data-testid="stTabs"] button[aria-selected="true"] { color:#5CE5D0 !important; border-bottom-color:#20BFAE !important; }
    .stButton > button { background:#102D40 !important; border:1px solid #326174 !important; color:#EAF6F7 !important; border-radius:10px; min-height:42px; font-weight:700; }
    .stButton > button[kind="primary"] { background:linear-gradient(90deg,#079783,#087F86) !important; border-color:#16B6A4 !important; color:#FFFFFF !important; }
    div[data-testid="stNumberInput"] input { background:#102B3D !important; color:#F0FAFC !important; border-color:#326174 !important; font-weight:650; }
    div[data-testid="stNumberInput"] button { background:#12384A !important; color:#DFFBFA !important; border-color:#326174 !important; }
    [data-testid="stDataFrame"] { background:#102B3D !important; border:1px solid #294F60 !important; border-radius:9px; overflow:hidden; }
    [data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li, label, .stCaption { color:#D7E7EC !important; }
    .small-note { color:#9BB8C4 !important; font-size:.80rem; }
    [data-testid="stAlert"] { background:#102F40 !important; color:#EAF6F7 !important; border:1px solid #28636B !important; }
    [data-testid="stDataFrame"] * { color:#E4F0F3 !important; }
    [style*="#DDF5F1"], [style*="#E5F7F4"], [style*="#F0F5FA"] {
        background:#123F49 !important;
        color:#EAF6F7 !important;
    }
    [data-testid="stMetric"] {
        background:#102B3D;
        border:1px solid #285565;
        border-radius:10px;
        padding:10px 12px;
    }
    [data-testid="stMetricLabel"] { color:#B9D2DC !important; }
    [data-testid="stMetricValue"] { color:#5CE5D0 !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        "<div class='brand-title'>Dasar<br>Sistem Cerdas</div>",
        unsafe_allow_html=True,
    )
    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown(
        "<div class='brand-sub'>Tsabitah PMPA - 5023241047</div>",
        unsafe_allow_html=True,
    )
    st.write("")
    st.markdown(
        """
        <div style="padding:9px 12px;border:1px solid #55738B;border-radius:10px;
                    background:#1B405D;font-weight:700;margin-bottom:8px">
             Overview
        </div>
        <div style="padding:10px 12px;border-radius:10px;
                    background:#079783;font-weight:800">
             Fuzzy Logic
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("<div style='height:28vh'></div>", unsafe_allow_html=True)
    st.markdown("<hr>", unsafe_allow_html=True)

# ---------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
      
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
        " Temperature (°C)",
        min_value=0.0,
        max_value=50.0,
        step=0.1,
        key="temperature",
    )
with input_col2:
    humidity = st.number_input(
        " Humidity (%)",
        min_value=0.0,
        max_value=100.0,
        step=1.0,
        key="humidity",
    )
with run_col:
    st.write("")
    run_clicked = st.button(
        "Run Inference", type="primary", use_container_width=True
    )
with reset_col:
    st.write("")
    st.button("Reset", on_click=reset_inputs, use_container_width=True)

# Always calculate for the currently displayed inputs. This ensures the
# active-rule tabs are visible on first load and update when inputs change.
try:
    result = run_fuzzy_inference(float(temperature), float(humidity))
    if run_clicked:
        st.toast("Inferensi berhasil diperbarui.")
except ValueError as exc:
    st.error(str(exc))
    st.stop()

# Tab 1 — Knowledge Base
tab_knowledge, tab_calculation, tab_dashboard = st.tabs([
    "Knowledge Base",
    "Perhitungan Fuzzy",
    "Hasil Inferensi",
])

with tab_knowledge:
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
                "<div class='panel-heading'><span> Fuzzy Rule Table</div>",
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
                "<div class='panel-heading'><span> Temperature Membership Function</div>",
                unsafe_allow_html=True,
            )
            fig = plot_input_membership("temperature", float(temperature))
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

    with hum_col:
        with st.container(border=True):
            st.markdown(
                "<div class='panel-heading'><span> Humidity Membership Function</div>",
                unsafe_allow_html=True,
            )
            fig = plot_input_membership("humidity", float(humidity))
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

    with fan_col:
        with st.container(border=True):
            st.markdown(
                "<div class='panel-heading'><span> Fan Speed Membership Function</div>",
                unsafe_allow_html=True,
            )
            fig = plot_input_membership("fan")
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)


with tab_calculation:
    st.markdown("<div class='section-heading'>Grafik Inferensi per Aturan</div>",
                unsafe_allow_html=True)
    # ---------------------------------------------------------------------
    # Per-rule inference plots: one tab per active rule, never stacked together
    # ---------------------------------------------------------------------
    st.write("")
    with st.container(border=True):
        st.markdown(
            "<div class='section-heading'> &nbsp; Grafik Inferensi per Aturan (Aturan Aktif)</div>",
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
    st.markdown("---")
    st.markdown("<div class='section-heading'>1. Fuzzification</div>",
                unsafe_allow_html=True)
    fuzz_col1, fuzz_col2 = st.columns(2, gap="medium")
    with fuzz_col1:
        st.markdown("**Temperature membership degrees**")
        st.dataframe(
            pd.DataFrame({
                "Fuzzy Set": ["T_Low", "T_Medium", "T_High"],
                "Membership (μ)": [
                    result["temperature_membership"]["Low"],
                    result["temperature_membership"]["Medium"],
                    result["temperature_membership"]["High"],
                ],
            }).round(4),
            hide_index=True, use_container_width=True
        )
    with fuzz_col2:
        st.markdown("**Humidity membership degrees**")
        st.dataframe(
            pd.DataFrame({
                "Fuzzy Set": ["H_Low", "H_Medium", "H_High"],
                "Membership (μ)": [
                    result["humidity_membership"]["Low"],
                    result["humidity_membership"]["Medium"],
                    result["humidity_membership"]["High"],
                ],
            }).round(4),
            hide_index=True, use_container_width=True
        )

    st.markdown("<div class='section-heading'>2. Inference (Mamdani Max–Min)</div>",
                unsafe_allow_html=True)
    if result["active_rules"]:
        inference_rows = []
        for item in result["active_rules"]:
            inference_rows.append({
                "Rule": (
                    f"IF T_{item['temperature_set']} AND "
                    f"H_{item['humidity_set']} THEN FS_{item['fan_set']}"
                ),
                "α-predicate = min(μT, μH)": item["alpha"],
            })
        st.dataframe(
            pd.DataFrame(inference_rows).round(4),
            hide_index=True, use_container_width=True
        )
    else:
        st.info("Tidak ada aturan aktif untuk kombinasi input ini.")

    st.markdown(
        r"\[\mu_{B^*}(z)=\max_k\left[\min\left(\mu_{A_1^k}(x),\mu_{A_2^k}(y)\right)\right]\]"
    )

    st.markdown("<div class='section-heading'>3. Defuzzification (Centroid)</div>",
                unsafe_allow_html=True)
    centroid_col1, centroid_col2, centroid_col3 = st.columns(3)
    centroid_col1.metric("Luas agregasi", f"{result['area']:.6f}")
    centroid_col2.metric("Momen", f"{result['moment']:.6f}")
    centroid_col3.metric("Hasil centroid (z*)", f"{result['crisp']:.4f}")
    st.markdown(
        r"\[z^*=\frac{\int \mu_C(z)\cdot z\,dz}{\int \mu_C(z)\,dz}\]"
    )

with tab_dashboard:
    st.markdown("<div class='section-heading'>Mamdani Inference Process</div>",
                unsafe_allow_html=True)
    # ---------------------------------------------------------------------
    # Mamdani process
    # ---------------------------------------------------------------------
    st.write("")
    with st.container(border=True):
        st.markdown(
            "<div class='section-heading'> &nbsp; Mamdani Inference Process</div>",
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
                "<div class='panel-heading'><span> Output / Inference Visualization</div>",
                unsafe_allow_html=True,
            )
            fig = plot_output_membership(result)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

    with result_col:
        with st.container(border=True):
            st.markdown(
                "<div class='result-header'> Predicted Fan Speed</div>",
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
                f"<div class='info-row'> <b>Active Rules</b> : {active_text}</div>",
                unsafe_allow_html=True,
            )
            st.markdown(
                "<div class='info-row'> <b>Defuzzification</b> : Centroid</div>",
                unsafe_allow_html=True,
            )

    with degree_col:
        with st.container(border=True):
            st.markdown(
                "<div class='panel-heading'><span> Input Membership Degrees</div>",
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


    st.markdown("---")
    st.markdown("<div class='section-heading'>Knowledge Base Overview</div>",
                unsafe_allow_html=True)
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
                "<div class='panel-heading'><span> Fuzzy Rule Table</div>",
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
                "<div class='panel-heading'><span> Temperature Membership Function</div>",
                unsafe_allow_html=True,
            )
            fig = plot_input_membership("temperature", float(temperature))
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

    with hum_col:
        with st.container(border=True):
            st.markdown(
                "<div class='panel-heading'><span> Humidity Membership Function</div>",
                unsafe_allow_html=True,
            )
            fig = plot_input_membership("humidity", float(humidity))
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

    with fan_col:
        with st.container(border=True):
            st.markdown(
                "<div class='panel-heading'><span> Fan Speed Membership Function</div>",
                unsafe_allow_html=True,
            )
            fig = plot_input_membership("fan")
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)


st.caption(
    "Metode: Mamdani Max–Min dan Centroid. Input diperbarui secara langsung."
)
