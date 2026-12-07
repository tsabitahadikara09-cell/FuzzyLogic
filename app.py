import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from modules.fuzzy_clustering import (
    FEATURE_LABELS,
    load_heart_disease_data,
    run_clustering,
)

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
    page_title="Dasar Sistem Cerdas | Fuzzy Logic",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------
# Global Matplotlib theme
# ---------------------------------------------------------------------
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

# ---------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp, [data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg,#071827 0%,#0A2030 58%,#0B2937 100%) !important;
    color: #E7F2F5 !important;
}
[data-testid="stHeader"] { background: rgba(7,24,39,.94) !important; }
[data-testid="stSidebar"] {
    background: linear-gradient(180deg,#061A2B 0%,#0A2B3E 100%) !important;
    border-right: 1px solid #1B5260;
}
[data-testid="stSidebar"] * { color: #EAF6F7 !important; }
[data-testid="stSidebar"] hr { border-color: #326171 !important; }
[data-testid="stSidebar"] div[role="radiogroup"] { gap: 10px; }
[data-testid="stSidebar"] div[role="radiogroup"] label {
    background:#12384F !important;border:1px solid #326174 !important;
    border-radius:10px !important;padding:10px 12px !important;min-height:42px;
}
[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
    background:linear-gradient(90deg,#079783,#087F86) !important;
    border-color:#16B6A4 !important;
}
[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child {
    display:none !important;
}

.brand-title { color:#FFFFFF; font-size:1.48rem; font-weight:800; line-height:1.15; text-align:center; }
.brand-sub { color:#B9D2DC; font-size:.84rem; line-height:1.45; }
.hero { padding:2px 0 12px; }
.hero h1 { color:#F0FAFC; font-size:clamp(1.5rem,2.4vw,2.1rem); font-weight:800; margin:0; line-height:1.15; }
.hero p { color:#A9C5D0; font-size:1rem; margin:5px 0 0; }
.section-heading { color:#EAF6F7; font-size:1.08rem; font-weight:800; margin:0 0 10px; }
.panel-heading { color:#EAF6F7; font-size:.98rem; font-weight:750; padding-bottom:8px; margin-bottom:8px; border-bottom:1px solid #244858; }
.panel-heading span { color:#42D6C2; margin-right:7px; }
.result-header { background:linear-gradient(90deg,#0D5960,#123B56); color:#F4FFFF; padding:10px 13px; border:1px solid #247A7A; border-radius:10px; font-weight:750; margin-bottom:8px; }
.result-value { background:linear-gradient(145deg,#123F4A,#104B50); border:1px solid #267B78; border-radius:12px; padding:16px 10px; text-align:center; margin-bottom:10px; }
.result-number { color:#5CE5D0; font-size:2.25rem; font-weight:800; line-height:1.1; }
.result-caption { color:#C2DCE1; font-size:.84rem; }
.info-row { background:#102B3D; border:1px solid #23485A; border-radius:9px; padding:9px 10px; margin:7px 0; color:#DDEBF0; font-size:.88rem; overflow-wrap:anywhere; }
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
[data-testid="stMetric"] { background:#102B3D; border:1px solid #285565; border-radius:10px; padding:10px 12px; }
[data-testid="stMetricLabel"] { color:#B9D2DC !important; }
[data-testid="stMetricValue"] { color:#5CE5D0 !important; }
[data-testid="stImage"] img { width:100%; }

.sidebar-kicker {
    color:#5CE5D0; font-size:.70rem; font-weight:800;
    letter-spacing:1.2px; text-transform:uppercase; margin:14px 0 7px;
}
.sidebar-card {
    background:linear-gradient(145deg,#102F43,#0D2638);
    border:1px solid #285568; border-radius:11px;
    padding:11px 12px; margin:8px 0 12px;
}
.sidebar-card-title {
    color:#F0FAFC; font-size:.88rem; font-weight:800; margin-bottom:7px;
}
.sidebar-line {
    color:#C5DCE3; font-size:.79rem; line-height:1.55;
    margin:3px 0; overflow-wrap:anywhere;
}
.sidebar-step {
    display:flex; gap:9px; align-items:flex-start;
    padding:6px 0; border-bottom:1px solid rgba(80,130,145,.22);
    color:#D8E9ED; font-size:.78rem; line-height:1.4;
}
.sidebar-step:last-child { border-bottom:0; }
.sidebar-step-no {
    color:#5CE5D0; font-weight:800; min-width:19px;
}
.sidebar-status {
    display:inline-block; padding:3px 8px; border-radius:6px;
    background:#0B514F; border:1px solid #168C80;
    color:#BFFAF0; font-size:.70rem; font-weight:800;
}
.sidebar-footer {
    color:#91AFBC; font-size:.72rem; line-height:1.5;
    border-top:1px solid #326171; padding-top:11px; margin-top:15px;
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------
# ---------------------------------------------------------------------

# ---------------------------------------------------------------------
# Fuzzy Clustering frontend helpers (all UI remains in app.py)
# ---------------------------------------------------------------------
FCM_NAVY = "#0C2233"
FCM_PANEL = "#102B3D"
FCM_TEXT = "#EAF6F7"
FCM_MUTED = "#C7DCE2"
FCM_COLORS = ["#EF4444", "#F59E0B", "#22C55E"]

@st.cache_data(show_spinner=False)
def cached_dataset():
    return load_heart_disease_data()


def plot_scatter(data, x_col, y_col, labels=None, n_clusters=3):
    fig, ax = plt.subplots(figsize=(7.0, 4.8), dpi=120)
    fig.patch.set_facecolor(FCM_NAVY)
    ax.set_facecolor(FCM_PANEL)

    if labels is None:
        ax.scatter(data[x_col], data[y_col], s=34, color="#168BD2",
                   alpha=0.9, edgecolors="none")
        title = f"Data ({FEATURE_LABELS.get(x_col, x_col)} vs {FEATURE_LABELS.get(y_col, y_col)})"
    else:
        labels = np.asarray(labels)
        for cluster in range(n_clusters):
            mask = labels == cluster
            if mask.any():
                ax.scatter(
                    data.loc[mask, x_col], data.loc[mask, y_col],
                    s=35, color=FCM_COLORS[cluster % len(FCM_COLORS)],
                    alpha=0.92, edgecolors="none", label=f"Cluster {cluster}"
                )
        ax.legend(facecolor="#0B2030", edgecolor="#426273", labelcolor=FCM_TEXT)
        title = f"Hasil Fuzzy C-Means (c = {n_clusters})"

    ax.set_title(title, color=FCM_TEXT, fontsize=11, fontweight="bold", pad=10)
    ax.set_xlabel(FEATURE_LABELS.get(x_col, x_col), color=FCM_TEXT)
    ax.set_ylabel(FEATURE_LABELS.get(y_col, y_col), color=FCM_TEXT)
    ax.tick_params(colors=FCM_MUTED)
    ax.grid(True, color="#355565", alpha=0.42)
    for spine in ax.spines.values():
        spine.set_color("#5B7D8A")
    fig.tight_layout()
    return fig


def _reset_clustering_state():
    for key in (
        "fcm_x", "fcm_y", "fcm_c", "fcm_m",
        "fcm_result", "fcm_signature"
    ):
        st.session_state.pop(key, None)


def render_clustering_page():
    st.markdown("""
    <style>
    .fc-title{color:#F0FAFC;font-size:2.1rem;font-weight:800;margin:0;line-height:1.15}
    .fc-subtitle{color:#B9D2DC;font-size:1.05rem;margin:4px 0 20px}
    .fc-section{color:#42D6C2;font-size:1.08rem;font-weight:800;margin-bottom:10px}
    .fc-chart-title{color:#EAF6F7;font-size:1rem;font-weight:750;margin-bottom:8px}
    div[data-testid="stVerticalBlockBorderWrapper"]{
      background:#0C2233!important;border:1px solid #287080!important;
      border-radius:14px;padding:12px 14px}
    div[data-testid="stTabs"] [data-baseweb="tab-list"]{
      background:#0B2030!important;border-bottom:1px solid #285061!important;gap:8px}
    div[data-testid="stTabs"] button{color:#BBD1D9!important;font-weight:700}
    div[data-testid="stTabs"] button[aria-selected="true"]{
      color:#5CE5D0!important;border-bottom-color:#20BFAE!important}
    div[data-testid="stSelectbox"] div[data-baseweb="select"]>div,
    div[data-testid="stNumberInput"] input{
      background:#102B3D!important;color:#F0FAFC!important;border-color:#326174!important}
    .stButton>button{background:#102D40!important;border:1px solid #326174!important;
      color:#EAF6F7!important;border-radius:10px;min-height:42px;font-weight:700}
    .stButton>button[kind="primary"]{
      background:linear-gradient(90deg,#079783,#087F86)!important;
      border-color:#16B6A4!important;color:#fff!important}
    </style>
    <div class="fc-title">Fuzzy Clustering</div>
    <div class="fc-subtitle">Fuzzy C-Means (FCM) pada UCI Heart Disease</div>
    """, unsafe_allow_html=True)

    try:
        df = cached_dataset()
    except Exception as exc:
        st.error(str(exc))
        st.info("Pastikan Streamlit Cloud memiliki akses internet untuk mengambil dataset UCI.")
        st.stop()

    features = ["thalach", "oldpeak", "age", "trestbps", "chol", "ca"]
    features = [f for f in features if f in df.columns]

    with st.container(border=True):
        st.markdown('<div class="fc-section">Pengaturan Clustering</div>', unsafe_allow_html=True)
        c = st.columns([1.45, 1, 1, .9, .9], gap="medium")
        with c[0]:
            st.selectbox("Dataset", ["UCI Heart Disease (Cleveland)"], key="fcm_dataset")
        with c[1]:
            x_col = st.selectbox(
                "Fitur X", features,
                index=features.index("thalach") if "thalach" in features else 0,
                format_func=lambda x: FEATURE_LABELS.get(x, x),
                key="fcm_x"
            )
        with c[2]:
            ys = [f for f in features if f != x_col]
            y_default = "oldpeak" if "oldpeak" in ys else ys[0]
            if st.session_state.get("fcm_y") not in ys:
                st.session_state["fcm_y"] = y_default
            y_col = st.selectbox(
                "Fitur Y", ys, index=ys.index(y_default),
                format_func=lambda x: FEATURE_LABELS.get(x, x),
                key="fcm_y"
            )
        with c[3]:
            n_clusters = st.number_input(
                "Jumlah Cluster (c)", min_value=2, max_value=8,
                value=3, step=1, key="fcm_c"
            )
        with c[4]:
            fuzzifier = st.number_input(
                "Fuzzifier (m)", min_value=1.1, max_value=5.0,
                value=2.0, step=0.1, key="fcm_m"
            )
        run_col, reset_col = st.columns([2, 1], gap="medium")
        with run_col:
            run = st.button("Run Clustering", type="primary", use_container_width=True)
        with reset_col:
            st.button(
                "Reset",
                use_container_width=True,
                on_click=_reset_clustering_state,
            )

    signature = (x_col, y_col, int(n_clusters), float(fuzzifier))
    if run or "fcm_result" not in st.session_state:
        try:
            with st.spinner("Menjalankan Fuzzy C-Means..."):
                st.session_state["fcm_result"] = run_clustering(
                    df, x_col, y_col, int(n_clusters), float(fuzzifier)
                )
                st.session_state["fcm_signature"] = signature
        except Exception as exc:
            st.error(f"Clustering gagal: {exc}")
            st.stop()

    result = st.session_state["fcm_result"]
    if st.session_state.get("fcm_signature") != signature:
        st.warning("Pengaturan berubah. Klik Run Clustering untuk memperbarui hasil.")
        result = None

    tab_result, tab_membership, tab_centers = st.tabs(
        ["Hasil Clustering", "Membership Matrix", "Pusat Cluster"]
    )
    with tab_result:
        if result is None:
            st.info("Klik Run Clustering untuk menghitung ulang hasil.")
        else:
            left, right = st.columns(2, gap="large")
            with left:
                with st.container(border=True):
                    st.markdown(
                        f'<div class="fc-chart-title">Data ({FEATURE_LABELS.get(x_col, x_col)} vs {FEATURE_LABELS.get(y_col, y_col)})</div>',
                        unsafe_allow_html=True
                    )
                    fig = plot_scatter(result["data"], x_col, y_col)
                    st.pyplot(fig, use_container_width=True)
                    plt.close(fig)
            with right:
                with st.container(border=True):
                    st.markdown(
                        f'<div class="fc-chart-title">Hasil Fuzzy C-Means (c = {int(n_clusters)})</div>',
                        unsafe_allow_html=True
                    )
                    fig = plot_scatter(
                        result["data"], x_col, y_col,
                        result["labels"], int(n_clusters)
                    )
                    st.pyplot(fig, use_container_width=True)
                    plt.close(fig)
            st.caption(
                f"Jumlah data: {len(result['data'])} | Iterasi: {result['iterations']} | "
                f"Objective function: {result['objective']:.5f}"
            )

    with tab_membership:
        if result is None:
            st.info("Jalankan clustering terlebih dahulu.")
        else:
            matrix = pd.DataFrame(
                result["membership"].T,
                columns=[f"Cluster {i}" for i in range(int(n_clusters))]
            )
            matrix.insert(0, "Data", np.arange(1, len(matrix) + 1))
            st.markdown("**Matriks derajat keanggotaan setiap data pada setiap cluster.**")
            st.dataframe(matrix.round(5), use_container_width=True, height=420)
            st.download_button(
                "Download Membership Matrix (CSV)",
                matrix.to_csv(index=False).encode("utf-8"),
                "fuzzy_membership_matrix.csv",
                "text/csv"
            )

    with tab_centers:
        if result is None:
            st.info("Jalankan clustering terlebih dahulu.")
        else:
            centers = pd.DataFrame(
                result["centers"],
                columns=[FEATURE_LABELS.get(x_col, x_col), FEATURE_LABELS.get(y_col, y_col)]
            )
            centers.insert(0, "Cluster", [f"Cluster {i}" for i in range(int(n_clusters))])
            st.markdown("**Koordinat pusat cluster pada skala fitur asli.**")
            st.dataframe(centers.round(4), hide_index=True, use_container_width=True)


# Sidebar navigation: only the two requested pages
# ---------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        "<div class='brand-title'>Dasar<br>Sistem Cerdas</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<div class='brand-sub' style='text-align:center;margin-top:7px;'>"
        "EB4504 – Fundamentals of Intelligent Systems</div>",
        unsafe_allow_html=True,
    )
    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown(
        "<div class='brand-sub' style='margin-bottom:12px;'>"
        "Tsabitah PMPA - 5023241047</div>",
        unsafe_allow_html=True,
    )
    selected_page = st.radio(
        "Navigasi",
        ["Fuzzy Logic", "Fuzzy Clustering"],
        index=0,
        label_visibility="collapsed",
        key="selected_page",
    )

# Both page interfaces are defined in this app.py file.
if selected_page == "Fuzzy Clustering":
    render_clustering_page()
    st.stop()

st.markdown("""
<div class="hero">
  <h1>Fuzzy Logic Controller</h1>
  <p>AC Fan Speed Prediction</p>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------
# Input controls
# ---------------------------------------------------------------------
if "temperature" not in st.session_state:
    st.session_state.temperature = 32.9
if "humidity" not in st.session_state:
    st.session_state.humidity = 64.0

def reset_inputs():
    st.session_state.temperature = 32.9
    st.session_state.humidity = 64.0

input_col1, input_col2, run_col, reset_col = st.columns([1.05, 1.05, 0.78, 0.58], gap="small")
with input_col1:
    temperature = st.number_input("Temperature (°C)", min_value=0.0, max_value=50.0, step=0.1, key="temperature")
with input_col2:
    humidity = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, step=1.0, key="humidity")
with run_col:
    st.write("")
    run_clicked = st.button("Run Inference", type="primary", use_container_width=True)
with reset_col:
    st.write("")
    st.button("Reset", on_click=reset_inputs, use_container_width=True)

try:
    result = run_fuzzy_inference(float(temperature), float(humidity))
    if run_clicked:
        st.toast("Inferensi berhasil diperbarui.")
except ValueError as exc:
    st.error(str(exc))
    st.stop()

# Three focused tabs: the duplicate overview and process-card section are removed.
tab_knowledge, tab_calculation, tab_result = st.tabs([
    "Knowledge Base & Membership Functions",
    "Perhitungan Fuzzy",
    "Hasil Inferensi",
])

# ---------------------------------------------------------------------
# TAB 1: Rule table + membership function plots (2 x 2 layout)
# ---------------------------------------------------------------------
with tab_knowledge:
    st.markdown("<div class='section-heading'>Fuzzy Rule Base</div>", unsafe_allow_html=True)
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

    # Row 1: rule table and temperature graph.
    top_left, top_right = st.columns(2, gap="medium")
    with top_left:
        with st.container(border=True):
            st.markdown("<div class='panel-heading'><span>01</span> Fuzzy Rule Table</div>", unsafe_allow_html=True)
            st.dataframe(rule_df, use_container_width=True, height=190)
    with top_right:
        with st.container(border=True):
            st.markdown("<div class='panel-heading'><span>02</span> Temperature Membership Function</div>", unsafe_allow_html=True)
            fig = plot_input_membership("temperature", float(temperature), show_input=True)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

    # Row 2: humidity and fan graphs.
    bottom_left, bottom_right = st.columns(2, gap="medium")
    with bottom_left:
        with st.container(border=True):
            st.markdown("<div class='panel-heading'><span>03</span> Humidity Membership Function</div>", unsafe_allow_html=True)
            fig = plot_input_membership("humidity", float(humidity), show_input=True)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
    with bottom_right:
        with st.container(border=True):
            st.markdown("<div class='panel-heading'><span>04</span> Fan Speed Membership Function</div>", unsafe_allow_html=True)
            fig = plot_input_membership("fan", show_input=False)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
    st.caption("Garis vertikal putus-putus menunjukkan nilai input saat ini. Rentang sumbu grafik tetap, sehingga ukuran dan skala grafik tidak berubah saat input diperbarui.")

# ---------------------------------------------------------------------
# TAB 2: Detailed Mamdani calculation
# ---------------------------------------------------------------------
with tab_calculation:
    st.markdown("<div class='section-heading'>1. Fuzzification</div>", unsafe_allow_html=True)
    fuzz_col1, fuzz_col2 = st.columns(2, gap="medium")
    with fuzz_col1:
        st.markdown("**Temperature membership degrees**")
        st.dataframe(pd.DataFrame({
            "Fuzzy Set": ["T_Low", "T_Medium", "T_High"],
            "Membership (μ)": [
                result["temperature_membership"]["Low"],
                result["temperature_membership"]["Medium"],
                result["temperature_membership"]["High"],
            ],
        }).round(4), hide_index=True, use_container_width=True)
    with fuzz_col2:
        st.markdown("**Humidity membership degrees**")
        st.dataframe(pd.DataFrame({
            "Fuzzy Set": ["H_Low", "H_Medium", "H_High"],
            "Membership (μ)": [
                result["humidity_membership"]["Low"],
                result["humidity_membership"]["Medium"],
                result["humidity_membership"]["High"],
            ],
        }).round(4), hide_index=True, use_container_width=True)

    st.markdown("<div class='section-heading'>2. Inference (Mamdani Max–Min)</div>", unsafe_allow_html=True)
    inference_rows = []
    for item in result["active_rules"]:
        inference_rows.append({
            "Rule": f"IF T_{item['temperature_set']} AND H_{item['humidity_set']} THEN FS_{item['fan_set']}",
            "α-predicate = min(μT, μH)": item["alpha"],
        })
    if inference_rows:
        st.dataframe(pd.DataFrame(inference_rows).round(4), hide_index=True, use_container_width=True)
    else:
        st.info("Tidak ada aturan aktif untuk kombinasi input ini.")
    st.latex(r"\alpha_k = \min\left(\mu_{T_i}(T),\mu_{H_j}(H)\right)")
    st.latex(r"\mu_{B^*}(z)=\max_k\left[\min\left(\alpha_k,\mu_{FS_k}(z)\right)\right]")

    with st.expander("Lihat evaluasi seluruh 9 aturan"):
        st.dataframe(pd.DataFrame(result["rule_evaluations"]).round(4), use_container_width=True, hide_index=True)

    st.markdown("<div class='section-heading'>3. Defuzzification (Centroid)</div>", unsafe_allow_html=True)
    centroid_col1, centroid_col2, centroid_col3 = st.columns(3)
    centroid_col1.metric("Luas agregasi", f"{result['area']:.6f}")
    centroid_col2.metric("Momen", f"{result['moment']:.6f}")
    centroid_col3.metric("Hasil centroid (z*)", f"{result['crisp']:.4f}")
    st.latex(r"z^*=\frac{\int \mu_C(z)\cdot z\,dz}{\int \mu_C(z)\,dz}")
    st.caption("Metode yang digunakan adalah Mamdani Max–Min untuk inferensi dan Centroid untuk defuzzifikasi.")

    st.markdown("<div class='section-heading'>Grafik Inferensi per Aturan Aktif</div>", unsafe_allow_html=True)
    active_rules = result["active_rules"]
    if active_rules:
        rule_tabs = st.tabs([f"{item['rule']} | α = {item['alpha']:.2f}" for item in active_rules])
        for rule_tab, item in zip(rule_tabs, active_rules):
            with rule_tab:
                summary_col, charts_col = st.columns([0.75, 3.0], gap="medium")
                with summary_col:
                    st.markdown(
                        f"<div class='rule-summary'><div class='rule-chip'>{item['rule']}</div>"
                        f"<div><b>IF</b> T_{item['temperature_set']}</div>"
                        f"<div><b>AND</b> H_{item['humidity_set']}</div>"
                        f"<div><b>THEN</b> FS_{item['fan_set']}</div>"
                        f"<div class='alpha-chip'>α = {item['alpha']:.3f}</div></div>",
                        unsafe_allow_html=True,
                    )
                with charts_col:
                    chart_cols = st.columns(3, gap="small")
                    for chart_col, variable in zip(chart_cols, ["temperature", "humidity", "fan"]):
                        with chart_col:
                            fig = plot_rule_inference(item, variable, float(temperature), float(humidity))
                            st.pyplot(fig, use_container_width=True)
                            plt.close(fig)
    else:
        st.info("Tidak ada grafik aturan aktif karena seluruh nilai α-predikat bernilai nol.")

# ---------------------------------------------------------------------
# TAB 3: Final inference result only
# ---------------------------------------------------------------------
with tab_result:
    st.markdown("<div class='section-heading'>Hasil Prediksi Kecepatan Kipas AC</div>", unsafe_allow_html=True)
    st.markdown(
        f"<div class='info-row'><b>Input:</b> Temperature {temperature:.1f} °C &nbsp; | &nbsp; Humidity {humidity:.1f}%</div>",
        unsafe_allow_html=True,
    )
    graph_col, output_col = st.columns([1.8, 1.0], gap="medium")
    with graph_col:
        with st.container(border=True):
            st.markdown("<div class='panel-heading'><span>01</span> Output Aggregation & Centroid</div>", unsafe_allow_html=True)
            fig = plot_output_membership(result)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
    with output_col:
        with st.container(border=True):
            st.markdown("<div class='result-header'>Predicted Fan Speed</div>", unsafe_allow_html=True)
            st.markdown(
                f"<div class='result-value'><div class='result-number'>{result['crisp']:.3f}</div>"
                f"<div class='result-caption'>Fan Speed (Centroid)</div><b>{result['label']}</b></div>",
                unsafe_allow_html=True,
            )
            active_text = ", ".join(item["rule"] for item in result["active_rules"]) or "Tidak ada"
            st.markdown(f"<div class='info-row'><b>Aturan aktif:</b><br>{active_text}</div>", unsafe_allow_html=True)
            st.markdown(f"<div class='info-row'><b>Luas agregasi:</b> {result['area']:.5f}</div>", unsafe_allow_html=True)
            st.markdown(f"<div class='info-row'><b>Momen:</b> {result['moment']:.5f}</div>", unsafe_allow_html=True)

    st.markdown("<div class='section-heading'>Derajat Keanggotaan Input</div>", unsafe_allow_html=True)
    degree_col1, degree_col2 = st.columns(2, gap="medium")
    with degree_col1:
        st.markdown(f"**Temperature: {temperature:.1f} °C**")
        st.dataframe(pd.DataFrame([result["temperature_membership"]]).rename(columns={
            "Low": "T_Low", "Medium": "T_Medium", "High": "T_High"
        }).round(3), hide_index=True, use_container_width=True)
    with degree_col2:
        st.markdown(f"**Humidity: {humidity:.1f}%**")
        st.dataframe(pd.DataFrame([result["humidity_membership"]]).rename(columns={
            "Low": "H_Low", "Medium": "H_Medium", "High": "H_High"
        }).round(3), hide_index=True, use_container_width=True)

st.caption("Metode: Mamdani Max–Min dan Centroid. Perubahan nilai temperature atau humidity akan memperbarui hasil inferensi secara otomatis.")
