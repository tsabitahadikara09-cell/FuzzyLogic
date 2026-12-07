"""Halaman frontend Fuzzy C-Means untuk Streamlit."""
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from modules.fuzzy_clustering import load_heart_disease_data, run_clustering

st.set_page_config(page_title="Fuzzy Clustering | Heart Disease", layout="wide")

st.markdown("""
<style>
.stApp { background:#0B1F2D; color:#E7F1F5; }
[data-testid="stHeader"] { background:rgba(11,31,45,.95); }
[data-testid="stSidebar"] { background:#102B3D; }
h1,h2,h3,p,label,.stMarkdown { color:#E7F1F5; }
div[data-testid="stMetric"] { background:#123447; border:1px solid #28586A;
padding:14px; border-radius:10px; }
div[data-testid="stMetric"] label { color:#AFC7D2; }
div[data-testid="stMetricValue"] { color:#55D6C2; }
.stButton>button { background:#078F83; color:white; border:1px solid #21B5A5;
border-radius:8px; min-height:42px; font-weight:600; }
.stButton>button:hover { background:#08796F; color:white; }
</style>
""", unsafe_allow_html=True)

st.title("Fuzzy C-Means Clustering")
st.caption("UCI Heart Disease Dataset — Thalach vs Oldpeak")
st.write("Pengelompokan data 2D menggunakan Fuzzy C-Means (FCM).")

@st.cache_data(show_spinner=False)
def get_data():
    return load_heart_disease_data()

try:
    with st.spinner("Memuat dataset UCI Heart Disease..."):
        df = get_data()
except Exception as exc:
    st.error(str(exc))
    st.info("Periksa koneksi internet Streamlit Cloud, lalu muat ulang halaman.")
    st.stop()

with st.sidebar:
    st.subheader("FCM Parameters")
    c = st.slider("Jumlah cluster (c)", 2, 8, 3)
    m = st.slider("Fuzzifier (m)", 1.1, 3.0, 2.0, 0.1)
    max_iter = st.number_input("Maksimum iterasi", 10, 2000, 300, 10)
    tol = st.number_input("Tolerance", 0.000001, 0.01, 0.00001, format="%.6f")
    seed = st.number_input("Random seed", 0, 999999, 42)
    run = st.button("Run FCM Clustering", use_container_width=True)

a, b, d = st.columns(3)
a.metric("Jumlah data valid", f"{len(df):,}")
b.metric("Fitur X1", "Thalach")
d.metric("Fitur X2", "Oldpeak")

with st.expander("Informasi dataset dan fitur"):
    st.write("Thalach adalah maximum heart rate achieved.")
    st.write("Oldpeak adalah ST depression induced by exercise relative to rest.")
    st.write("Sumber: UCI Heart Disease — https://archive.ics.uci.edu/dataset/45/heart+disease")
    st.write("Kolom diagnosis tidak digunakan sebagai input maupun target clustering.")

signature = (int(c), float(m), int(max_iter), float(tol), int(seed))
if "fcm_result" not in st.session_state or st.session_state.get("fcm_signature") != signature or run:
    try:
        with st.spinner("Menjalankan iterasi Fuzzy C-Means..."):
            st.session_state.fcm_result = run_clustering(
                df, int(c), float(m), int(max_iter), float(tol), int(seed)
            )
            st.session_state.fcm_signature = signature
    except Exception as exc:
        st.error(f"Clustering gagal: {exc}")
        st.stop()

res = st.session_state.fcm_result
palette = ["#F04452", "#F5A623", "#22B45A", "#3B9EEA",
           "#A879E8", "#22C6C6", "#E879B5", "#B7C34A"]

col1, col2 = st.columns(2, gap="large")

def style_axis(fig, ax):
    fig.patch.set_facecolor("#0B1F2D")
    ax.set_facecolor("#102B3D")
    ax.tick_params(colors="#D6E5EB")
    ax.xaxis.label.set_color("#E7F1F5")
    ax.yaxis.label.set_color("#E7F1F5")
    ax.title.set_color("#E7F1F5")
    ax.grid(True, alpha=0.22, color="#AFC7D2")
    for spine in ax.spines.values():
        spine.set_color("#6D8A98")

with col1:
    st.subheader("Data sebelum clustering")
    fig1, ax1 = plt.subplots(figsize=(7.2, 5.2), dpi=120)
    style_axis(fig1, ax1)
    ax1.scatter(df["thalach"], df["oldpeak"], color="#36A9E1", alpha=.8, s=35)
    ax1.set_title("Original Heart Disease Data")
    ax1.set_xlabel("Thalach (maximum heart rate)")
    ax1.set_ylabel("Oldpeak (ST depression)")
    fig1.tight_layout()
    st.pyplot(fig1, use_container_width=True)
    plt.close(fig1)

with col2:
    st.subheader("Hasil FCM Clustering")
    fig2, ax2 = plt.subplots(figsize=(7.2, 5.2), dpi=120)
    style_axis(fig2, ax2)
    labels = res["labels"]
    for idx in range(int(c)):
        mask = labels == idx
        ax2.scatter(
            res["data"].loc[mask, "thalach"],
            res["data"].loc[mask, "oldpeak"],
            color=palette[idx], alpha=.82, s=35, label=f"Cluster {idx}"
        )
    centers = res["centers_original"]
    ax2.scatter(centers[:, 0], centers[:, 1], marker="X", s=210,
                c="white", edgecolors="#0B1F2D", linewidths=1.2,
                label="Cluster Centers", zorder=5)
    ax2.set_title("FCM Clustering")
    ax2.set_xlabel("Thalach (maximum heart rate)")
    ax2.set_ylabel("Oldpeak (ST depression)")
    ax2.legend(facecolor="#16384A", edgecolor="#426273", labelcolor="#E7F1F5")
    fig2.tight_layout()
    st.pyplot(fig2, use_container_width=True)
    plt.close(fig2)

st.subheader("Ringkasan hasil")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Jumlah cluster", str(c))
m2.metric("Iterasi", str(res["n_iter"]))
m3.metric("Fuzzifier", f"{m:.1f}")
m4.metric("Objective function", f"{res['objective']:.4f}")

if res["converged"]:
    st.success("FCM mencapai konvergensi berdasarkan tolerance.")
else:
    st.warning("Maksimum iterasi tercapai sebelum memenuhi tolerance.")

st.subheader("Cluster Centers")
st.dataframe(
    res["centers_df"].style.format({"thalach": "{:.3f}", "oldpeak": "{:.3f}"}),
    use_container_width=True, hide_index=True
)

st.subheader("Jumlah data per cluster")
counts = np.bincount(res["labels"], minlength=int(c))
count_cols = st.columns(int(c))
for idx, column in enumerate(count_cols):
    column.metric(f"Cluster {idx}", f"{counts[idx]} data")

st.subheader("Derajat keanggotaan (Membership)")
st.caption("Jumlah derajat keanggotaan setiap baris adalah 1. Label cluster pada grafik ditentukan dari membership terbesar.")
membership_cols = [f"Membership C{i}" for i in range(int(c))]
preview = res["features"][["thalach", "oldpeak", "Cluster"] + membership_cols].head(15)
st.dataframe(
    preview.style.format(
        {**{name: "{:.4f}" for name in membership_cols},
         "thalach": "{:.1f}", "oldpeak": "{:.2f}"}
    ),
    use_container_width=True, hide_index=True
)

with st.expander("Riwayat objective function"):
    fig3, ax3 = plt.subplots(figsize=(8, 3.2), dpi=120)
    style_axis(fig3, ax3)
    ax3.plot(range(1, len(res["objective_history"]) + 1),
             res["objective_history"], color="#43D6C3", linewidth=2)
    ax3.set_xlabel("Iterasi")
    ax3.set_ylabel("Objective function")
    fig3.tight_layout()
    st.pyplot(fig3, use_container_width=True)
    plt.close(fig3)

csv = res["features"].to_csv(index=False).encode("utf-8")
st.download_button("Download hasil clustering (CSV)", csv,
                   "fuzzy_c_means_heart_disease_results.csv", "text/csv")

st.caption("FCM adalah metode unsupervised clustering. Nomor cluster bukan kategori diagnosis medis. Aplikasi ini untuk pembelajaran, bukan alat diagnosis.")
