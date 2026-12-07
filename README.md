# Fuzzy Logic Controller – AC Fan Speed Prediction

## Struktur project

```text
.
├── main.py
├── modules/
│   ├── __init__.py
│   └── fuzzy_logic.py
├── requirements.txt
└── runtime.txt
```

## Menjalankan lokal

```bash
pip install -r requirements.txt
streamlit run main.py
```

## Deploy Streamlit Community Cloud

- Repository: pilih repository project ini.
- Main file path: `main.py`
- Python version: 3.11 (runtime.txt)
- Dependencies: otomatis dari requirements.txt.

Dashboard menggunakan Mamdani max-min dan centroid. Grafik inferensi per aturan aktif ditampilkan sebagai tab terpisah.

ADD-ON FUZZY CLUSTERING

Salin:
1. modules/fuzzy_clustering.py ke folder modules/ project yang sudah ada.
2. pages/2_Fuzzy_Clustering.py ke folder pages/ project yang sudah ada.

Jangan menimpa app.py atau modules/fuzzy_logic.py.

Jika project memakai navigasi multipage bawaan Streamlit, file di folder pages akan
muncul otomatis. Jika app.py memakai navigasi manual st.navigation() atau st.radio(),
halaman perlu didaftarkan pada navigasi yang sudah ada.

Dependencies yang diperlukan: streamlit, numpy, pandas, matplotlib.
Jika sudah ada di requirements.txt, tidak perlu menambahkan package baru.

Dataset Cleveland Heart Disease diunduh dari UCI:
https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data

Fitur clustering: thalach dan oldpeak. Baris yang memiliki nilai kosong pada salah satu
fitur tersebut dihapus. Kolom diagnosis tidak dipakai dalam algoritma.

FCM melakukan standardisasi Z-score, inisialisasi membership, pembaruan pusat cluster,
pembaruan membership, lalu berhenti ketika perubahan membership lebih kecil dari
tolerance atau mencapai maksimum iterasi.

Default: c=3, m=2.0, max_iter=300, tolerance=0.00001, random_seed=42.
