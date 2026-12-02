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
