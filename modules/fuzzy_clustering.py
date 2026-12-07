"""Fuzzy C-Means backend untuk UCI Heart Disease (Cleveland)."""
import numpy as np
import pandas as pd

UCI_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
COLUMNS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
           "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target"]
FEATURES = ["thalach", "oldpeak"]


def load_heart_disease_data():
    try:
        df = pd.read_csv(UCI_URL, header=None, names=COLUMNS,
                         na_values=["?"], skipinitialspace=True)
    except Exception as exc:
        raise RuntimeError("Dataset UCI tidak dapat diunduh. Periksa koneksi internet.") from exc
    for col in COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=FEATURES).reset_index(drop=True)
    if df.empty or not np.isfinite(df[FEATURES].to_numpy(dtype=float)).all():
        raise ValueError("Tidak ada data valid untuk fitur Thalach dan Oldpeak.")
    return df


def standardize_features(data):
    x = np.asarray(data, dtype=float)
    if x.ndim != 2 or x.shape[1] != 2 or x.shape[0] < 2:
        raise ValueError("Data harus memiliki minimal dua baris dan tepat dua fitur.")
    if not np.isfinite(x).all():
        raise ValueError("Data mengandung NaN atau infinity.")
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std == 0] = 1.0
    return (x - mean) / std, mean, std


def _membership_from_distances(dist2, m):
    n, c = dist2.shape
    u = np.zeros((n, c), dtype=float)
    for i in range(n):
        zero = np.flatnonzero(dist2[i] <= 1e-12)
        if zero.size:
            u[i, zero] = 1.0 / zero.size
        else:
            w = dist2[i] ** (-1.0 / (m - 1.0))
            u[i] = w / w.sum()
    return u


def fuzzy_c_means(data, n_clusters=3, fuzzifier=2.0,
                  max_iter=300, error=1e-5, random_state=42):
    x = np.asarray(data, dtype=float)
    if x.ndim != 2 or x.shape[1] != 2 or not np.isfinite(x).all():
        raise ValueError("FCM membutuhkan matriks numerik 2D dengan dua fitur valid.")
    if not isinstance(n_clusters, int) or n_clusters < 2 or n_clusters > len(x):
        raise ValueError("Jumlah cluster harus minimal 2 dan tidak melebihi jumlah data.")
    if not 1.0 < float(fuzzifier) <= 5.0:
        raise ValueError("Fuzzifier harus lebih besar dari 1 dan maksimal 5.")
    if not isinstance(max_iter, int) or max_iter < 1:
        raise ValueError("Maksimum iterasi minimal 1.")
    if not 0.0 < float(error) < 1.0:
        raise ValueError("Tolerance harus di antara 0 dan 1.")

    rng = np.random.default_rng(random_state)
    u = rng.random((len(x), n_clusters))
    u /= u.sum(axis=1, keepdims=True)
    history = []
    converged = False

    for iteration in range(1, max_iter + 1):
        um = u ** fuzzifier
        denom = um.sum(axis=0)
        if np.any(denom <= np.finfo(float).eps):
            raise RuntimeError("Terjadi cluster kosong. Coba random seed lain.")
        centers = (um.T @ x) / denom[:, None]
        delta = x[:, None, :] - centers[None, :, :]
        dist2 = np.sum(delta ** 2, axis=2)
        new_u = _membership_from_distances(dist2, fuzzifier)
        objective = float(np.sum((new_u ** fuzzifier) * dist2))
        history.append(objective)
        change = float(np.max(np.abs(new_u - u)))
        u = new_u
        if change < error:
            converged = True
            break

    um = u ** fuzzifier
    centers = (um.T @ x) / um.sum(axis=0)[:, None]
    return {
        "centers": centers,
        "membership": u,
        "labels": np.argmax(u, axis=1),
        "objective_history": history,
        "objective": history[-1] if history else float("nan"),
        "n_iter": iteration,
        "converged": converged,
    }


def run_clustering(df, n_clusters=3, fuzzifier=2.0,
                   max_iter=300, error=1e-5, random_state=42):
    missing = [f for f in FEATURES if f not in df.columns]
    if missing:
        raise ValueError("Kolom fitur tidak ditemukan: " + ", ".join(missing))
    clean = df.dropna(subset=FEATURES).copy().reset_index(drop=True)
    raw = clean[FEATURES].to_numpy(dtype=float)
    scaled, mean, std = standardize_features(raw)
    result = fuzzy_c_means(scaled, n_clusters, fuzzifier, max_iter, error, random_state)
    centers_original = result["centers"] * std + mean

    output = clean[FEATURES].copy()
    output["Cluster"] = result["labels"]
    for i in range(n_clusters):
        output[f"Membership C{i}"] = result["membership"][:, i]

    centers_df = pd.DataFrame(centers_original, columns=FEATURES)
    centers_df.insert(0, "Cluster", [f"Cluster {i}" for i in range(n_clusters)])
    return {
        **result, "data": clean, "features": output,
        "centers_original": centers_original, "centers_df": centers_df,
        "n_samples": len(clean), "mean": mean, "std": std,
    }
