import numpy as np
import pandas as pd

UCI_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "heart-disease/processed.cleveland.data"
)
COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target"
]
FEATURES = ["thalach", "oldpeak"]


def load_heart_disease_data():
    """Mengunduh dan membersihkan dataset Cleveland UCI."""
    try:
        df = pd.read_csv(
            UCI_URL,
            header=None,
            names=COLUMNS,
            na_values=["?"],
            skipinitialspace=True,
        )
    except Exception as exc:
        raise RuntimeError(
            "Dataset UCI tidak dapat diunduh. Periksa koneksi internet."
        ) from exc

    # Pastikan jumlah kolom sesuai dengan struktur dataset yang diharapkan.
    if df.empty or not set(FEATURES).issubset(df.columns):
        raise ValueError("Dataset UCI kosong atau struktur kolom tidak sesuai.")

    for col in COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=FEATURES).reset_index(drop=True)
    values = df[FEATURES].to_numpy(dtype=float)

    if df.empty or not np.isfinite(values).all():
        raise ValueError(
            "Tidak ada data valid untuk fitur Thalach dan Oldpeak."
        )
    return df


def standardize_features(data):
    """Helper opsional untuk standardisasi; tidak dipakai pada default FCM PDF."""
    x = np.asarray(data, dtype=float)
    if x.ndim != 2 or x.shape[1] != 2 or x.shape[0] < 2:
        raise ValueError(
            "Data harus memiliki minimal dua baris dan tepat dua fitur."
        )
    if not np.isfinite(x).all():
        raise ValueError("Data mengandung NaN atau infinity.")

    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std == 0] = 1.0
    return (x - mean) / std, mean, std


def _calculate_cluster_centers(x, u, fuzzifier):
    """Prosedur 2: v_ij = sum_k(u_ik^m * x_kj) / sum_k(u_ik^m)."""
    u_power = u ** fuzzifier
    denominator = u_power.sum(axis=1)

    if (
        not np.isfinite(u_power).all()
        or not np.isfinite(denominator).all()
        or np.any(denominator <= np.finfo(float).eps)
    ):
        raise RuntimeError(
            "Terjadi cluster kosong atau perhitungan pusat tidak valid. "
            "Coba jumlah cluster atau random seed lain."
        )

    centers = (u_power @ x) / denominator[:, None]
    if not np.isfinite(centers).all():
        raise RuntimeError("Perhitungan pusat cluster menghasilkan nilai tidak valid.")
    return centers


def _calculate_euclidean_distances(x, centers):
    """Prosedur 3: jarak Euclidean tiap data terhadap tiap pusat cluster."""
    differences = centers[:, None, :] - x[None, :, :]
    distances = np.sqrt(np.sum(differences ** 2, axis=2))

    if not np.isfinite(distances).all():
        raise RuntimeError(
            "Jarak Euclidean menghasilkan nilai tidak valid. "
            "Periksa skala dan nilai data."
        )
    return distances


def _update_membership(distances, fuzzifier):
    """Prosedur 3: perbarui U memakai persamaan membership FCM pada PDF.

    mu_ik = 1 / sum_j ((d_ik / d_jk) ** (2 / (m - 1))).

    distances memiliki bentuk c x n. Fungsi mengembalikan U baru
    dengan bentuk yang sama.
    """
    distances = np.asarray(distances, dtype=float)
    if distances.ndim != 2 or distances.shape[0] < 2 or distances.shape[1] < 1:
        raise ValueError("Matriks jarak harus memiliki bentuk (jumlah_cluster, jumlah_data).")
    if not np.isfinite(distances).all() or np.any(distances < 0):
        raise ValueError("Matriks jarak mengandung nilai tidak valid.")
    if not np.isfinite(fuzzifier) or fuzzifier <= 1:
        raise ValueError("Fuzzifier harus lebih besar dari 1.")

    n_clusters, n_samples = distances.shape
    updated_u = np.zeros((n_clusters, n_samples), dtype=float)
    exponent = 2.0 / (fuzzifier - 1.0)
    eps = 1e-12

    for k in range(n_samples):
        distance_column = distances[:, k]
        zero_indices = np.flatnonzero(distance_column <= eps)

        # Jika data tepat berada pada satu/lebih pusat cluster,
        # membership dibagi rata pada pusat-pusat tersebut.
        if zero_indices.size:
            updated_u[zero_indices, k] = 1.0 / zero_indices.size
            continue

        # Bentuk membership secara numerik stabil dalam domain log.
        # Ini mencegah overflow/underflow dari pangkat rasio jarak.
        log_weights = -exponent * np.log(distance_column)
        log_weights -= np.max(log_weights)
        weights = np.exp(log_weights)
        weight_sum = weights.sum()

        if not np.isfinite(weight_sum) or weight_sum <= 0:
            raise RuntimeError("Gagal memperbarui membership FCM secara numerik.")

        updated_u[:, k] = weights / weight_sum

    # Mengurangi selisih floating point agar jumlah membership per data = 1.
    column_sums = updated_u.sum(axis=0, keepdims=True)
    if np.any(column_sums <= 0) or not np.isfinite(column_sums).all():
        raise RuntimeError("Normalisasi membership menghasilkan nilai tidak valid.")
    updated_u /= column_sums

    if not np.isfinite(updated_u).all():
        raise RuntimeError("Matriks membership mengandung nilai tidak valid.")
    return updated_u


def fuzzy_c_means(
    data,
    n_clusters=3,
    fuzzifier=2.0,
    max_iter=300,
    error=1e-5,
    random_state=42,
):
    """Menjalankan FCM sesuai empat prosedur pada PDF.

    Parameters
    ----------
    data : array-like, shape (n_samples, 2)
        Data numerik dengan dua fitur.
    n_clusters : int
        Jumlah cluster, memenuhi 2 <= c < n.
    fuzzifier : float
        Pangkat fuzzy (m), harus lebih besar dari 1. Default 2.
    max_iter : int
        Batas iterasi maksimum.
    error : float
        Tolerance untuk perubahan matriks U.
    random_state : int
        Seed agar hasil dapat direproduksi.

    Returns
    -------
    dict
        centers, membership (n x c), membership_matrix (c x n),
        labels, objective_history, objective, n_iter, converged.
    """
    try:
        x = np.asarray(data, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Data harus berupa matriks numerik.") from exc

    if x.ndim != 2 or x.shape[1] != 2:
        raise ValueError(
            "FCM membutuhkan matriks data 2D dengan tepat dua fitur."
        )
    if len(x) < 3:
        raise ValueError("FCM membutuhkan minimal 3 baris data.")
    if not np.isfinite(x).all():
        raise ValueError("Data mengandung NaN atau infinity.")
    if isinstance(n_clusters, (bool, np.bool_)) or not isinstance(
        n_clusters, (int, np.integer)
    ):
        raise ValueError("Jumlah cluster harus berupa bilangan bulat.")
    if not 2 <= int(n_clusters) < len(x):
        raise ValueError(
            "Jumlah cluster harus memenuhi 2 <= c < jumlah data."
        )

    try:
        m = float(fuzzifier)
        tolerance = float(error)
    except (TypeError, ValueError) as exc:
        raise ValueError("Fuzzifier dan tolerance harus berupa angka.") from exc

    if not np.isfinite(m) or not 1.0 < m <= 5.0:
        raise ValueError("Fuzzifier harus lebih besar dari 1 dan maksimal 5.")
    if isinstance(max_iter, (bool, np.bool_)) or not isinstance(
        max_iter, (int, np.integer)
    ) or int(max_iter) < 1:
        raise ValueError("Maksimum iterasi harus berupa bilangan bulat minimal 1.")
    if not np.isfinite(tolerance) or not 0.0 < tolerance < 1.0:
        raise ValueError("Tolerance harus di antara 0 dan 1.")

    c = int(n_clusters)
    max_iter = int(max_iter)

    try:
        rng = np.random.default_rng(random_state)
    except (TypeError, ValueError) as exc:
        raise ValueError("random_state harus berupa seed yang valid.") from exc

    # PROSEDUR 1: inisialisasi U berukuran c x n.
    # Jumlah membership seluruh cluster untuk setiap data (kolom) = 1.
    u = rng.random((c, len(x)))
    u /= u.sum(axis=0, keepdims=True)

    objective_history = []
    converged = False
    centers = None

    for iteration in range(1, max_iter + 1):
        # PROSEDUR 2: hitung pusat cluster dari U saat ini.
        centers = _calculate_cluster_centers(x, u, m)

        # PROSEDUR 3: hitung jarak Euclidean lalu perbarui U.
        distances = _calculate_euclidean_distances(x, centers)
        new_u = _update_membership(distances, m)

        # Nilai fungsi objektif untuk pemantauan konvergensi.
        objective = float(np.sum((new_u ** m) * (distances ** 2)))
        if not np.isfinite(objective):
            raise RuntimeError("Objective function menghasilkan nilai tidak valid.")
        objective_history.append(objective)

        # PROSEDUR 4: cek perubahan U terhadap tolerance.
        membership_change = float(np.max(np.abs(new_u - u)))
        u = new_u

        if membership_change <= tolerance:
            converged = True
            break

    # Hitung ulang pusat agar konsisten dengan U terakhir.
    centers = _calculate_cluster_centers(x, u, m)
    final_distances = _calculate_euclidean_distances(x, centers)
    final_objective = float(np.sum((u ** m) * (final_distances ** 2)))

    if not np.isfinite(final_objective):
        raise RuntimeError("Objective function akhir tidak valid.")

    # Frontend memakai bentuk n x c untuk tabel membership.
    membership_for_frontend = u.T.copy()

    return {
        "centers": centers,
        "membership": membership_for_frontend,
        "membership_matrix": u.copy(),
        "labels": np.argmax(membership_for_frontend, axis=1),
        "objective_history": objective_history,
        "objective": final_objective,
        "n_iter": iteration,
        "converged": converged,
    }


def run_clustering(
    df,
    n_clusters=3,
    fuzzifier=2.0,
    max_iter=300,
    error=1e-5,
    random_state=42,
):
    """Jalankan FCM pada fitur Thalach dan Oldpeak.

    Fitur tidak distandardisasi secara default agar perhitungan mengikuti
    skala data asli seperti prosedur pada PDF.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input run_clustering harus berupa pandas DataFrame.")

    missing = [feature for feature in FEATURES if feature not in df.columns]
    if missing:
        raise ValueError(
            "Kolom fitur tidak ditemukan: " + ", ".join(missing)
        )

    clean = df.copy()
    for feature in FEATURES:
        clean[feature] = pd.to_numeric(clean[feature], errors="coerce")

    clean = clean.dropna(subset=FEATURES).reset_index(drop=True)
    raw = clean[FEATURES].to_numpy(dtype=float)

    if len(raw) < 3 or not np.isfinite(raw).all():
        raise ValueError(
            "Data fitur tidak cukup atau mengandung nilai tidak valid."
        )

    result = fuzzy_c_means(
        raw,
        n_clusters=n_clusters,
        fuzzifier=fuzzifier,
        max_iter=max_iter,
        error=error,
        random_state=random_state,
    )

    output = clean[FEATURES].copy()
    output["Cluster"] = result["labels"]

    cluster_count = int(n_clusters)
    for i in range(cluster_count):
        output[f"Membership C{i}"] = result["membership"][:, i]

    centers_df = pd.DataFrame(
        result["centers"],
        columns=FEATURES,
    )
    centers_df.insert(
        0,
        "Cluster",
        [f"Cluster {i}" for i in range(cluster_count)],
    )

    return {
        **result,
        "data": clean,
        "features": output,
        "centers_original": result["centers"].copy(),
        "centers_df": centers_df,
        "n_samples": len(clean),
        "mean": raw.mean(axis=0),
        "std": raw.std(axis=0),
    }
