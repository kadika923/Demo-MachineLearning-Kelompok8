"""Demo Machine Learning - Regresi Linear, KNN, dan Naive Bayes (Kelompok 8).

Aplikasi ini TIDAK melatih model. Model dilatih di notebook, disimpan ke file
.joblib (folder model/), lalu dimuat di sini untuk membuat prediksi.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import streamlit as st

MODEL_DIR = Path(__file__).parent / "model"
st.set_page_config(page_title="Demo Machine Learning", layout="wide")

# Nama file model hasil notebook, untuk tiap algoritma dan dataset
FILE_MODEL = {
    "Regresi": {
        "Kuat Tekan Beton (Concrete)": "model_regresi_concrete.joblib",
        "Harga Rumah": "model_regresi_harga_rumah.joblib",
    },
    "KNN": {
        "Iris": "model_knn_iris.joblib",
        "Balance Scale": "model_knn_balance_scale.joblib",
    },
    "Naive Bayes": {
        "Iris": {
            "GaussianNB": "model_nb_iris.joblib",
            "CategoricalNB": "model_nbcat_iris.joblib",
        },
        "Balance Scale": {
            "GaussianNB": "model_nb_balance_scale.joblib",
            "CategoricalNB": "model_nbcat_balance_scale.joblib",
        },
    },
}
LABEL_METRIK = {"R2": "R²"}


@st.cache_resource
def muat_model(nama_file):
    """Memuat model (paket) yang sudah disimpan dari notebook."""
    return joblib.load(MODEL_DIR / nama_file)


def ambil_model(nama_file):
    if not (MODEL_DIR / nama_file).exists():
        st.error(
            f"File model `{nama_file}` tidak ditemukan di folder `model/`. "
            "Jalankan notebook-nya sampai selesai, lalu salin file `.joblib` ke folder `model/`."
        )
        st.stop()
    return muat_model(nama_file)


def halaman(algo, tab):
    with tab:
        dataset = st.selectbox("Dataset", list(FILE_MODEL[algo]), key=f"ds_{algo}")
        berkas = FILE_MODEL[algo][dataset]
        if isinstance(berkas, dict):  # Naive Bayes: GaussianNB atau CategoricalNB
            jenis = st.radio("Jenis Naive Bayes", list(berkas), horizontal=True, key=f"jenis_{dataset}")
            nama_file = berkas[jenis]
        else:
            nama_file = berkas
        paket = ambil_model(nama_file)

        if paket.get("versi_sklearn") != sklearn.__version__:
            st.warning(
                f"Model dilatih dengan scikit-learn {paket.get('versi_sklearn')}, "
                f"sedangkan aplikasi memakai {sklearn.__version__}. "
                "Samakan versi di requirements.txt agar hasilnya sama dengan notebook."
            )

        scaler = paket.get("scaler")
        diskret = None
        if algo == "Regresi":
            model = paket["model"]
            metrik = paket["metrik"]
            st.caption("Model dimuat dari notebook regresi (split 80:20).")
        else:
            label = st.radio("Skenario split (train : test)", list(paket["skenario"]),
                             horizontal=True, key=f"sp_{algo}")
            sk = paket["skenario"][label]
            diskret = sk.get("diskretisasi")
            model = sk["model"]
            metrik = {"Akurasi": sk["akurasi"]}
            k_pilih = k_terbaik = None
            if "per_k" in sk:
                # Model untuk K = 1..20 sudah dilatih di notebook; di sini hanya memilih salah satunya.
                per_k = sk["per_k"]
                k_terbaik = max(per_k, key=lambda k: (per_k[k]["akurasi"], -k))
                k_pilih = st.slider("Nilai K (jumlah tetangga)", min(per_k), max(per_k),
                                    int(paket["k"]), key=f"k_{dataset}")
                model = per_k[k_pilih]["model"]
                metrik = {"Akurasi": per_k[k_pilih]["akurasi"]}

        fitur, lo_all, hi_all = paket["fitur"], paket["min"], paket["max"]
        med_all, des_all = paket["median"], paket["desimal"]

        kiri, kanan = st.columns([3, 2], gap="large")
        with kiri:
            st.subheader("Input data baru")
            nilai = []
            grid = st.columns(2)
            for i, f in enumerate(fitur):
                lo, hi, des = lo_all[i], hi_all[i], des_all[i]
                kw = dict(label=f, help=f"Rentang di dataset: {lo:g} – {hi:g}",
                          key=f"in_{algo}_{dataset}_{f}")
                with grid[i % 2]:
                    if des == 0:
                        nilai.append(st.number_input(
                            value=int(round(med_all[i])), step=1,
                            min_value=0 if lo >= 0 else None, format="%d", **kw))
                    else:
                        nilai.append(st.number_input(
                            value=float(round(med_all[i], des)), step=10.0 ** -des,
                            min_value=0.0 if lo >= 0 else None, format=f"%.{des}f", **kw))
            jalan = st.button("Prediksi", type="primary", key=f"btn_{algo}")
        with kanan:
            st.subheader("Performa model")
            kolom = st.columns(len(metrik))
            for col, (k, v) in zip(kolom, metrik.items()):
                col.metric(LABEL_METRIK.get(k, k), f"{v:.2%}" if k == "Akurasi" else f"{v:.3f}")
            if algo == "KNN":
                k_tampil = k_pilih or paket["k"]
                st.caption(f"K = {k_tampil}, jarak Euclidean, fitur diskalakan MinMax.")
                if k_terbaik:
                    st.caption(f"K terbaik di skenario {label}: K = {k_terbaik} "
                               f"(akurasi {per_k[k_terbaik]['akurasi']:.2%}).")
            if algo == "Naive Bayes":
                if paket.get("catatan"):
                    st.caption(paket["catatan"])
                banding = [f"{j}: {ambil_model(f)['skenario'][label]['akurasi']:.2%}"
                           for j, f in berkas.items()]
                st.caption(f"Perbandingan akurasi skenario {label}  ·  " + "  ·  ".join(banding))
            if algo == "Regresi":
                koef = pd.DataFrame({"Fitur": fitur, "Koefisien": model.coef_.ravel()})
                st.dataframe(koef, hide_index=True, width="stretch")

        if jalan:
            x = np.array([nilai], dtype=float)
            if scaler is not None:                 # KNN: skala MinMax
                x = scaler.transform(x)
            if diskret is not None:                # CategoricalNB Iris: diskretisasi
                x = diskret.transform(x).astype(int)
            if paket.get("geser"):                 # CategoricalNB Balance Scale: nilai 1..5 -> 0..4
                x = (x - paket["geser"]).astype(int)
            hasil = model.predict(x)[0]
            target = paket["target"]
            if algo == "Regresi":
                st.success(f"Prediksi **{target}**: **{float(np.ravel(hasil)[0]):,.2f} {paket['satuan']}**")
            else:
                st.success(f"Prediksi kelas **{target}**: **{hasil}**")
                if hasattr(model, "predict_proba"):
                    pr = pd.Series(model.predict_proba(x)[0], index=model.classes_, name="Probabilitas")
                    st.bar_chart(pr)

        if "data" in paket:
            with st.expander("Lihat dataset"):
                st.dataframe(pd.DataFrame(paket["data"]), width="stretch")


st.title("Demo Machine Learning")
st.caption("Kelompok 8 · Regresi Linear, K-Nearest Neighbors, dan Naive Bayes")

tab_reg, tab_knn, tab_nb = st.tabs(["Regresi Linear", "KNN", "Naive Bayes"])
halaman("Regresi", tab_reg)
halaman("KNN", tab_knn)
halaman("Naive Bayes", tab_nb)
