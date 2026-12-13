"""Demo Machine Learning - Regresi, KNN, Naive Bayes (Kelompok 8)."""
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (accuracy_score, mean_absolute_error,
                             mean_squared_error, r2_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import MinMaxScaler

DATA = Path(__file__).parent / "data"
st.set_page_config(page_title="Demo Machine Learning", page_icon="📊", layout="wide")


def cari_file(nama):
    """Cari file di folder data/ tanpa peduli huruf besar/kecil."""
    for f in DATA.iterdir():
        if f.name.lower() == nama.lower():
            return f
    st.error(f"File `{nama}` tidak ditemukan di folder `data/`.")
    st.stop()


@st.cache_data
def muat(nama):
    f = cari_file(nama)
    return pd.read_excel(f) if f.suffix.lower() in (".xls", ".xlsx") else pd.read_csv(f)


# ---- konfigurasi dataset: sama persis dengan yang dipakai di notebook ----
# fitur & target diambil berdasarkan posisi kolom (iloc), seperti di notebook
CFG = {
    "Regresi": {
        "Kuat Tekan Beton (Concrete)": dict(
            file="Concrete_Data.xls", fitur=slice(0, 8), target=8, dedup=True,
            satuan="MPa", contoh=[300, 100, 50, 180, 6, 950, 780, 28]),
        "Harga Rumah": dict(
            file="DatasetHargaRumah.xlsx", fitur=slice(0, 5), target=5, dedup=False,
            satuan="juta Rupiah", contoh=[127, 3, 2, 12, 18]),
    },
    "KNN": {
        "Iris": dict(file="Iris.csv", fitur=slice(1, 5), target=5,
                     k=5, contoh=[6.0, 3.0, 4.5, 1.5]),
        "Balance Scale": dict(file="balance-scale.csv", fitur=slice(1, 5), target=0,
                              k=3, contoh=[4, 3, 2, 1]),
    },
    "Naive Bayes": {
        "Iris": dict(file="iris.csv", fitur=slice(1, 5), target=5,
                     contoh=[5.1, 3.5, 1.4, 0.2]),
        "Balance Scale": dict(file="balance-scale.csv", fitur=slice(1, 5), target=0,
                              contoh=[5, 4, 1, 2]),
    },
}


def split_xy(df, c):
    cols = list(df.columns)
    fitur = cols[c["fitur"]]
    y_col = cols[c["target"]] if c["target"] >= 0 else cols[-1]
    return df[fitur], df[y_col], fitur, y_col


def jumlah_desimal(kolom, maks=2):
    """0 jika semua nilai bilangan bulat; selain itu jumlah desimal terkecil (maks 2)."""
    for d in range(maks + 1):
        if np.allclose(kolom, kolom.round(d)):
            return d
    return maks


@st.cache_resource
def latih(algo, dataset, rasio):
    c = CFG[algo][dataset]
    df = muat(c["file"])
    if c.get("dedup"):
        df = df.drop_duplicates().reset_index(drop=True)
    X, y, fitur, y_col = split_xy(df, c)
    y = y.astype(float) if algo == "Regresi" else y.astype(str)
    Xtr, Xte, ytr, yte = train_test_split(
        X.to_numpy(dtype=float), np.asarray(y), test_size=rasio, random_state=0)
    scaler = None
    if algo == "Regresi":
        model = LinearRegression().fit(Xtr, ytr)
        p = model.predict(Xte)
        metrik = {"MAE": mean_absolute_error(yte, p),
                  "RMSE": mean_squared_error(yte, p) ** 0.5,
                  "R²": r2_score(yte, p)}
    elif algo == "KNN":
        scaler = MinMaxScaler().fit(X.to_numpy(dtype=float))  
        model = KNeighborsClassifier(n_neighbors=c["k"], metric="euclidean").fit(
            scaler.transform(Xtr), ytr)
        metrik = {"Akurasi": accuracy_score(yte, model.predict(scaler.transform(Xte)))}
    else:
        model = GaussianNB().fit(Xtr, ytr)
        metrik = {"Akurasi": accuracy_score(yte, model.predict(Xte))}
    return model, scaler, metrik, list(fitur), y_col, df


# ------------------------------- tampilan -------------------------------
st.title("📊 Demo Machine Learning")
st.caption("Kelompok 8 · Regresi Linear, K-Nearest Neighbors, dan Naive Bayes")

tab_reg, tab_knn, tab_nb = st.tabs(["📈 Regresi Linear", "🎯 KNN", "🧮 Naive Bayes"])


def halaman(algo, tab):
    with tab:
        dataset = st.selectbox("Dataset", list(CFG[algo]), key=f"ds_{algo}")
        c = CFG[algo][dataset]
        if algo == "Regresi":
            rasio = 0.2
            st.caption("Split data 80:20 (sesuai notebook).")
        else:
            label = st.radio("Skenario split (train : test)",
                             ["80:20", "70:30", "60:40"], horizontal=True, key=f"sp_{algo}")
            rasio = {"80:20": 0.2, "70:30": 0.3, "60:40": 0.4}[label]

        model, scaler, metrik, fitur, y_col, df = latih(algo, dataset, rasio)

        kiri, kanan = st.columns([3, 2], gap="large")
        with kiri:
            st.subheader("Input data baru")
            nilai = []
            grid = st.columns(2)
            X_all = df[fitur]
            for i, f in enumerate(fitur):
                kol = X_all[f].astype(float)
                lo, hi = float(kol.min()), float(kol.max())
                des = jumlah_desimal(kol)  # 0 = bilangan bulat, 1 = 0.1, 2 = 0.01
                kw = dict(label=f, help=f"Rentang di dataset: {lo:g} – {hi:g}",
                          key=f"in_{algo}_{dataset}_{f}")
                nol = 0.0 if lo >= 0 else None
                with grid[i % 2]:
                    if des == 0:
                        nilai.append(st.number_input(
                            value=int(round(np.clip(c["contoh"][i], lo, hi))), step=1,
                            min_value=0 if lo >= 0 else None, format="%d", **kw))
                    else:
                        nilai.append(st.number_input(
                            value=float(np.clip(c["contoh"][i], lo, hi)), step=10.0 ** -des,
                            min_value=nol, format=f"%.{des}f", **kw))
            jalan = st.button("Prediksi", type="primary", key=f"btn_{algo}")
        with kanan:
            st.subheader("Performa model")
            cols = st.columns(len(metrik))
            for col, (k, v) in zip(cols, metrik.items()):
                col.metric(k, f"{v:.2%}" if k == "Akurasi" else f"{v:.3f}")
            if algo == "KNN":
                st.caption(f"K = {c['k']}, jarak Euclidean, fitur diskalakan MinMax.")
            if algo == "Regresi":
                koef = pd.DataFrame({"Fitur": fitur, "Koefisien": model.coef_.ravel()})
                st.dataframe(koef, hide_index=True, width="stretch")

        if jalan:
            x = np.array([nilai])
            if scaler is not None:
                x = scaler.transform(x)
            hasil = model.predict(x)[0]
            if algo == "Regresi":
                st.success(f"Prediksi **{y_col}**: **{float(np.ravel(hasil)[0]):,.2f} {c['satuan']}**")
            else:
                st.success(f"Prediksi kelas **{y_col}**: **{hasil}**")
                if hasattr(model, "predict_proba"):
                    pr = pd.Series(model.predict_proba(x)[0], index=model.classes_, name="Probabilitas")
                    st.bar_chart(pr)

        with st.expander("Lihat dataset"):
            st.dataframe(df, width="stretch")


halaman("Regresi", tab_reg)
halaman("KNN", tab_knn)
halaman("Naive Bayes", tab_nb)
