"""
Demo Web - Prediksi Kelayakan Air Minum (Water Potability)
Metode utama : Random Forest Classifier
Baseline     : Logistic Regression
Dataset      : water_potability.csv (3276 baris, 9 fitur, target: Potability)

Cara menjalankan:
    pip install -r requirements.txt
    streamlit run app.py

Catatan reproducibility:
- Semua proses acak memakai RANDOM_STATE = 42.
- Imputasi (dan penskalaan pada baseline) berada DI DALAM Pipeline, sehingga
  nilainya dipelajari dari data latih saja (tidak ada data leakage), juga
  saat validasi silang pada GridSearchCV.
- Model terlatih disimpan ke model_rf.joblib. Hapus file itu untuk melatih ulang.
"""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# --------------------------------------------------------------------------
# Konfigurasi
# --------------------------------------------------------------------------
RANDOM_STATE = 42
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "water_potability.csv"
MODEL_PATH = BASE_DIR / "model_rf.joblib"
TARGET = "Potability"

# Deskripsi fitur (sesuai data dictionary dataset)
FEATURE_INFO = {
    "ph": ("pH", "Tingkat keasaman/kebasaan air (skala 0-14)", "", 0.1),
    "Hardness": ("Kesadahan (Hardness)", "Kapasitas air mengendapkan sabun (kalsium & magnesium)", "mg/L", 1.0),
    "Solids": ("Padatan terlarut (TDS)", "Total padatan terlarut dalam air", "ppm", 100.0),
    "Chloramines": ("Kloramin", "Konsentrasi kloramin sebagai disinfektan", "ppm", 0.1),
    "Sulfate": ("Sulfat", "Konsentrasi sulfat terlarut", "mg/L", 1.0),
    "Conductivity": ("Konduktivitas", "Daya hantar listrik air", "μS/cm", 1.0),
    "Organic_carbon": ("Karbon organik", "Total karbon organik (TOC)", "ppm", 0.1),
    "Trihalomethanes": ("Trihalometana (THM)", "Senyawa hasil samping klorinasi", "μg/L", 1.0),
    "Turbidity": ("Kekeruhan (Turbidity)", "Ukuran kandungan partikel tersuspensi", "NTU", 0.1),
}
FEATURES = list(FEATURE_INFO.keys())
# Fitur yang memiliki data hilang pada dataset asli
FEATURES_WITH_NAN = ["ph", "Sulfate", "Trihalomethanes"]

PARAM_GRID = {
    "clf__n_estimators": [100, 200],
    "clf__max_depth": [None, 10, 20],
    "clf__min_samples_leaf": [1, 2],
}


# --------------------------------------------------------------------------
# Data & model
# --------------------------------------------------------------------------
@st.cache_data
def load_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        st.error(
            f"File `{DATA_PATH.name}` tidak ditemukan. "
            "Letakkan water_potability.csv di folder yang sama dengan app.py."
        )
        st.stop()
    return pd.read_csv(DATA_PATH)


def split_data(df: pd.DataFrame):
    X = df[FEATURES]
    y = df[TARGET]
    return train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )


def compute_metrics(model, X_test, y_test) -> dict:
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    return {
        "Akurasi": accuracy_score(y_test, y_pred),
        "Presisi": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1": f1_score(y_test, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, y_proba),
    }


def train_and_save(df: pd.DataFrame) -> dict:
    """Latih Random Forest (grid search + CV) dan baseline, lalu simpan."""
    X_train, X_test, y_train, y_test = split_data(df)

    # Baseline: Logistic Regression (impute -> scale -> LR)
    baseline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]
    )
    baseline.fit(X_train, y_train)

    # Model utama: Random Forest (impute -> RF), tuning dengan Stratified 5-fold CV
    rf_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)),
        ]
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    search = GridSearchCV(
        rf_pipe, PARAM_GRID, scoring="f1", cv=cv, n_jobs=-1, refit=True
    )
    search.fit(X_train, y_train)

    artifact = {
        "rf": search.best_estimator_,
        "baseline": baseline,
        "best_params": search.best_params_,
        "best_cv_f1": float(search.best_score_),
        "metrics_rf": compute_metrics(search.best_estimator_, X_test, y_test),
        "metrics_lr": compute_metrics(baseline, X_test, y_test),
        "n_train": len(X_train),
        "n_test": len(X_test),
        "feature_medians": X_train.median().to_dict(),
    }
    joblib.dump(artifact, MODEL_PATH)
    return artifact


@st.cache_resource(show_spinner=False)
def get_artifact() -> dict:
    df = load_data()
    if MODEL_PATH.exists():
        try:
            return joblib.load(MODEL_PATH)
        except Exception:
            # Versi scikit-learn berbeda / file rusak -> latih ulang
            pass
    with st.spinner("Melatih model untuk pertama kali (grid search + CV)..."):
        return train_and_save(df)


# --------------------------------------------------------------------------
# Halaman
# --------------------------------------------------------------------------
def page_predict(art: dict, df: pd.DataFrame):
    st.subheader("Prediksi Kelayakan Air Minum")
    st.write(
        "Masukkan hasil pengukuran kualitas air. Untuk parameter yang tidak "
        "diukur, centang **Tidak diketahui**: nilai tersebut akan diimputasi "
        "dengan median data latih oleh pipeline model."
    )

    medians = art["feature_medians"]
    values = {}
    cols = st.columns(3)
    for i, feat in enumerate(FEATURES):
        label, desc, unit, step = FEATURE_INFO[feat]
        lo, hi = float(df[feat].min()), float(df[feat].max())
        with cols[i % 3]:
            title = f"{label} ({unit})" if unit else label
            unknown = False
            if feat in FEATURES_WITH_NAN:
                unknown = st.checkbox(
                    "Tidak diketahui", key=f"nan_{feat}", help=f"Kosongkan nilai {label}"
                )
            val = st.number_input(
                title,
                min_value=lo,
                max_value=hi,
                value=float(round(medians[feat], 2)),
                step=step,
                help=desc,
                key=f"in_{feat}",
                disabled=unknown,
            )
            values[feat] = np.nan if unknown else val

    if st.button("Prediksi", type="primary"):
        x = pd.DataFrame([values], columns=FEATURES)
        proba_rf = float(art["rf"].predict_proba(x)[0, 1])
        proba_lr = float(art["baseline"].predict_proba(x)[0, 1])
        pred = int(proba_rf >= 0.5)

        st.divider()
        if pred == 1:
            st.success(f"Prediksi Random Forest: **LAYAK minum** (probabilitas {proba_rf:.1%})")
        else:
            st.error(f"Prediksi Random Forest: **TIDAK LAYAK minum** (probabilitas layak {proba_rf:.1%})")

        c1, c2 = st.columns(2)
        c1.metric("P(layak) - Random Forest", f"{proba_rf:.1%}")
        c2.metric("P(layak) - Logistic Regression (baseline)", f"{proba_lr:.1%}")

        n_missing = int(x.isna().sum(axis=1).iloc[0])
        if n_missing:
            st.info(f"{n_missing} parameter diimputasi dengan median data latih.")
        st.caption(
            "Ini demo akademik dari model statistik pada dataset publik. "
            "Hasilnya bukan pengganti uji laboratorium atau standar kualitas air resmi."
        )


def page_evaluation(art: dict, df: pd.DataFrame):
    st.subheader("Evaluasi Model")
    X_train, X_test, y_train, y_test = split_data(df)
    st.write(
        f"Data latih: **{art['n_train']}** baris, data uji: **{art['n_test']}** baris "
        f"(stratified split 80/20, random_state={RANDOM_STATE})."
    )

    table = pd.DataFrame(
        {"Random Forest (utama)": art["metrics_rf"], "Logistic Regression (baseline)": art["metrics_lr"]}
    ).T
    st.dataframe(table.style.format("{:.3f}"))

    c1, c2 = st.columns(2)
    c1.metric("F1 rata-rata CV (5-fold) - RF terbaik", f"{art['best_cv_f1']:.3f}")
    c2.write("**Hiperparameter terbaik:**")
    c2.json({k.replace("clf__", ""): v for k, v in art["best_params"].items()})

    st.markdown("##### Confusion matrix (data uji)")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, (name, key) in zip(axes, [("Random Forest", "rf"), ("Logistic Regression", "baseline")]):
        ConfusionMatrixDisplay.from_estimator(
            art[key], X_test, y_test, cmap="Blues", ax=ax,
            display_labels=["Tidak layak", "Layak"], colorbar=False,
        )
        ax.set_title(name)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("##### Kurva ROC")
    fig, ax = plt.subplots(figsize=(5, 4))
    for name, key in [("Random Forest", "rf"), ("Logistic Regression", "baseline")]:
        proba = art[key].predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, proba)
        auc = art["metrics_rf" if key == "rf" else "metrics_lr"]["ROC-AUC"]
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Acak")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("##### Pentingnya fitur (Random Forest)")
    importances = art["rf"].named_steps["clf"].feature_importances_
    imp = pd.Series(importances, index=FEATURES).sort_values()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.barh(imp.index, imp.values, color="steelblue")
    ax.set_xlabel("Mean decrease in impurity")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption(
        "Catatan: impurity-based importance cenderung bias pada fitur kontinu. "
        "Pertimbangkan permutation importance untuk analisis di laporan."
    )


def page_data(df: pd.DataFrame):
    st.subheader("Ringkasan Dataset")
    c1, c2, c3 = st.columns(3)
    c1.metric("Jumlah baris", f"{len(df):,}")
    c2.metric("Jumlah fitur", len(FEATURES))
    c3.metric("Data hilang", f"{int(df.isna().sum().sum()):,}")

    st.markdown("##### Cuplikan data")
    st.dataframe(df.head(20))

    st.markdown("##### Data hilang per kolom")
    miss = df.isna().sum()
    st.dataframe(miss[miss > 0].rename("Jumlah hilang").to_frame())

    st.markdown("##### Distribusi kelas target")
    counts = df[TARGET].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.bar(["Tidak layak (0)", "Layak (1)"], counts.values, color=["#c0504d", "#4f81bd"])
    for i, v in enumerate(counts.values):
        ax.text(i, v, f"{v} ({v / len(df):.0%})", ha="center", va="bottom")
    ax.set_ylabel("Jumlah data")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("##### Distribusi fitur per kelas")
    feat = st.selectbox("Pilih fitur", FEATURES, format_func=lambda f: FEATURE_INFO[f][0])
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for cls, color, name in [(0, "#c0504d", "Tidak layak"), (1, "#4f81bd", "Layak")]:
        ax.hist(df.loc[df[TARGET] == cls, feat].dropna(), bins=30, alpha=0.55, color=color, label=name)
    ax.set_xlabel(feat)
    ax.set_ylabel("Frekuensi")
    ax.legend()
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("##### Data dictionary")
    dd = pd.DataFrame(
        [(f, FEATURE_INFO[f][1], FEATURE_INFO[f][2] or "-") for f in FEATURES]
        + [(TARGET, "Kelayakan air minum (1 = layak, 0 = tidak layak)", "-")],
        columns=["Fitur", "Deskripsi", "Satuan"],
    )
    st.dataframe(dd, hide_index=True)


def page_about(art: dict):
    st.subheader("Tentang Proyek")
    st.markdown(
        f"""
**Judul:** Klasifikasi Kelayakan Air Minum dengan Random Forest
**Metode utama:** Random Forest Classifier  |  **Baseline:** Logistic Regression
**Dataset:** Water Potability (3.276 baris, 9 fitur numerik, target biner)

**Alur pemrosesan**
1. Pisahkan data latih/uji (80/20, stratified, `random_state={RANDOM_STATE}`).
2. Imputasi median untuk `ph`, `Sulfate`, `Trihalomethanes` di dalam `Pipeline`
   (dipelajari dari data latih saja, sehingga tanpa data leakage).
3. Penyetelan hiperparameter Random Forest dengan `GridSearchCV`
   (Stratified 5-fold, skor F1). Ruang pencarian:
   `n_estimators` {PARAM_GRID['clf__n_estimators']},
   `max_depth` {PARAM_GRID['clf__max_depth']},
   `min_samples_leaf` {PARAM_GRID['clf__min_samples_leaf']}.
4. Evaluasi pada data uji: akurasi, presisi, recall, F1, confusion matrix, ROC-AUC.

**Keterbatasan:** dataset relatif kecil, kelas tidak seimbang (~61% / 39%),
dan hubungan antara fitur dengan label cukup lemah. Model ini bersifat demo
akademik, bukan alat penentu keamanan air minum.
"""
    )


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    st.set_page_config(page_title="Prediksi Kelayakan Air Minum", page_icon="💧", layout="wide")
    st.title("💧 Prediksi Kelayakan Air Minum")
    st.caption("Random Forest dengan baseline Logistic Regression - PjBL Machine Learning")

    df = load_data()
    art = get_artifact()

    with st.sidebar:
        st.header("Menu")
        page = st.radio("Halaman", ["Prediksi", "Evaluasi Model", "Data", "Tentang"], label_visibility="collapsed")
        st.divider()
        st.metric("F1 (uji) Random Forest", f"{art['metrics_rf']['F1']:.3f}")
        st.metric("ROC-AUC (uji) Random Forest", f"{art['metrics_rf']['ROC-AUC']:.3f}")

    if page == "Prediksi":
        page_predict(art, df)
    elif page == "Evaluasi Model":
        page_evaluation(art, df)
    elif page == "Data":
        page_data(df)
    else:
        page_about(art)


if __name__ == "__main__":
    main()
