# Prediksi Kelayakan Air Minum - Random Forest

Metode utama: Random Forest Classifier. Baseline: Logistic Regression.
Dataset: `water_potability.csv` (3276 baris, 9 fitur, target `Potability`).

## Cara menjalankan
```
pip install -r requirements.txt
streamlit run app.py
```
Saat pertama dijalankan, jika `model_rf.joblib` tidak ada, aplikasi akan melatih
model otomatis (grid search + 5-fold CV) lalu menyimpannya. Semua proses acak memakai `random_state=42`.
