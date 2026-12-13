# Demo Machine Learning Kelompok 8

Aplikasi web untuk memprediksi data baru dengan tiga algoritma machine learning: Regresi Linear, K-Nearest Neighbors (KNN), dan Naive Bayes. Dibuat dengan Python, scikit-learn, dan Streamlit.

**Demo online:** https://demo-machinelearning-kelompok8.streamlit.app

## Algoritma dan dataset

| Algoritma | Dataset | Hasil |
| --- | --- | --- |
| Regresi Linear | Concrete (kuat tekan beton), Harga Rumah | Nilai prediksi dan metrik MAE, RMSE, R² |
| KNN | Iris, Balance Scale | Kelas prediksi dan akurasi |
| Naive Bayes | Iris, Balance Scale | Kelas prediksi dan akurasi |

KNN dan Naive Bayes memakai tiga skenario pembagian data: 80:20, 70:30, dan 60:40.

## Struktur proyek

- `app.py`: kode aplikasi
- `requirements.txt`: daftar library
- `data/`: dataset yang dipakai

## Menjalankan di komputer sendiri

    pip install -r requirements.txt
    streamlit run app.py

## Anggota

- Andhika Helga Pratama
- Raditya Pandu
