# Smart Energy Analytics Dashboard

Dashboard Streamlit untuk proyek UAS Analisis dan Prediksi Konsumsi Energi Listrik Peralatan Rumah Tangga.

## Menjalankan di Windows
1. Instal Python 3.10 atau lebih baru.
2. Ekstrak ZIP dan buka folder proyek.
3. Buka terminal pada folder tersebut.
4. Jalankan:
   ```bash
   pip install -r requirements.txt
   streamlit run app.py
   ```
5. Buka `http://localhost:8501` di browser.

Aplikasi mengunduh dataset resmi UCI saat pertama kali dibuka. Jika unduhan otomatis gagal, unduh CSV dari tautan UCI di bawah dan unggah melalui sidebar.

## Publikasi online
Unggah `app.py`, `requirements.txt`, dan `README.md` ke repository GitHub. Kemudian hubungkan repository tersebut melalui https://share.streamlit.io/ dan deploy file utama `app.py`.

## Dataset
Candanedo, L. (2017). Appliances Energy Prediction. UCI Machine Learning Repository.
https://archive.ics.uci.edu/dataset/374/appliances-energy-prediction
DOI: https://doi.org/10.24432/C5VC8G

Dataset berlisensi CC BY 4.0. Data berasal dari satu rumah di Belgia. Hindari menggeneralisasi hasil ke seluruh rumah tangga Indonesia tanpa validasi tambahan.

## Fitur
- Overview dan KPI
- Descriptive Analytics
- Diagnostic Analytics
- Predictive Analytics: Linear Regression dan Random Forest
- Evaluasi MAE, RMSE, R²
- Simulasi prediksi
- Unduh data dan hasil prediksi
