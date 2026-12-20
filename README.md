# Detektor CIFAKE (Streamlit)

Aplikasi web untuk memprediksi apakah citra **REAL** atau **FAKE** (buatan AI) dengan CNN kecil yang dilatih pada dataset CIFAKE, lalu membandingkan prediksinya sebelum dan sesudah kompresi JPEG.

- Tab **Deteksi**: pilih contoh dari set uji CIFAKE atau unggah gambar, lalu atur model (M1, M2, M3), seed, kualitas JPEG, dan ambang.
- Tab **Hasil eksperimen**: ringkasan macro F1 pada 20.000 citra uji dan kurva Skenario 1 dan 2.

## Menjalankan di komputer

```
pip install -r requirements.txt
streamlit run app.py
```

## Isi folder

- `app.py`: aplikasi Streamlit
- `model/`: 9 checkpoint (M1–M3 × seed 42, 123, 2026), protokol, dan ringkasan metrik
- `contoh/`: 8 citra dari set uji CIFAKE (4 REAL, 4 FAKE)

Dataset: [CIFAKE di Kaggle](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images)
