# AutoPrice BI — Web Prediksi Harga Mobil

Web deploy dari hasil training `Untitled3.ipynb` (dataset `CarPrice_Assignment.csv`, 10 model regresi).

## Struktur

```
carprice-demo/
├── backend/
│   ├── app.py               # FastAPI: /health, /models, /options, /contoh, /predict
│   └── requirements.txt
├── frontend/
│   ├── index.html           # dasbor (Ringkasan, Prediksi, Perbandingan, Fitur)
│   ├── styles.css
│   └── app.js
├── models/
│   ├── semua_10_model/      # 10 bundle .pkl {model, features, scaler}
│   ├── metrics.json         # metrik notebook + fitur terpilih
│   └── feature_columns.json # urutan 59 kolom fitur
├── data/
│   └── CarPrice_Assignment.csv
└── scripts/
    └── validate_models.py   # cek 10 model vs angka notebook
```

## Cara menjalankan

```bash
cd carprice-demo
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -r backend/requirements.txt
uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Buka `http://127.0.0.1:8000/`.

Di VPS dengan RAM kecil, batasi memori:

```bash
ulimit -v 2000000
OMP_NUM_THREADS=1 uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

## Catatan penting

- Model `.pkl` dibuat di Colab dengan **scikit-learn 1.6.1 + numpy 2.x**. Di host dengan
  sklearn 1.3.2 / numpy 1.x, `backend/app.py` memasang *shim* `numpy._core` agar pickle
  bisa dimuat, dan `scripts/validate_models.py` membuktikan R²/MAE/RMSE tetap **identik**
  dengan notebook untuk 10/10 model.
- Prediksi selalu: preprocessing notebook → `scaler` (bila ada) → pilih fitur bundle →
  `predict` → `10 ** hasil` (dikembalikan dari skala log10).
- Harga dalam **USD nominal dataset** (mobil era 1970–80an), bukan harga pasar sekarang.
  Konversi Rupiah di UI memakai kurs estimasi yang bisa diubah.

## API

| Endpoint | Keterangan |
|---|---|
| `GET /health` | status & model yang sudah dimuat |
| `GET /models` | metrik 10 model + fitur terpilih |
| `GET /options` | nilai kategorikal valid + default numerik |
| `GET /contoh` | satu baris acak dari dataset |
| `POST /predict` | body JSON spesifikasi mobil → harga 10 model |
