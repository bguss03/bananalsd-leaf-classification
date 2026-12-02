# Klasifikasi Penyakit Daun Pisang (BananaLSD)

Repositori ini berisi implementasi klasifikasi citra penyakit daun pisang pada dataset **BananaLSD** menggunakan dua pendekatan model, yaitu **Custom CNN (TensorFlow/Keras)** dan **YOLOv8 Classification (`yolov8n-cls`)**, lengkap dengan antarmuka web **Streamlit** untuk pengujian interaktif secara lokal.

## Dataset BananaLSD

Dataset terdiri dari **2.000 citra daun pisang** (400 citra dari `OriginalSet` dan 1.600 citra dari `BananaLSD/AugmentedSet`) yang terbagi merata ke dalam 4 kelas dan dipecah oleh `prepare_dataset.py` dengan rasio **80% train / 10% val / 10% test**:

| Kelas | Gejala Umum pada Daun | Train | Val | Test | Total |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `cordana` | Bercak oval cokelat pucat dengan tepi kuning akibat jamur *Cordana musae* | 400 | 50 | 50 | 500 |
| `healthy` | Daun pisang sehat tanpa bercak penyakit utama | 400 | 50 | 50 | 500 |
| `pestalotiopsis` | Hawar daun dengan bercak abu-abu kecokelatan yang meluas | 400 | 50 | 50 | 500 |
| `sigatoka` | Bercak gelap memanjang sejajar tulang daun (*Black Sigatoka*) | 400 | 50 | 50 | 500 |
| **Total** | | **1.600** | **200** | **200** | **2.000** |

## Alur Pipeline

```mermaid
flowchart LR
    A["Dataset BananaLSD (OriginalSet + AugmentedSet)"] --> B["scripts/prepare_dataset.py (Split 80/10/10)"]
    B --> C["Preprocessing (RGB, Gaussian Blur 5x5, Masking HSV)"]
    B --> D["Training Custom CNN (Keras 4-Layer)"]
    B --> E["Training YOLOv8n-cls (Ultralytics)"]
    D --> F["Evaluasi dataset/test (03_evaluate_cnn.py)"]
    E --> G["Evaluasi dataset/test (04_train_yolo.py --val-only)"]
    E --> H["Aplikasi Web Streamlit (app/app_yolo.py)"]
```

## Preprocessing Citra

Skrip `scripts/01_preprocessing_demo.py` menunjukkan tahapan prapemrosesan sebelum citra masuk ke model klasifikasi:
1. Konversi ruang warna dari `BGR` ke `RGB` dan reduksi derau dengan `GaussianBlur((5, 5), 0)`.
2. Segmentasi area hijau daun pada ruang warna `HSV` (`[35, 40, 40]` hingga `[85, 255, 255]`).
3. Pipeline augmentasi Keras (`Resizing(224, 224)`, `Rescaling(1/255)`, `RandomFlip`, `RandomRotation`, dan `RandomZoom`).

![Tahapan Preprocessing Daun Pisang](outputs/tahap_preprocessing.png)

## Arsitektur Model dan Hasil Evaluasi

Kedua model dilatih dengan ukuran masukan `224x224x3` dan dievaluasi pada 200 citra `dataset/test` (masing-masing 50 citra per kelas). Tabel berikut mencatat hasil pengujian awal 1 epoch pada CPU untuk memverifikasi kelancaran pipeline:

| Model | Pendekatan | Jumlah Parameter | Pengujian Awal (1 Epoch) | Skrip Training Penuh |
| :--- | :--- | :---: | :---: | :--- |
| **YOLOv8n-cls** | Transfer learning dari bobot pralatih | ~1,44 juta | **95,50%** Top-1 Accuracy | `python scripts/04_train_yolo.py --epochs 20` |
| **Custom 4-Layer CNN** | Dilatih dari nol (*from scratch*) | ~9,68 juta | **50,50%** Test Accuracy | `python scripts/02_train_cnn.py --epochs 20` |

*Catatan: skrip pelatihan mendukung `--epochs 20` (dengan `ModelCheckpoint` dan `EarlyStopping` pada CNN) untuk memperoleh akurasi optimal sebelum penggunaan produksi.*

| Confusion Matrix YOLOv8n-cls (Test) | Confusion Matrix Custom CNN (Test) |
| :---: | :---: |
| ![Confusion Matrix YOLOv8n-cls](outputs/confusion_matrix_yolo.png) | ![Confusion Matrix Custom CNN](outputs/hasil_evaluasi_confusion_matrix.png) |

## Struktur Repositori

```text
.
├── outputs/                          # Hasil visualisasi preprocessing & confusion matrix
│   ├── contoh_daun_pisang.png
│   ├── tahap_preprocessing.png
│   ├── grafik_training_cnn.png
│   ├── hasil_evaluasi_confusion_matrix.png
│   └── confusion_matrix_yolo.png
├── scripts/
│   ├── prepare_dataset.py            # Menggabungkan dan membagi dataset ke train/val/test
│   ├── 01_preprocessing_demo.py      # Demo RGB, Gaussian Blur, masking HSV, & augmentasi Keras
│   ├── 02_train_cnn.py               # Training Custom CNN 4 kelas + ModelCheckpoint
│   ├── 03_evaluate_cnn.py            # Evaluasi CNN pada dataset/test & classification report
│   └── 04_train_yolo.py              # Training dan validasi YOLOv8n-cls (--val-only didukung)
├── app/
│   └── app_yolo.py                   # Antarmuka web Streamlit untuk prediksi citra daun
├── models/                           # yolov8n-cls.pt & model .keras (tidak di-push)
├── requirements.txt                  # Daftar dependensi Python (konfigurasi CPU)
├── .gitignore
└── README.md
```

Direktori `dataset/`, isi `models/`, `runs_pisang/`, dan `.venv/` dikecualikan melalui `.gitignore` dan akan terbentuk otomatis saat Anda menjalankan skrip di bawah ini. Semua perintah dijalankan dari folder root repositori.

## Instalasi dan Penggunaan

Disarankan menggunakan **Python 3.12** (karena TensorFlow belum mendukung Python 3.14).

### Opsi A: Menggunakan `uv` (Direkomendasikan)

```bash
uv venv .venv --python 3.12
source .venv/bin/activate
uv pip install --python .venv/bin/python -r requirements.txt
```

### Opsi B: Menggunakan `venv` dan `pip` standar

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Menjalankan Pipeline Secara Berurutan

1. **Siapkan split dataset (`train` / `val` / `test`):**
   ```bash
   python scripts/prepare_dataset.py --source /path/ke/folder/dataset
   ```
   *(Jika `--source` tidak diisi, skrip otomatis mencari di `~/Downloads/dataset`.)*

2. **Jalankan demo preprocessing:**
   ```bash
   python scripts/01_preprocessing_demo.py
   ```
   Tambahkan `--show` untuk menampilkan jendela plot secara langsung.

3. **Training dan evaluasi Custom CNN (Keras):**
   ```bash
   python scripts/02_train_cnn.py --epochs 20
   python scripts/03_evaluate_cnn.py
   ```
   Model terbaik disimpan di `models/model_pisang_terbaik.keras`.

4. **Training dan evaluasi YOLOv8 Classification:**
   ```bash
   python scripts/04_train_yolo.py --epochs 20
   ```
   Bobot pralatih `yolov8n-cls.pt` diunduh otomatis ke `models/` bila belum ada. Untuk mengevaluasi ulang bobot `runs_pisang/yolo_pisang_cls/weights/best.pt` pada `dataset/test` tanpa melatih ulang:
   ```bash
   python scripts/04_train_yolo.py --val-only
   ```

5. **Jalankan aplikasi web Streamlit:**
   ```bash
   streamlit run app/app_yolo.py
   ```
   Buka `http://localhost:8501` di browser, lalu unggah foto daun pisang atau pilih gambar sampel dari `dataset/test` melalui sidebar.

## Pengembangan Lanjutan (Roadmap Edge)

Rancangan target berikutnya untuk deployment di perangkat Edge (Raspberry Pi atau Mini PC) memisahkan aplikasi menjadi layanan modular:
1. **Frontend (`Streamlit`, port `8501`)**: mendukung pengambilan foto langsung via webcam (`st.camera_input`), saran penanganan spesifik per penyakit, dan pengiriman gambar melalui `HTTP POST` ke backend.
2. **Backend (`FastAPI + Uvicorn`, port `8000`)**: menyediakan endpoint asinkron `POST /predict` untuk validasi gambar serta prapemrosesan OpenCV/Pillow.
3. **Inference Engine (`ONNX Runtime` / `TFLite INT8`)**: menggunakan arsitektur ringan terkuantisasi (`MobileNetV3-Small` atau `EfficientNet-Lite0`).
4. **Local Storage (`SQLite`)**: menyimpan log riwayat deteksi dan gambar secara lokal untuk evaluasi offline.
