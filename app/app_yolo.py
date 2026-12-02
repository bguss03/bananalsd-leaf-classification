from pathlib import Path

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError
import streamlit as st
import torch
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_TEST_DIR = PROJECT_ROOT / "dataset" / "test"
RUNS_DIR = PROJECT_ROOT / "runs_pisang"
PRETRAINED_WEIGHTS = PROJECT_ROOT / "models" / "yolov8n-cls.pt"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}

CLASS_DESCRIPTIONS = {
    "cordana": "Cordana Leaf Spot (bercak daun Cordana, ditandai bercak oval cokelat dengan tepi kuning)",
    "healthy": "Daun Sehat (tidak terlihat gejala bercak penyakit utama)",
    "pestalotiopsis": "Pestalotiopsis Leaf Blight (hawar daun dengan bercak abu-abu kecokelatan yang meluas)",
    "sigatoka": "Black Sigatoka (bercak memanjang gelap yang dapat menyatu dan mengeringkan daun)",
}


def select_device() -> str:
    """Use CUDA only for GPUs with compute capability >= 6.0."""
    if torch.cuda.is_available() and torch.cuda.get_device_capability(0) >= (6, 0):
        return "0"
    return "cpu"


def find_latest_model() -> tuple[Path, bool]:
    candidates = list(RUNS_DIR.glob("**/weights/best.pt")) if RUNS_DIR.exists() else []
    if candidates:
        latest = max(candidates, key=lambda p: p.stat().st_mtime)
        return latest, True
    return PRETRAINED_WEIGHTS, False


@st.cache_resource
def load_yolo_model(model_path: str) -> YOLO:
    return YOLO(model_path)


def preprocess_leaf(image_rgb: np.ndarray) -> np.ndarray:
    blurred = cv2.GaussianBlur(image_rgb, (5, 5), 0)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_RGB2HSV)
    lower_green = np.array([35, 40, 40])
    upper_green = np.array([85, 255, 255])
    mask = cv2.inRange(hsv, lower_green, upper_green)
    return cv2.bitwise_and(blurred, blurred, mask=mask)


def list_test_samples() -> dict[str, list[Path]]:
    samples: dict[str, list[Path]] = {}
    if not DATASET_TEST_DIR.is_dir():
        return samples
    for cls_dir in sorted(p for p in DATASET_TEST_DIR.iterdir() if p.is_dir()):
        files = sorted(
            p for p in cls_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if files:
            samples[cls_dir.name] = files[:15]
    return samples


st.set_page_config(page_title="Deteksi Penyakit Daun Pisang - YOLOv8", layout="centered")
st.title("Deteksi Penyakit Daun Pisang (YOLOv8)")
st.caption("Klasifikasi 4 kelas BananaLSD: cordana, healthy, pestalotiopsis, dan sigatoka.")

model_path, is_trained = find_latest_model()
if not is_trained:
    st.warning(
        f"Model hasil training belum ditemukan di `{RUNS_DIR}`. "
        f"Aplikasi sementara memuat model dasar `{model_path.name}`. "
        "Jalankan `python scripts/04_train_yolo.py` untuk melatih model daun pisang."
    )

st.write(f"Model aktif: `{model_path.relative_to(PROJECT_ROOT)}`")
device = select_device()

try:
    model = load_yolo_model(str(model_path))
except Exception as exc:
    st.error(f"Gagal memuat model dari {model_path}: {exc}")
    st.stop()

st.sidebar.header("Pengaturan Input")
use_masking = st.sidebar.checkbox("Aktifkan Preprocessing (Gaussian Blur + Masking HSV)", value=False)
input_source = st.sidebar.radio(
    "Sumber Gambar",
    options=("Unggah Gambar Sendiri", "Gunakan Sampel Dataset"),
)

selected_image: Image.Image | None = None
selected_label = ""

if input_source == "Unggah Gambar Sendiri":
    uploaded_file = st.file_uploader("Unggah foto daun pisang", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        try:
            selected_image = Image.open(uploaded_file).convert("RGB")
            selected_label = uploaded_file.name
        except (UnidentifiedImageError, OSError) as exc:
            st.error(f"File gambar tidak dapat dibaca: {exc}")
else:
    samples_by_class = list_test_samples()
    if not samples_by_class:
        st.info(
            "Sampel `dataset/test` belum tersedia. "
            "Jalankan `python scripts/prepare_dataset.py` atau unggah gambar sendiri."
        )
    else:
        chosen_cls = st.sidebar.selectbox("Pilih Kelas Sampel", list(samples_by_class.keys()))
        chosen_file = st.sidebar.selectbox(
            "Pilih File Sampel",
            samples_by_class[chosen_cls],
            format_func=lambda p: p.name,
        )
        try:
            selected_image = Image.open(chosen_file).convert("RGB")
            selected_label = f"{chosen_cls}/{chosen_file.name}"
        except (UnidentifiedImageError, OSError) as exc:
            st.error(f"Sampel gambar tidak dapat dibuka: {exc}")

if selected_image is None:
    st.info("Belum ada gambar dipilih. Unggah foto daun pisang atau pilih sampel dataset di sidebar untuk mulai analisis.")
else:
    img_np = np.array(selected_image)
    img_input = preprocess_leaf(img_np) if use_masking else img_np

    col1, col2 = st.columns(2)
    with col1:
        st.image(img_np, caption=f"Gambar Asli ({selected_label})", width="stretch")
    with col2:
        st.image(img_input, caption="Input ke Model", width="stretch")

    if st.button("Prediksi Penyakit", type="primary"):
        try:
            with st.spinner("Menganalisis gambar daun pisang..."):
                results = model.predict(img_input, imgsz=224, device=device, verbose=False)
                probs = results[0].probs
                top1_idx = int(probs.top1)
                top1_conf = float(probs.top1conf.item() * 100)
                class_name = str(results[0].names[top1_idx])
        except Exception as exc:
            st.error(f"Terjadi kesalahan saat memprediksi gambar: {exc}")
        else:
            desc = CLASS_DESCRIPTIONS.get(class_name.lower(), class_name)
            st.success(f"**Hasil Prediksi:** `{class_name}` ({top1_conf:.2f}%)")
            st.write(desc)

            st.subheader("Distribusi Probabilitas (4 Kelas)")
            chart_data = {
                str(results[0].names[idx]): float(probs.data[idx].item() * 100)
                for idx in range(len(results[0].names))
            }
            st.bar_chart(chart_data)
