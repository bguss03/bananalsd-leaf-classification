import argparse
from pathlib import Path
import sys

import cv2
import matplotlib
import numpy as np
import tensorflow as tf
from tensorflow.keras import Sequential, layers

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_DIR = PROJECT_ROOT / "dataset"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}


def preprocess_step1_and_2(image_path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Read image as RGB and apply a 5x5 Gaussian blur."""
    raw_img = cv2.imread(str(image_path))
    if raw_img is None:
        raise ValueError(f"Gambar tidak ditemukan atau tidak dapat dibaca di path: {image_path}")

    rgb_img = cv2.cvtColor(raw_img, cv2.COLOR_BGR2RGB)
    blurred_img = cv2.GaussianBlur(rgb_img, (5, 5), 0)
    return rgb_img, blurred_img


def segment_leaf(image: np.ndarray) -> np.ndarray:
    """Segment green leaf regions in HSV color space."""
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    lower_green = np.array([35, 40, 40])
    upper_green = np.array([85, 255, 255])
    mask = cv2.inRange(hsv, lower_green, upper_green)
    return cv2.bitwise_and(image, image, mask=mask)


def get_keras_preprocessing_pipeline() -> Sequential:
    return Sequential([
        layers.Resizing(224, 224),
        layers.Rescaling(1.0 / 255.0),
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(factor=0.2),
        layers.RandomZoom(height_factor=0.2, width_factor=0.2),
    ])


def find_sample_image(dataset_dir: Path) -> Path:
    preferred_dir = dataset_dir / "train" / "healthy"
    search_roots = [preferred_dir, dataset_dir]
    for root in search_roots:
        if not root.exists():
            continue
        for path in sorted(root.rglob("*")):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                return path
    raise FileNotFoundError(
        f"Tidak ditemukan gambar sampel di {dataset_dir}. "
        "Jalankan python scripts/prepare_dataset.py terlebih dahulu."
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Demo preprocessing gambar daun pisang BananaLSD.")
    parser.add_argument("--image", type=Path, default=None, help="Path gambar uji opsional.")
    parser.add_argument("--show", action="store_true", help="Tampilkan plot matplotlib secara interaktif.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    image_path = args.image if args.image is not None else find_sample_image(DEFAULT_DATASET_DIR)
    print(f"Mencoba memproses gambar: {image_path}")

    raw_rgb, blurred = preprocess_step1_and_2(image_path)
    segmented = segment_leaf(blurred)

    input_tensor = tf.convert_to_tensor(segmented, dtype=tf.float32)
    input_tensor = tf.expand_dims(input_tensor, 0)
    preprocessing_pipeline = get_keras_preprocessing_pipeline()
    augmented_output = preprocessing_pipeline(input_tensor, training=True)

    print("Proses preprocessing berhasil!")
    print(f"Bentuk output akhir (Batch, H, W, C): {augmented_output.shape}")
    print(
        f"Rentang nilai piksel: {tf.reduce_min(augmented_output).numpy():.4f} - "
        f"{tf.reduce_max(augmented_output).numpy():.4f}"
    )

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    sample_out = OUTPUTS_DIR / "contoh_daun_pisang.png"
    plt.figure(figsize=(6, 6))
    plt.imshow(raw_rgb)
    plt.title("Contoh Gambar Daun Pisang")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(sample_out, dpi=150)
    if args.show:
        plt.show()
    plt.close()

    stages_out = OUTPUTS_DIR / "tahap_preprocessing.png"
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    panels = [
        (raw_rgb, "Asli (RGB)"),
        (blurred, "Gaussian Blur (5x5)"),
        (segmented, "Segmentasi HSV"),
        (np.clip(augmented_output[0].numpy(), 0.0, 1.0), "Output Augmentasi Keras"),
    ]
    for ax, (img, title) in zip(axes, panels):
        ax.imshow(img)
        ax.set_title(title)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(stages_out, dpi=150)
    if args.show:
        plt.show()
    plt.close(fig)

    print(f"Visualisasi sampel disimpan ke: {sample_out}")
    print(f"Visualisasi tahapan disimpan ke: {stages_out}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Gagal memproses gambar. Error: {exc}", file=sys.stderr)
        sys.exit(1)
