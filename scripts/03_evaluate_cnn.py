import argparse
from pathlib import Path
import sys

import matplotlib
import numpy as np
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
IMG_SIZE = (224, 224)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluasi model CNN pada split dataset/test.")
    parser.add_argument(
        "--model-path",
        type=Path,
        default=MODELS_DIR / "model_pisang_terbaik.keras",
        help="Path file model .keras terlatih.",
    )
    parser.add_argument("--batch-size", type=int, default=32, help="Ukuran batch evaluasi.")
    parser.add_argument("--show", action="store_true", help="Tampilkan confusion matrix secara interaktif.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    test_dir = DATASET_DIR / "test"
    if not test_dir.is_dir():
        print(
            f"Folder dataset/test tidak ditemukan di {test_dir}. "
            "Jalankan python scripts/prepare_dataset.py terlebih dahulu.",
            file=sys.stderr,
        )
        sys.exit(1)

    if not args.model_path.is_file():
        print(
            f"File model tidak ditemukan di {args.model_path}. "
            "Jalankan python scripts/02_train_cnn.py terlebih dahulu.",
            file=sys.stderr,
        )
        sys.exit(1)

    print("Memuat dataset testing...")
    raw_test_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        labels="inferred",
        label_mode="categorical",
        batch_size=args.batch_size,
        image_size=IMG_SIZE,
        shuffle=False,
    )
    class_names = raw_test_ds.class_names
    print("Daftar kelas:", class_names)

    normalization = tf.keras.Sequential([tf.keras.layers.Rescaling(1.0 / 255.0)])
    test_ds = raw_test_ds.map(
        lambda x, y: (normalization(x), y),
        num_parallel_calls=tf.data.AUTOTUNE,
    ).prefetch(buffer_size=tf.data.AUTOTUNE)

    print(f"Memuat model CNN dari: {args.model_path}")
    model = tf.keras.models.load_model(args.model_path)

    print("Melakukan evaluasi data testing...")
    test_loss, test_accuracy = model.evaluate(test_ds)

    print("\nHASIL EVALUASI MODEL CNN")
    print(f"Test Accuracy : {test_accuracy * 100:.2f}%")
    print(f"Test Loss     : {test_loss:.4f}")

    predictions = model.predict(test_ds)
    y_pred = np.argmax(predictions, axis=1)

    y_true = []
    for _, labels in test_ds:
        y_true.extend(np.argmax(labels.numpy(), axis=1))
    y_true = np.array(y_true)

    print("\nCLASSIFICATION REPORT")
    print(classification_report(y_true, y_pred, target_names=class_names, zero_division=0))

    cm = confusion_matrix(y_true, y_pred)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    cm_path = OUTPUTS_DIR / "hasil_evaluasi_confusion_matrix.png"

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.title("Confusion Matrix Evaluasi Penyakit Daun Pisang")
    plt.ylabel("Label Asli (True Label)")
    plt.xlabel("Label Prediksi (Predicted Label)")
    plt.tight_layout()
    plt.savefig(cm_path, dpi=300)
    print(f"Confusion Matrix disimpan ke: {cm_path}")
    if args.show:
        plt.show()
    plt.close()


if __name__ == "__main__":
    main()
