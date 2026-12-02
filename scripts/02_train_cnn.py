import argparse
from pathlib import Path
import sys

import matplotlib
import tensorflow as tf
from tensorflow.keras import Sequential, layers, models
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
IMG_SIZE = (224, 224)


def build_banana_disease_model(num_classes: int = 4) -> tf.keras.Model:
    model = models.Sequential([
        layers.Input(shape=(224, 224, 3)),
        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(128, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(128, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(512, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation="softmax"),
    ])
    return model


def save_training_plot(history: tf.keras.callbacks.History, output_path: Path, show: bool) -> None:
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    acc = history.history.get("accuracy", [])
    val_acc = history.history.get("val_accuracy", [])
    loss = history.history.get("loss", [])
    val_loss = history.history.get("val_loss", [])
    epochs_range = range(1, len(acc) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(epochs_range, acc, label="Train Accuracy")
    ax1.plot(epochs_range, val_acc, label="Val Accuracy")
    ax1.set_title("Akurasi Training CNN Daun Pisang")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.legend()

    ax2.plot(epochs_range, loss, label="Train Loss")
    ax2.plot(epochs_range, val_loss, label="Val Loss")
    ax2.set_title("Loss Training CNN Daun Pisang")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend()

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Training model CNN klasifikasi penyakit daun pisang.")
    parser.add_argument("--epochs", type=int, default=20, help="Jumlah epoch training.")
    parser.add_argument("--batch-size", type=int, default=32, help="Ukuran batch dataset.")
    parser.add_argument(
        "--model-out",
        type=Path,
        default=MODELS_DIR / "model_pisang_terbaik.keras",
        help="Path penyimpanan model terbaik (.keras).",
    )
    parser.add_argument("--show", action="store_true", help="Tampilkan grafik training secara interaktif.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_dir = DATASET_DIR / "train"
    val_dir = DATASET_DIR / "val"
    if not train_dir.is_dir() or not val_dir.is_dir():
        print(
            f"Folder dataset belum tersedia di {DATASET_DIR}. "
            "Jalankan python scripts/prepare_dataset.py terlebih dahulu.",
            file=sys.stderr,
        )
        sys.exit(1)

    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        labels="inferred",
        label_mode="categorical",
        batch_size=args.batch_size,
        image_size=IMG_SIZE,
        shuffle=True,
        seed=42,
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        val_dir,
        labels="inferred",
        label_mode="categorical",
        batch_size=args.batch_size,
        image_size=IMG_SIZE,
        shuffle=False,
    )

    class_names = train_ds.class_names
    print("Daftar kelas:", class_names)

    normalization = Sequential([layers.Rescaling(1.0 / 255.0)])
    augmentation = Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.2),
        layers.RandomZoom(0.2, 0.2),
    ])

    train_ds = train_ds.map(
        lambda x, y: (augmentation(normalization(x), training=True), y),
        num_parallel_calls=tf.data.AUTOTUNE,
    ).prefetch(buffer_size=tf.data.AUTOTUNE)

    val_ds = val_ds.map(
        lambda x, y: (normalization(x), y),
        num_parallel_calls=tf.data.AUTOTUNE,
    ).prefetch(buffer_size=tf.data.AUTOTUNE)

    model = build_banana_disease_model(num_classes=len(class_names))
    model.summary()
    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    callbacks = [
        ModelCheckpoint(
            filepath=str(args.model_out),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
    ]

    print(f"Memulai training CNN selama maksimal {args.epochs} epoch...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
    )

    plot_path = OUTPUTS_DIR / "grafik_training_cnn.png"
    save_training_plot(history, plot_path, show=args.show)
    print(f"Model terbaik disimpan di: {args.model_out}")
    print(f"Grafik training disimpan di: {plot_path}")


if __name__ == "__main__":
    main()
