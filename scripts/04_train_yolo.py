import argparse
from pathlib import Path
import sys

import torch
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
MODELS_DIR = PROJECT_ROOT / "models"
PRETRAINED_WEIGHTS = MODELS_DIR / "yolov8n-cls.pt"
RUNS_DIR = PROJECT_ROOT / "runs_pisang"
RUN_NAME = "yolo_pisang_cls"


def select_device() -> str:
    """Use CUDA only for GPUs with compute capability >= 6.0."""
    if torch.cuda.is_available() and torch.cuda.get_device_capability(0) >= (6, 0):
        return "0"
    return "cpu"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Training YOLOv8 klasifikasi penyakit daun pisang.")
    parser.add_argument("--epochs", type=int, default=20, help="Jumlah epoch training.")
    parser.add_argument("--batch", type=int, default=32, help="Ukuran batch training.")
    parser.add_argument("--imgsz", type=int, default=224, help="Ukuran sisi gambar input.")
    parser.add_argument("--workers", type=int, default=2, help="Jumlah worker dataloader.")
    parser.add_argument("--device", type=str, default=select_device(), help="Device target ('cpu' atau '0').")
    parser.add_argument(
        "--val-only",
        action="store_true",
        help="Hanya jalankan evaluasi pada model best.pt yang sudah ada.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_dir = DATASET_DIR / "train"
    val_dir = DATASET_DIR / "val"
    if not train_dir.is_dir() or not val_dir.is_dir():
        print(
            f"Folder train/val tidak ditemukan di {DATASET_DIR}. "
            "Jalankan python scripts/prepare_dataset.py terlebih dahulu.",
            file=sys.stderr,
        )
        sys.exit(1)

    best_pt = RUNS_DIR / RUN_NAME / "weights" / "best.pt"

    if args.val_only:
        if not best_pt.is_file():
            print(
                f"File model tidak ditemukan di {best_pt}. Jalankan training tanpa --val-only terlebih dahulu.",
                file=sys.stderr,
            )
            sys.exit(1)
        print(f"Menjalankan evaluasi saja menggunakan model: {best_pt}")
        eval_model = YOLO(str(best_pt))
    else:
        print(f"Menjalankan training YOLOv8n-cls pada device='{args.device}' selama {args.epochs} epoch...")
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        model = YOLO(str(PRETRAINED_WEIGHTS))
        model.train(
            data=str(DATASET_DIR),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            workers=args.workers,
            project=str(RUNS_DIR),
            name=RUN_NAME,
            exist_ok=True,
        )
        eval_model = YOLO(str(best_pt)) if best_pt.is_file() else model

    eval_split = "test" if (DATASET_DIR / "test").is_dir() else "val"
    # Keep validation output inside runs_pisang/ instead of Ultralytics' default ./runs/.
    metrics = eval_model.val(
        data=str(DATASET_DIR),
        split=eval_split,
        device=args.device,
        workers=args.workers,
        project=str(RUNS_DIR),
        name=f"{RUN_NAME}_val_{eval_split}",
        exist_ok=True,
    )
    print(f"Top-1 Accuracy ({eval_split}): {metrics.top1:.4f}")
    if best_pt.is_file():
        print(f"Model terbaik tersimpan di: {best_pt}")


if __name__ == "__main__":
    main()
