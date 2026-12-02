import argparse
import random
import shutil
from pathlib import Path

CLASSES = ("cordana", "healthy", "pestalotiopsis", "sigatoka")
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SOURCE = Path.home() / "Downloads" / "dataset"
DEFAULT_OUTPUT = PROJECT_ROOT / "dataset"


def _list_images(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(
        p for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def collect_class_images(source_dir: Path) -> dict[str, list[tuple[str, Path]]]:
    """Collect (source_tag, file_path) pairs for each banana leaf class."""
    if not source_dir.exists():
        raise FileNotFoundError(f"Direktori dataset sumber tidak ditemukan: {source_dir}")

    class_images: dict[str, list[tuple[str, Path]]] = {cls: [] for cls in CLASSES}
    seen_paths: set[Path] = set()

    expected_roots = (
        ("orig", source_dir / "OriginalSet"),
        ("aug", source_dir / "BananaLSD" / "AugmentedSet"),
    )
    for tag, root in expected_roots:
        for cls in CLASSES:
            for img_path in _list_images(root / cls):
                resolved = img_path.resolve()
                if resolved not in seen_paths:
                    seen_paths.add(resolved)
                    class_images[cls].append((tag, img_path))

    # Fallback for differently nested archives if any class is still empty.
    if any(not items for items in class_images.values()):
        class_lookup = {cls.lower(): cls for cls in CLASSES}
        for path in sorted(source_dir.rglob("*")):
            if not (path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS):
                continue
            cls_key = path.parent.name.lower()
            if cls_key not in class_lookup:
                continue
            resolved = path.resolve()
            if resolved in seen_paths:
                continue
            seen_paths.add(resolved)
            parent_tag = "aug" if "aug" in str(path.parent.parent).lower() else "src"
            class_images[class_lookup[cls_key]].append((parent_tag, path))

    empty_classes = [cls for cls, items in class_images.items() if not items]
    if empty_classes:
        raise FileNotFoundError(
            f"Kelas berikut tidak memiliki gambar di {source_dir}: {', '.join(empty_classes)}"
        )

    return class_images


def split_and_copy(
    class_images: dict[str, list[tuple[str, Path]]],
    output_dir: Path,
    seed: int = 42,
) -> dict[str, dict[str, int]]:
    """Split each class deterministically into 80% train, 10% val, 10% test."""
    splits = ("train", "val", "test")
    for split in splits:
        cache_file = output_dir / f"{split}.cache"
        if cache_file.is_file():
            cache_file.unlink()
        split_dir = output_dir / split
        if split_dir.exists():
            shutil.rmtree(split_dir)
        for cls in CLASSES:
            (split_dir / cls).mkdir(parents=True, exist_ok=True)

    counts: dict[str, dict[str, int]] = {split: {} for split in splits}

    for cls in CLASSES:
        items = list(class_images[cls])
        rng = random.Random(seed)
        rng.shuffle(items)

        total = len(items)
        train_end = int(0.8 * total)
        val_end = train_end + int(0.1 * total)

        split_slices = {
            "train": items[:train_end],
            "val": items[train_end:val_end],
            "test": items[val_end:],
        }

        for split, subset in split_slices.items():
            dest_dir = output_dir / split / cls
            for idx, (tag, src_path) in enumerate(subset):
                dest_name = f"{tag}_{src_path.name}"
                dest_path = dest_dir / dest_name
                if dest_path.exists():
                    dest_path = dest_dir / f"{tag}_{idx}_{src_path.name}"
                shutil.copy2(src_path, dest_path)
            counts[split][cls] = len(subset)

    return counts


def print_summary(counts: dict[str, dict[str, int]], output_dir: Path) -> None:
    print(f"Dataset berhasil disiapkan di: {output_dir}")
    print(f"{'Kelas':<16} {'Train':>8} {'Val':>8} {'Test':>8} {'Total':>8}")
    print("-" * 52)
    for cls in CLASSES:
        tr = counts["train"][cls]
        va = counts["val"][cls]
        te = counts["test"][cls]
        print(f"{cls:<16} {tr:>8} {va:>8} {te:>8} {tr + va + te:>8}")
    print("-" * 52)
    tot_tr = sum(counts["train"].values())
    tot_va = sum(counts["val"].values())
    tot_te = sum(counts["test"].values())
    print(f"{'Total':<16} {tot_tr:>8} {tot_va:>8} {tot_te:>8} {tot_tr + tot_va + tot_te:>8}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Siapkan split train/val/test dataset BananaLSD.")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE, help="Folder sumber dataset.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Folder tujuan dataset.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed untuk pembagian data.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    class_images = collect_class_images(args.source)
    counts = split_and_copy(class_images, args.output, seed=args.seed)
    print_summary(counts, args.output)


if __name__ == "__main__":
    main()
