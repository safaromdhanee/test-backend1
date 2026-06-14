from __future__ import annotations

import os
from collections import Counter
from pathlib import Path

from ai_training.dataset_config import DATASET_DIR, load_class_names


def _windows_long_path(path: Path) -> Path:
    """Allow opening paths longer than 260 chars on Windows."""
    if os.name != "nt":
        return path
    resolved = str(path.resolve())
    if resolved.startswith("\\\\?\\"):
        return Path(resolved)
    return Path("\\\\?\\" + resolved)


def _read_label_lines(label_file: Path) -> list[str]:
    try:
        text = _windows_long_path(label_file).read_text(encoding="utf-8")
    except OSError as exc:
        raise OSError(f"Cannot read label file ({exc}): {label_file}") from exc
    return text.strip().splitlines()


def check_dataset(dataset_dir: Path | None = None, class_names: list[str] | None = None) -> None:
    root = dataset_dir or DATASET_DIR
    names = class_names or load_class_names()
    class_counts: Counter[str] = Counter()
    unreadable_labels: list[str] = []

    for split in ["train", "valid", "test"]:
        labels_path = root / split / "labels"
        images_path = root / split / "images"
        if not labels_path.exists():
            print(f"WARNING: {labels_path} missing")
            continue

        image_count = len(list(images_path.glob("*"))) if images_path.exists() else 0
        label_count = len(list(labels_path.glob("*.txt")))
        print(f"{split}: images={image_count}, labels={label_count}")

        for txt_file in labels_path.glob("*.txt"):
            try:
                lines = _read_label_lines(txt_file)
            except OSError:
                unreadable_labels.append(str(txt_file))
                continue

            for line in lines:
                if line:
                    cls_id = int(line.split()[0])
                    if cls_id < len(names):
                        class_counts[f"{split}/{names[cls_id]}"] += 1
                    else:
                        class_counts[f"{split}/UNKNOWN_{cls_id}"] += 1

    if unreadable_labels:
        print(f"\nWARNING: {len(unreadable_labels)} label file(s) could not be read (often Windows path length > 260):")
        for path in unreadable_labels[:5]:
            print(f"  - {path}")
        if len(unreadable_labels) > 5:
            print(f"  ... and {len(unreadable_labels) - 5} more")

    print("\n=== Dataset class distribution ===")
    for key in sorted(class_counts.keys()):
        count = class_counts[key]
        bar = "#" * (count // 5)
        print(f"  {key:45s} {count:4d}  {bar}")

    print("\n=== Door state balance ===")
    for split in ["train", "valid", "test"]:
        open_n = sum(v for k, v in class_counts.items() if k.startswith(split) and k.endswith("/open"))
        closed_n = sum(v for k, v in class_counts.items() if k.startswith(split) and k.endswith("/closed"))
        semi_n = sum(v for k, v in class_counts.items() if k.startswith(split) and k.endswith("/semi"))
        if open_n or closed_n or semi_n:
            print(f"  {split}: open={open_n}, closed={closed_n}, semi={semi_n}")


if __name__ == "__main__":
    check_dataset()
