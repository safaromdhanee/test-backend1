from __future__ import annotations

from pathlib import Path

import albumentations as A
import cv2

from ai_training.dataset_config import DATASET_DIR


def get_train_transforms() -> A.Compose:
    return A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.Rotate(limit=8, p=0.4),
            A.Perspective(scale=(0.02, 0.06), p=0.3),
            A.RandomBrightnessContrast(brightness_limit=0.35, contrast_limit=0.35, p=0.8),
            A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=30, val_shift_limit=20, p=0.5),
            A.RandomShadow(
                shadow_roi=(0, 0, 1, 1),
                num_shadows_lower=1,
                num_shadows_upper=2,
                shadow_dimension=5,
                p=0.4,
            ),
            A.MotionBlur(blur_limit=(3, 7), p=0.3),
            A.GaussNoise(var_limit=(10, 40), p=0.3),
        ],
        bbox_params=A.BboxParams(
            format="yolo",
            label_fields=["class_labels"],
            min_visibility=0.3,
            clip=True,
        ),
    )


def augment_dataset(
    images_dir: str | Path,
    labels_dir: str | Path,
    output_images_dir: str | Path,
    output_labels_dir: str | Path,
    multiplier: int = 3,
) -> None:
    Path(output_images_dir).mkdir(parents=True, exist_ok=True)
    Path(output_labels_dir).mkdir(parents=True, exist_ok=True)

    transform = get_train_transforms()
    image_files = list(Path(images_dir).glob("*.jpg")) + list(Path(images_dir).glob("*.png"))

    print(f"Augmenting {len(image_files)} images × {multiplier} = {len(image_files) * multiplier} total")

    for img_path in image_files:
        label_path = Path(labels_dir) / (img_path.stem + ".txt")
        if not label_path.exists():
            continue

        image = cv2.imread(str(img_path))
        if image is None:
            print(f"  Skipping unreadable image: {img_path.name}")
            continue
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        lines = label_path.read_text(encoding="utf-8").strip().splitlines()
        bboxes, class_labels = [], []
        for line in lines:
            parts = line.split()
            if len(parts) == 5:
                cls_id = int(parts[0])
                bbox = [float(x) for x in parts[1:]]
                bboxes.append(bbox)
                class_labels.append(cls_id)

        for i in range(multiplier):
            try:
                result = transform(image=image, bboxes=bboxes, class_labels=class_labels)
            except Exception as e:
                print(f"  Augment error on {img_path.name}: {e}")
                continue

            out_name = f"{img_path.stem}_aug{i}"
            out_img = Path(output_images_dir) / f"{out_name}.jpg"
            out_lbl = Path(output_labels_dir) / f"{out_name}.txt"

            aug_img = cv2.cvtColor(result["image"], cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(out_img), aug_img, [cv2.IMWRITE_JPEG_QUALITY, 92])

            label_lines = []
            for cls_id, bbox in zip(result["class_labels"], result["bboxes"]):
                label_lines.append(f"{cls_id} {' '.join(f'{v:.6f}' for v in bbox)}")
            out_lbl.write_text("\n".join(label_lines), encoding="utf-8")

    print("Augmentation complete.")


if __name__ == "__main__":
    train_images = DATASET_DIR / "train" / "images"
    train_labels = DATASET_DIR / "train" / "labels"
    augment_dataset(
        images_dir=train_images,
        labels_dir=train_labels,
        output_images_dir=train_images,
        output_labels_dir=train_labels,
        multiplier=3,
    )
