from __future__ import annotations

import argparse

from ultralytics.models.yolo import YOLO

from ai_training.dataset_config import DATA_YAML, RUN_NAME
from ai_training.device_utils import describe_device, resolve_device, training_params


def train(device: str = "auto") -> None:
    resolved = resolve_device(device)
    params = training_params(resolved)

    print(f"Training on: {describe_device(resolved)}")
    print(f"Batch size: {params['batch']}, workers: {params['workers']}")

    model = YOLO("yolov8n.pt")

    results = model.train(
        data=str(DATA_YAML),
        epochs=100,
        patience=25,
        imgsz=640,
        batch=params["batch"],
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        weight_decay=0.0005,
        warmup_epochs=3,
        augment=True,
        mosaic=1.0,
        mixup=0.1,
        copy_paste=0.1,
        project="runs/train",
        name=RUN_NAME,
        save_period=10,
        device=resolved,
        workers=params["workers"],
        val=True,
    )

    weights_dir = f"runs/train/{RUN_NAME}/weights"
    print(f"\nBest model saved at: {weights_dir}/best.pt")

    metrics: dict[str, float] = results.results_dict if results is not None else {}
    map50 = metrics.get("metrics/mAP50(B)", "N/A")
    print(f"Final mAP50: {map50}")
    print("Class names:", model.names)

    best_weights = f"{weights_dir}/best.pt"
    export_model = YOLO(best_weights)
    export_model.export(format="onnx", opset=15, imgsz=640, simplify=True, device=resolved)
    print(f"ONNX exported next to weights (opset 15, 640px) — copy to Unity from {weights_dir}/")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLO on merged_dataset (CPU or GPU).")
    parser.add_argument(
        "--device",
        default="auto",
        help="auto (default), cpu, cuda, gpu, mps, or GPU index like 0",
    )
    args = parser.parse_args()
    train(device=args.device)


if __name__ == "__main__":
    main()
