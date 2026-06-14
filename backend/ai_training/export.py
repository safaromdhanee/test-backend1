from __future__ import annotations

import shutil
from pathlib import Path

from ultralytics.models.yolo import YOLO

from ai_training.dataset_config import BACKEND_ROOT, DEFAULT_WEIGHTS

OUTPUT_ONNX = BACKEND_ROOT / "weights" / "best.onnx"
OUTPUT_PT = BACKEND_ROOT / "weights" / "best.pt"


def export(weights: str | Path | None = None) -> None:
    weights_path = Path(weights or DEFAULT_WEIGHTS)
    if not weights_path.is_file():
        raise FileNotFoundError(f"Weights not found: {weights_path}")

    model = YOLO(str(weights_path))
    model.export(format="onnx", opset=15, imgsz=640, simplify=True)
    print("Class names:", model.names)

    onnx_src = weights_path.with_suffix(".onnx")
    if onnx_src.is_file():
        OUTPUT_ONNX.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(onnx_src, OUTPUT_ONNX)
        print(f"ONNX exported to {OUTPUT_ONNX}")

    OUTPUT_PT.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(weights_path, OUTPUT_PT)
    print(f"PyTorch weights copied to {OUTPUT_PT}")


if __name__ == "__main__":
    export()
