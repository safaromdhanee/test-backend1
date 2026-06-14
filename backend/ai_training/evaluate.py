from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics.models.yolo import YOLO

from ai_training.dataset_config import DATA_YAML, DEFAULT_WEIGHTS, load_class_names
from ai_training.device_utils import resolve_device


def evaluate(weights: str | Path | None = None, device: str = "auto") -> None:
    weights_path = Path(weights or DEFAULT_WEIGHTS)
    if not weights_path.is_file():
        raise FileNotFoundError(f"Weights not found: {weights_path}")

    class_names = load_class_names()
    model = YOLO(str(weights_path))
    metrics = model.val(
        data=str(DATA_YAML),
        split="test",
        conf=0.45,
        iou=0.5,
        verbose=True,
        plots=True,
        device=resolve_device(device),
    )

    print("\n=== Per-class metrics ===")
    print(f"{'Class':<30} {'Precision':>10} {'Recall':>10} {'mAP50':>10}")
    print("-" * 65)

    for i, name in enumerate(class_names):
        try:
            p = metrics.box.p[i]
            r = metrics.box.r[i]
            ap = metrics.box.ap50[i]
            flag = ""
            if p < 0.6 or r < 0.5:
                flag = "  <-- NEEDS MORE DATA"
            print(f"  {name:<28} {p:>10.3f} {r:>10.3f} {ap:>10.3f}{flag}")
        except (IndexError, TypeError):
            print(f"  {name:<28} (no predictions)")

    print(f"\n  Overall mAP50:    {metrics.box.map50:.3f}")
    print(f"  Overall mAP50-95: {metrics.box.map:.3f}")

    print("\n=== Interpretation guide ===")
    print("  mAP50 > 0.80 = ready for demo")
    print("  mAP50 0.65-0.79 = usable, some false positives")
    print("  mAP50 < 0.65 = need more data or better annotations")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate trained YOLO weights.")
    parser.add_argument("--device", default="auto", help="auto (default), cpu, cuda, gpu, mps, or 0")
    args = parser.parse_args()
    evaluate(device=args.device)
