from __future__ import annotations

from pathlib import Path

import yaml

BACKEND_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = BACKEND_ROOT / "datasets" / "merged_dataset"
DATA_YAML = DATASET_DIR / "data.yaml"
RUN_NAME = "merged_dataset_v1"
DEFAULT_WEIGHTS = BACKEND_ROOT / "runs" / "train" / RUN_NAME / "weights" / "best.pt"


def load_class_names() -> list[str]:
    with DATA_YAML.open(encoding="utf-8") as f:
        data = yaml.safe_load(f)
    names = data["names"]
    if isinstance(names, dict):
        return [names[i] for i in sorted(names)]
    return list(names)
