from __future__ import annotations

import torch


def resolve_device(preferred: str = "auto") -> str | int:
    """Pick the best available device, or honor an explicit choice."""
    choice = preferred.lower().strip()

    if choice in {"auto", ""}:
        if torch.cuda.is_available():
            return 0
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    if choice == "cpu":
        return "cpu"

    if choice in {"cuda", "gpu"}:
        if not torch.cuda.is_available():
            raise RuntimeError(
                "GPU requested but CUDA is not available. "
                "Install the CUDA build of PyTorch (see requirements-train-gpu.txt) or use --device cpu."
            )
        return 0

    if choice == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise RuntimeError("Apple MPS requested but not available on this machine.")
        return "mps"

    if choice.isdigit():
        gpu_id = int(choice)
        if not torch.cuda.is_available():
            raise RuntimeError(f"GPU {gpu_id} requested but CUDA is not available.")
        if gpu_id >= torch.cuda.device_count():
            raise RuntimeError(f"GPU {gpu_id} not found. Available GPUs: {torch.cuda.device_count()}")
        return gpu_id

    raise ValueError(f"Unknown device '{preferred}'. Use auto, cpu, cuda, gpu, mps, or a GPU index like 0.")


def describe_device(device: str | int) -> str:
    if device == "cpu":
        return "CPU"
    if device == "mps":
        return "Apple Metal (MPS)"
    gpu_id = int(device)
    return f"CUDA GPU {gpu_id}: {torch.cuda.get_device_name(gpu_id)}"


def training_params(device: str | int) -> dict[str, int]:
    """Use smaller batches on CPU; GPU can handle larger batches."""
    if device == "cpu":
        return {"batch": 4, "workers": 2}
    if device == "mps":
        return {"batch": 8, "workers": 0}
    return {"batch": 16, "workers": 4}
