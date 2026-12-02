"""Device parsing and validation shared by the multi-GPU entry points."""
from __future__ import annotations

from typing import Iterable

import torch


def parse_devices(values: Iterable[str] | None, default: str = "cuda:0") -> list[str]:
    """Normalize ``--devices`` values such as ``cuda:0,cuda:1``."""
    if values is None:
        values = [default]
    result: list[str] = []
    for value in values:
        result.extend(part.strip() for part in str(value).split(",") if part.strip())
    if not result:
        raise ValueError("At least one device is required")
    if len(set(result)) != len(result):
        raise ValueError(f"Duplicate devices: {result}")
    for device in result:
        if device != "cpu" and not (device.startswith("cuda:") and device[5:].isdigit()):
            raise ValueError(f"Use cpu or cuda:N, got {device}")
    return result


def require_devices(devices: Iterable[str], *, cuda_workers: bool = False) -> list[str]:
    devices = list(devices)
    if cuda_workers:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")
        invalid = [device for device in devices if not device.startswith("cuda:")]
        if invalid:
            raise ValueError(f"CUDA workers require cuda:N devices, got {invalid}")
        indices = [int(device.split(":", 1)[1]) for device in devices]
        if len(set(indices)) != len(indices):
            raise ValueError(f"Duplicate CUDA device indices: {indices}")
        if any(index < 0 or index >= torch.cuda.device_count() for index in indices):
            raise ValueError(f"Devices {indices} exceed visible CUDA device count {torch.cuda.device_count()}")
    return devices


def cuda_indices(devices: Iterable[str]) -> list[int]:
    devices = list(devices)
    if any(not device.startswith("cuda:") for device in devices):
        raise ValueError(f"DataParallel requires CUDA devices, got {devices}")
    return [int(device.split(":", 1)[1]) for device in devices]


def wrap_data_parallel(model, devices: Iterable[str]):
    """Wrap a small classifier for optional multi-GPU training."""
    devices = list(devices)
    if len(devices) == 1:
        return model, model
    indices = cuda_indices(devices)
    return torch.nn.DataParallel(model, device_ids=indices, output_device=indices[0]), model


def device_groups(devices: list[str], gpus_per_model: int | None = None) -> list[list[str]]:
    """Partition selected GPUs into equal model-replica groups."""
    size = len(devices) if gpus_per_model is None else gpus_per_model
    if size < 1 or len(devices) % size:
        raise ValueError("--gpus-per-model must positively divide the number of --devices")
    if len(devices) > 1 and "cpu" in devices:
        raise ValueError("Multi-worker extraction requires CUDA devices")
    return [devices[i:i + size] for i in range(0, len(devices), size)]
