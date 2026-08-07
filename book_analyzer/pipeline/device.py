"""Device detection and batch-size defaults for analysis workloads."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Literal

logger = logging.getLogger(__name__)

DeviceName = Literal["cuda", "cpu", "mps"]


@dataclass(frozen=True)
class DeviceInfo:
    """Resolved compute device and recommended batch sizes."""

    device: DeviceName
    device_index: int | None
    cuda_available: bool
    mps_available: bool
    torch_available: bool
    gpu_name: str | None
    embedding_batch_size: int
    emotion_batch_size: int
    nlp_batch_size: int
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "device": self.device,
            "device_index": self.device_index,
            "cuda_available": self.cuda_available,
            "mps_available": self.mps_available,
            "torch_available": self.torch_available,
            "gpu_name": self.gpu_name,
            "embedding_batch_size": self.embedding_batch_size,
            "emotion_batch_size": self.emotion_batch_size,
            "nlp_batch_size": self.nlp_batch_size,
            "reason": self.reason,
        }

    @property
    def sentence_transformers_device(self) -> str:
        if self.device == "cuda" and self.device_index is not None:
            return f"cuda:{self.device_index}"
        return self.device


def _probe_torch() -> tuple[bool, bool, bool, str | None, int]:
    """Return (torch_available, cuda, mps, gpu_name, cuda_device_count)."""
    try:
        import torch
    except ImportError:
        return False, False, False, None, 0

    cuda = bool(torch.cuda.is_available())
    cuda_count = int(torch.cuda.device_count()) if cuda else 0
    gpu_name = None
    if cuda:
        try:
            gpu_name = torch.cuda.get_device_name(0)
        except Exception:  # noqa: BLE001
            gpu_name = "cuda:0"
    mps = False
    try:
        mps = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    except Exception:  # noqa: BLE001
        mps = False
    return True, cuda, mps, gpu_name, cuda_count


def default_batch_sizes(device: DeviceName) -> tuple[int, int, int]:
    """Return (embedding, emotion, nlp) batch sizes for *device*."""
    if device == "cuda":
        return 64, 32, 64
    if device == "mps":
        return 32, 16, 32
    return 16, 8, 32


def resolve_device(
    preference: str = "auto",
    *,
    embedding_batch_size: int | None = None,
    emotion_batch_size: int | None = None,
    nlp_batch_size: int | None = None,
    device_index: int = 0,
) -> DeviceInfo:
    """Resolve ``auto|cuda|cpu|mps`` to a concrete device with batch defaults.

    Falls back to CPU when a preferred accelerator is unavailable.
    """
    torch_ok, cuda_ok, mps_ok, gpu_name, cuda_count = _probe_torch()
    pref = (preference or "auto").lower().strip()
    resolved_index: int | None = None

    if pref == "cpu":
        device: DeviceName = "cpu"
        reason = "explicitly requested CPU"
    elif pref == "cuda":
        if cuda_ok and cuda_count > 0:
            device = "cuda"
            resolved_index = _clamp_cuda_index(device_index, cuda_count)
            name = gpu_name or f"cuda:{resolved_index}"
            if resolved_index != device_index:
                reason = (
                    f"explicitly requested CUDA index {device_index} out of range "
                    f"(count={cuda_count}); using cuda:{resolved_index} ({name})"
                )
                logger.warning(reason)
            else:
                reason = f"explicitly requested CUDA ({name})"
        else:
            device = "cpu"
            reason = "CUDA requested but unavailable; falling back to CPU"
            logger.warning(reason)
    elif pref == "mps":
        if mps_ok:
            device = "mps"
            reason = "explicitly requested Apple MPS"
        else:
            device = "cpu"
            reason = "MPS requested but unavailable; falling back to CPU"
            logger.warning(reason)
    else:  # auto
        if cuda_ok and cuda_count > 0:
            device = "cuda"
            resolved_index = _clamp_cuda_index(device_index, cuda_count)
            reason = f"auto-selected CUDA ({gpu_name or f'cuda:{resolved_index}'})"
        elif mps_ok:
            device = "mps"
            reason = "auto-selected Apple MPS"
        else:
            device = "cpu"
            reason = "auto-selected CPU (no GPU accelerator detected)"

    emb_def, emo_def, nlp_def = default_batch_sizes(device)
    return DeviceInfo(
        device=device,
        device_index=resolved_index if device == "cuda" else None,
        cuda_available=cuda_ok,
        mps_available=mps_ok,
        torch_available=torch_ok,
        gpu_name=gpu_name,
        embedding_batch_size=emb_def if embedding_batch_size is None else embedding_batch_size,
        emotion_batch_size=emo_def if emotion_batch_size is None else emotion_batch_size,
        nlp_batch_size=nlp_def if nlp_batch_size is None else nlp_batch_size,
        reason=reason,
    )


def _clamp_cuda_index(device_index: int, cuda_count: int) -> int:
    if cuda_count <= 0:
        return 0
    if 0 <= device_index < cuda_count:
        return device_index
    return 0


def release_cuda_memory() -> None:
    """Best-effort accelerator cache clear between incompatible models."""
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            empty = getattr(torch.mps, "empty_cache", None)
            if callable(empty):
                empty()
    except Exception:  # noqa: BLE001
        pass
