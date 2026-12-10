"""Device and precision helpers shared by the trainer and the scripts."""

import contextlib

import torch


def cuda_usable() -> bool:
    """torch.cuda.is_available() can be True while CUDA init fails (e.g. too-old driver)."""
    try:
        return torch.cuda.is_available() and torch.cuda.current_device() >= 0
    except RuntimeError:
        return False


def compute_dtype(name: str, device: str) -> torch.dtype:
    """Forward-pass dtype: the configured one on CUDA; always fp32 on CPU."""
    return getattr(torch, name) if device == "cuda" else torch.float32


def autocast(device: str, dtype: torch.dtype):
    """bf16/fp16 autocast over fp32 master weights on CUDA; a no-op otherwise."""
    if device == "cuda" and dtype != torch.float32:
        return torch.autocast(device_type="cuda", dtype=dtype)
    return contextlib.nullcontext()
