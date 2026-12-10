import contextlib

import torch

from nano_grpo.utils.device import autocast, compute_dtype, cuda_usable


def test_compute_dtype_bf16_only_on_cuda():
    assert compute_dtype("bfloat16", "cuda") == torch.bfloat16
    assert compute_dtype("bfloat16", "cpu") == torch.float32
    assert compute_dtype("float32", "cuda") == torch.float32


def test_autocast_is_noop_on_cpu_and_bf16_on_cuda():
    assert isinstance(autocast("cpu", torch.float32), contextlib.nullcontext)
    assert isinstance(autocast("cuda", torch.float32), contextlib.nullcontext)
    ctx = autocast("cuda", torch.bfloat16)
    assert isinstance(ctx, torch.autocast) and ctx.fast_dtype == torch.bfloat16


def test_cuda_usable_is_bool():
    assert isinstance(cuda_usable(), bool)
