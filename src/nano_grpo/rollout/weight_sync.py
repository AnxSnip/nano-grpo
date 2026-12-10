"""Learner -> generator weight sync, proven by hashing a few parameters on both sides."""

import hashlib
from collections.abc import Sequence

import torch
from torch import Tensor, nn

# HF (learner) names. These are unfused in vLLM too (qkv/gate_up are fused, these are not),
# so the generator can look them up under the same names.
HASH_PARAMS = [
    "model.embed_tokens.weight",
    "model.layers.0.mlp.down_proj.weight",
    "lm_head.weight",
]


def tensor_hash(tensors: Sequence[Tensor]) -> str:
    """sha256 over the bf16 bytes of `tensors`, in order (dtype/device/layout independent)."""
    h = hashlib.sha256()
    for t in tensors:
        b = t.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        h.update(b.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def hash_param_names(model: nn.Module) -> list[str]:
    """HASH_PARAMS, minus lm_head when it is tied to the embedding (same tensor)."""
    tied = getattr(getattr(model, "config", None), "tie_word_embeddings", False)
    return [n for n in HASH_PARAMS if not (tied and n == "lm_head.weight")]


def push_weights(model: nn.Module, gen) -> dict[str, str]:
    """Copy the learner's weights into `gen`, then check both sides hash the same.

    The learner holds fp32 master weights; they are cast (lazily, one tensor at a time) to the
    generator's dtype so the generator never receives fp32 copies.
    """
    dtype = getattr(gen, "dtype", None)
    with torch.no_grad():
        gen.load_weights((n, p.detach().to(dtype or p.dtype)) for n, p in model.named_parameters())
        names = hash_param_names(model)
        learner_hash = tensor_hash([model.get_parameter(n) for n in names])
    generator_hash = gen.param_hash(names)
    if learner_hash != generator_hash:
        raise RuntimeError(
            f"weight sync failed: learner hash {learner_hash} != generator hash {generator_hash}"
        )
    return {"sync/learner_hash": learner_hash, "sync/generator_hash": generator_hash}
