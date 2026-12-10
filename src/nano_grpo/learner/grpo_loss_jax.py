"""JAX port of the GRPO loss (loss only; the trainer stays PyTorch).

Mirrors ``grpo_loss.py`` function for function. Pure, jit/grad-friendly: metrics are 0-d
arrays and nothing syncs to the host.
"""

from typing import Literal

import jax
import jax.numpy as jnp
from jax import Array

from nano_grpo.config import LossCfg


def group_advantages(
    rewards: Array, group_size: int, adv_norm: Literal["std", "none"], eps: float = 1e-4
) -> Array:
    """Per-group centred (and optionally std-normalised) rewards.

    ``rewards`` is ``[B*G]``, group-contiguous. Std is the unbiased sample std (ddof=1).
    """
    if group_size < 2:
        raise ValueError(f"group_size must be >= 2 for advantages, got {group_size}")
    grouped = rewards.reshape(-1, group_size)
    adv = grouped - grouped.mean(axis=1, keepdims=True)
    if adv_norm == "std":
        adv = adv / (grouped.std(axis=1, ddof=1, keepdims=True) + eps)
    return adv.reshape(-1)


def zero_variance_groups(rewards: Array, group_size: int) -> Array:
    """Bool ``[B]``: True where every reward in the group is identical."""
    grouped = rewards.reshape(-1, group_size)
    return (grouped == grouped[:, :1]).all(axis=1)


def aggregate(
    per_token: Array, mask: Array, mode: Literal["grpo", "token", "dr_grpo"], max_len: int
) -> Array:
    """Reduce ``[N, T]`` per-token values to a scalar over masked tokens."""
    masked = jnp.where(mask > 0, per_token, 0.0)  # where, not *: inf/nan padding stays out
    if mode == "grpo":
        per_seq = masked.sum(axis=1) / jnp.maximum(mask.sum(axis=1), 1.0)
        return per_seq.mean()
    if mode == "token":
        return masked.sum() / jnp.maximum(mask.sum(), 1.0)
    if mode == "dr_grpo":
        return masked.sum() / (per_token.shape[0] * max_len)
    raise ValueError(f"unknown loss_agg mode: {mode}")


def kl_k3(logp: Array, ref_logp: Array) -> Array:
    """Schulman k3 estimator: exp(ref - logp) - (ref - logp) - 1."""
    d = ref_logp - logp
    return jnp.exp(d) - d - 1.0


def _masked_mean(x: Array, mask: Array) -> Array:
    return jnp.where(mask > 0, x, 0.0).sum() / jnp.maximum(mask.sum(), 1.0)


def grpo_loss(
    logp: Array,
    old_logp: Array,
    ref_logp: Array | None,
    advantages: Array,
    mask: Array,
    cfg: LossCfg,
    max_len: int,
) -> tuple[Array, dict[str, Array]]:
    """Clipped-surrogate GRPO loss. Arrays ``[N, T]``, advantages ``[N]``.

    ``old_logp`` and ``ref_logp`` are constants (stop_gradient).
    """
    old_logp = jax.lax.stop_gradient(old_logp)
    eps_high = cfg.clip_high if cfg.clip_high is not None else cfg.clip_eps
    ratio = jnp.exp(logp - old_logp)
    adv = advantages[:, None]
    unclipped = ratio * adv
    clipped = jnp.clip(ratio, 1.0 - cfg.clip_eps, 1.0 + eps_high) * adv
    per_token = -jnp.minimum(unclipped, clipped)

    kl = None
    if ref_logp is not None:
        kl = kl_k3(logp, jax.lax.stop_gradient(ref_logp))
        per_token = per_token + cfg.kl_beta * kl

    loss = aggregate(per_token, mask, cfg.loss_agg, max_len)

    metrics = {
        "clip_frac": _masked_mean(
            jax.lax.stop_gradient((clipped < unclipped).astype(logp.dtype)), mask
        ),
        "kl": (
            _masked_mean(jax.lax.stop_gradient(kl), mask)
            if kl is not None
            else jnp.zeros((), logp.dtype)
        ),
        "ratio_mean": _masked_mean(jax.lax.stop_gradient(ratio), mask),
    }
    return loss, metrics
