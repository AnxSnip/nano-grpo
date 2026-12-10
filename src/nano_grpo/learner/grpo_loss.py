"""GRPO loss: group advantages, loss aggregation, k3 KL and the clipped surrogate."""

from typing import Literal

import torch
from torch import Tensor

from nano_grpo.config import LossCfg


def group_advantages(
    rewards: Tensor, group_size: int, adv_norm: Literal["std", "none"], eps: float = 1e-4
) -> Tensor:
    """Per-group centred (and optionally std-normalised) rewards.

    ``rewards`` is ``[B*G]``, group-contiguous. Std is the unbiased sample std.
    """
    if group_size < 2:
        raise ValueError(f"group_size must be >= 2 for advantages, got {group_size}")
    grouped = rewards.reshape(-1, group_size)
    adv = grouped - grouped.mean(dim=1, keepdim=True)
    if adv_norm == "std":
        adv = adv / (grouped.std(dim=1, unbiased=True, keepdim=True) + eps)
    return adv.reshape(-1)


def zero_variance_groups(rewards: Tensor, group_size: int) -> Tensor:
    """Bool ``[B]``: True where every reward in the group is identical."""
    grouped = rewards.reshape(-1, group_size)
    return (grouped == grouped[:, :1]).all(dim=1)


def aggregate(
    per_token: Tensor, mask: Tensor, mode: Literal["grpo", "token", "dr_grpo"], max_len: int
) -> Tensor:
    """Reduce ``[N, T]`` per-token values to a scalar over masked tokens."""
    masked = per_token * mask
    if mode == "grpo":
        per_seq = masked.sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return per_seq.mean()
    if mode == "token":
        return masked.sum() / mask.sum().clamp(min=1.0)
    if mode == "dr_grpo":
        return masked.sum() / (per_token.shape[0] * max_len)
    raise ValueError(f"unknown loss_agg mode: {mode}")


def kl_k3(logp: Tensor, ref_logp: Tensor) -> Tensor:
    """Schulman k3 estimator: exp(ref - logp) - (ref - logp) - 1."""
    d = ref_logp - logp
    return torch.exp(d) - d - 1.0


def _masked_mean(x: Tensor, mask: Tensor) -> Tensor:
    return (x * mask).sum() / mask.sum().clamp(min=1.0)


def grpo_loss(
    logp: Tensor,
    old_logp: Tensor,
    ref_logp: Tensor | None,
    advantages: Tensor,
    mask: Tensor,
    cfg: LossCfg,
    max_len: int,
) -> tuple[Tensor, dict[str, float]]:
    """Clipped-surrogate GRPO loss. Tensors ``[N, T]``, advantages ``[N]``."""
    eps_high = cfg.clip_high if cfg.clip_high is not None else cfg.clip_eps
    ratio = torch.exp(logp - old_logp)
    adv = advantages.unsqueeze(1)
    unclipped = ratio * adv
    clipped = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + eps_high) * adv
    per_token = -torch.minimum(unclipped, clipped)

    kl = None
    if ref_logp is not None:
        kl = kl_k3(logp, ref_logp)
        per_token = per_token + cfg.kl_beta * kl

    loss = aggregate(per_token, mask, cfg.loss_agg, max_len)

    with torch.no_grad():
        metrics = {
            "clip_frac": _masked_mean((clipped < unclipped).float(), mask).item(),
            "kl": _masked_mean(kl.detach(), mask).item() if kl is not None else 0.0,
            "ratio_mean": _masked_mean(ratio.detach(), mask).item(),
        }
    return loss, metrics
