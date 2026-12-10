"""Learner: one GRPO optimizer step from a packed rollout batch."""

import torch
from torch import Tensor, nn

from nano_grpo.config import Config
from nano_grpo.learner.batch import RolloutBatch, completion_logprobs
from nano_grpo.learner.grpo_loss import grpo_loss, zero_variance_groups
from nano_grpo.utils.device import autocast, compute_dtype


class Learner:
    def __init__(self, cfg: Config, model: nn.Module, ref_model: nn.Module | None):
        if cfg.loss.kl_beta > 0 and ref_model is None:
            raise ValueError("loss.kl_beta > 0 requires a ref_model")
        params = [p for p in model.parameters() if p.requires_grad]
        if any(p.dtype != torch.float32 for p in params):
            # bf16 weights + AdamW at lr ~1e-6: most updates round away (0.02 + 1e-6 == 0.02).
            raise ValueError("learner parameters must be float32 (master weights); "
                             "bf16 compute comes from autocast")
        self.cfg = cfg
        self.model = model
        self.device = params[0].device.type
        self.dtype = compute_dtype(cfg.model.dtype, self.device)
        self.ref_model = ref_model if cfg.loss.kl_beta > 0 else None
        self.optimizer = torch.optim.AdamW(
            params, lr=cfg.train.lr, betas=(0.9, 0.99), weight_decay=0.0,
        )

    def select_rows(self, rewards: Tensor, group_size: int) -> Tensor:
        """Indices of rows to train on: all, or only non-zero-variance groups."""
        n = rewards.numel()
        if not self.cfg.loss.dynamic_sampling:
            return torch.arange(n)
        keep = ~zero_variance_groups(rewards, group_size)
        return keep.repeat_interleave(group_size).nonzero(as_tuple=True)[0]

    def train_step(self, batch: RolloutBatch, old_logp: Tensor | None = None) -> dict[str, float]:
        """One optimizer step. ``old_logp`` [N, C]: behaviour-policy log-probs; ``None`` (sync
        mode, one update per batch) means the current policy, i.e. ``logp.detach()``: ratio 1,
        so clip_frac is 0 and clip_eps/clip_high do not act (as TRL with num_iterations=1).
        """
        cfg = self.cfg
        micro = cfg.train.micro_batch_size
        temp = cfg.rollout.temperature
        total_rows = batch.input_ids.shape[0]
        total_tokens = batch.completion_mask.sum().clamp(min=1.0).item()
        token_mode = cfg.loss.loss_agg == "token"

        self.optimizer.zero_grad(set_to_none=True)
        loss_sum = kl_sum = clip_sum = ent_sum = 0.0
        for rows_idx, mb in batch.micro_batches(micro):
            rows = mb.input_ids.shape[0]
            tokens = mb.completion_mask.sum().item()
            with autocast(self.device, self.dtype):
                with torch.no_grad():
                    ref_logp = (
                        completion_logprobs(self.ref_model, mb, temp)
                        if self.ref_model is not None else None
                    )
                logp, ent = completion_logprobs(self.model, mb, temp, with_entropy=True)
            mb_old = (logp.detach() if old_logp is None
                      else old_logp[rows_idx.to(old_logp.device), : logp.shape[1]].to(logp.device))
            loss, m = grpo_loss(
                logp, mb_old, ref_logp, mb.advantages, mb.completion_mask,
                cfg.loss, cfg.rollout.max_completion_len,
            )
            w = tokens / total_tokens if token_mode else rows / total_rows
            (loss * w).backward()
            tw = tokens / total_tokens
            loss_sum += loss.item() * w
            kl_sum += m["kl"] * tw
            clip_sum += m["clip_frac"] * tw
            ent_sum += (ent.detach() * mb.completion_mask).sum().item() / total_tokens

        grad_norm = nn.utils.clip_grad_norm_(self.model.parameters(), cfg.train.grad_clip)
        self.optimizer.step()
        return {
            "loss": loss_sum, "kl": kl_sum, "clip_frac": clip_sum, "entropy": ent_sum,
            "grad_norm": float(grad_norm), "num_rows": float(total_rows),
        }
