from dataclasses import dataclass, fields

import torch
from torch import Tensor, nn

from nano_grpo.rollout.types import Completion


@dataclass
class RolloutBatch:
    input_ids: Tensor  # [N, P+C], left-padded prompt + right-padded completion
    attention_mask: Tensor  # [N, P+C] long
    completion_mask: Tensor  # [N, C] float32, 1.0 on generated tokens
    prompt_len: int  # P
    advantages: Tensor  # [N]
    rewards: Tensor  # [N]

    def to(self, device) -> "RolloutBatch":
        return RolloutBatch(**{
            f.name: v.to(device) if isinstance(v := getattr(self, f.name), Tensor) else v
            for f in fields(self)
        })

    def split(self, micro: int) -> list["RolloutBatch"]:
        n = self.input_ids.shape[0]
        return [
            RolloutBatch(
                self.input_ids[s : s + micro], self.attention_mask[s : s + micro],
                self.completion_mask[s : s + micro], self.prompt_len,
                self.advantages[s : s + micro], self.rewards[s : s + micro],
            )
            for s in range(0, n, micro)
        ]


def build_batch(
    prompt_ids: list[list[int]], completions: list[list[Completion]],
    advantages: Tensor, rewards: Tensor, pad_id: int,
) -> RolloutBatch:
    pairs = [(p, c.token_ids) for p, cs in zip(prompt_ids, completions, strict=True) for c in cs]
    P = max(len(p) for p, _ in pairs)
    C = max(max(len(c) for _, c in pairs), 1)
    n = len(pairs)
    input_ids = torch.full((n, P + C), pad_id, dtype=torch.long)
    attn = torch.zeros((n, P + C), dtype=torch.long)
    cmask = torch.zeros((n, C), dtype=torch.float32)
    for i, (p, c) in enumerate(pairs):
        input_ids[i, P - len(p) : P] = torch.tensor(p, dtype=torch.long)
        input_ids[i, P : P + len(c)] = torch.tensor(c, dtype=torch.long)
        attn[i, P - len(p) : P + len(c)] = 1
        cmask[i, : len(c)] = 1.0
    return RolloutBatch(input_ids, attn, cmask, P, advantages, rewards)


def completion_logprobs(
    model: nn.Module, batch: RolloutBatch, temperature: float, with_entropy: bool = False
) -> Tensor | tuple[Tensor, Tensor]:
    """Per-token log-probs [N, C] of completion tokens under softmax(logits / temperature).

    Padded completion positions are exactly 0.0 (finite), so `x * mask` never yields NaN.
    """
    P = batch.prompt_len
    C = batch.completion_mask.shape[1]
    pos = (batch.attention_mask.cumsum(-1) - 1).clamp(min=0)
    logits = model(
        input_ids=batch.input_ids, attention_mask=batch.attention_mask, position_ids=pos
    ).logits
    logits = logits[:, P - 1 : P + C - 1].float() / temperature  # completion slice only
    logp = torch.log_softmax(logits, dim=-1)
    tokens = batch.input_ids[:, P : P + C]
    valid = batch.completion_mask > 0
    lp = logp.gather(-1, tokens[..., None])[..., 0]
    lp = torch.where(valid, lp, torch.zeros_like(lp))
    if not with_entropy:
        return lp
    with torch.no_grad():  # a metric only: keep the fp32 [N, C, V] temporaries out of the graph
        ent = -(logp.exp() * logp).sum(-1)
    return lp, torch.where(valid, ent, torch.zeros_like(ent))
