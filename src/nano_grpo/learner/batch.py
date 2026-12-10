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

    def micro_batches(self, micro: int) -> list[tuple[Tensor, "RolloutBatch"]]:
        """Length-sorted micro-batches, each trimmed to its own longest prompt and completion.

        Returns ``(rows, mb)`` pairs: ``rows`` indexes this batch, and ``mb`` keeps only the
        columns its rows use, so a micro-batch of short rows does not pay for the longest row
        of the whole step. Trimmed columns are all padding, so log-probs are unchanged.
        """
        P = self.prompt_len
        p_len = self.attention_mask[:, :P].sum(1)
        c_len = self.completion_mask.sum(1).long()
        order = torch.argsort(p_len + c_len, descending=True, stable=True)
        out = []
        for rows in order.split(micro):
            p = int(p_len[rows].max())
            c = max(int(c_len[rows].max()), 1)
            out.append((rows, RolloutBatch(
                self.input_ids[rows, P - p : P + c], self.attention_mask[rows, P - p : P + c],
                self.completion_mask[rows, :c], p, self.advantages[rows], self.rewards[rows],
            )))
        return out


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
    # logits_to_keep: the LM head runs only on positions P-1 .. P+C-1 (the prompt's logits are
    # never needed); the last kept position predicts past the end and is dropped.
    logits = model(
        input_ids=batch.input_ids, attention_mask=batch.attention_mask, position_ids=pos,
        logits_to_keep=C + 1,
    ).logits[:, :-1]
    logits = logits.float() / temperature
    tokens = batch.input_ids[:, P : P + C]
    valid = batch.completion_mask > 0
    # log p(token) = logit[token] - logsumexp(logits): no [N, C, V] log_softmax tensor.
    lp = logits.gather(-1, tokens[..., None])[..., 0] - torch.logsumexp(logits, dim=-1)
    lp = torch.where(valid, lp, torch.zeros_like(lp))
    if not with_entropy:
        return lp
    with torch.no_grad():  # a metric only: one row at a time, outside the autograd graph
        ent = torch.cat([_entropy(row) for row in logits.detach().split(1)])
    return lp, torch.where(valid, ent, torch.zeros_like(ent))


def _entropy(logits: Tensor) -> Tensor:
    logp = torch.log_softmax(logits, dim=-1)
    return -(logp.exp() * logp).sum(-1)
