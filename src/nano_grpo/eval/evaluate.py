"""Held-out evaluation: greedy pass@1 plus sampled mean@n / pass@n, format rate and length."""

from nano_grpo.data.prompts import prompt_ids
from nano_grpo.data.types import Problem
from nano_grpo.eval.pass_at_k import pass_at_k
from nano_grpo.rewards import RewardPool
from nano_grpo.rollout.generator import Generator


def _score(pool: RewardPool, problems: list[Problem], groups) -> list[list[dict[str, float]]]:
    """Reward parts for every completion, shaped like `groups`; one task per call."""
    flat = [(p, c) for p, g in zip(problems, groups, strict=True) for c in g]
    parts: list[dict[str, float]] = [{}] * len(flat)
    for task in sorted({p.task for p, _ in flat}):
        idx = [i for i, (p, _) in enumerate(flat) if p.task == task]
        scored = pool.score(task, [flat[i][1].text for i in idx], [flat[i][0].target for i in idx])
        for i, s in zip(idx, scored, strict=True):
            parts[i] = s
    it = iter(parts)
    return [[next(it) for _ in g] for g in groups]


def evaluate(
    gen: Generator, tok, problems: list[Problem], pool: RewardPool, n_samples: int = 8,
    temperature: float = 0.6, max_tokens: int = 512, seed: int = 0, prefill: str = "",
) -> tuple[dict[str, float], list[dict]]:
    """Metrics and per-sample records for `problems`.

    `pass@1_greedy` comes from a separate temperature-0 generation; `mean@n`, `pass@n`,
    `format_rate` and `mean_len` (tokens) come from `n_samples` samples at `temperature`.
    Records cover the sampled completions: {id, completion, format, correct}.
    """
    prompts = [prompt_ids(tok, p.messages, prefill) for p in problems]
    greedy = gen.generate(prompts, 1, 0.0, 1.0, max_tokens, seed)
    greedy_scores = _score(pool, problems, greedy)
    samples = gen.generate(prompts, n_samples, temperature, 1.0, max_tokens, seed)
    sample_scores = _score(pool, problems, samples)

    N = len(problems)
    records: list[dict] = []
    n_correct, n_format, total_len = [], 0, 0
    for p, group, scores in zip(problems, samples, sample_scores, strict=True):
        c = 0
        for comp, s in zip(group, scores, strict=True):
            ok, fmt = s["correct"] > 0.5, s["format"] > 0
            c += ok
            n_format += fmt
            total_len += len(comp.token_ids)
            records.append({"id": p.id, "completion": comp.text, "format": fmt, "correct": ok})
        n_correct.append(c)
    total = N * n_samples
    metrics = {
        "pass@1_greedy": sum(g[0]["correct"] > 0.5 for g in greedy_scores) / N,
        f"mean@{n_samples}": sum(n_correct) / total,
        f"pass@{n_samples}": sum(pass_at_k(n_samples, c, n_samples) for c in n_correct) / N,
        "format_rate": n_format / total,
        "mean_len": total_len / total,
    }
    return metrics, records
