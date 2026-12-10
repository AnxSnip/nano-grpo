# Results

## nano-grpo vs TRL GRPO on Countdown, Qwen2.5-1.5B-Instruct (2026-12-07/08)

Two training runs with the same model, data, prefill and hyperparameters: one with nano-grpo
(`scripts/train.py --config configs/countdown_1.5b.yaml`), one with TRL's `GRPOTrainer` through
`scripts/trl_baseline.py` on the same config. One seed each, 1× H100.

### Setup

| Setting | Value (both runs) |
|---|---|
| Model | Qwen/Qwen2.5-1.5B-Instruct |
| Steps | 300 |
| Prompts per step × group size | 32 × 8 |
| Learning rate | 1e-6 |
| KL coefficient β | 0.04 |
| Clip ε | 0.2 |
| Loss aggregation | `grpo` (per-sequence mean) |
| Advantage | group mean / group std |
| Max completion tokens | 1024 |
| Temperature / top-p | 1.0 / 1.0 |
| Grad clip | 1.0 |
| Assistant prefill | `<think>` |
| Rollouts | vLLM, colocated, `gpu_memory_utilization` 0.3 |

### Final evaluation of the trained model

Same command for both: `scripts/eval.py` on the final checkpoint, 1,000 held-out Countdown
problems, `<think>` prefill, 1,024 max tokens. pass@1 is one greedy answer per problem; mean@8
and pass@8 use 8 samples at temperature 1.

| Metric | nano-grpo | TRL | Gap (pts) | 95% interval |
|---|---|---|---|---|
| pass@1 (greedy) | 24.8% | 26.7% | −1.9 | ±3.8 |
| mean@8 | 23.8% | 23.3% | +0.5 | ±3.7 |
| pass@8 | 38.8% | 42.7% | −3.9 | ±4.3 |
| Format rate | 99.5% | 98.5% | | |
| Mean completion length (tokens) | 49 | 58 | | |

The intervals use a normal approximation for two independent proportions over 1,000 problems.
Every interval includes zero: **with one seed each, the two implementations are statistically
tied.** Neither run had a reward timeout or error.

### Training dynamics

Averages over the first 10 and last 50 of the 300 steps, measured on each step's training
rollouts (32 × 8 completions).

| Metric | nano-grpo, first 10 | nano-grpo, last 50 | TRL, first 10 | TRL, last 50 |
|---|---|---|---|---|
| Correct-answer reward | 0.009 | 0.187 | 0.008 | 0.185 |
| Mean completion length | 139 | 70 | 154 | 73 |
| KL to reference | 0.007 | 0.100 | 0.005 | 0.097 |
| Token entropy | 0.94 | 0.69 | 0.89 | 0.58 |
| Groups with zero reward variance | 28% | 56% | 26% | 53% |
| Truncated completions | 0.7% | 0.2% | 1.1% | 0.4% |

The two curves track each other closely: correct reward rises from ~1% to ~19%, completions halve
in length, and KL settles around 0.1. nano-grpo keeps a little more entropy late in training.
More than half of the groups end with zero reward variance, which yields no gradient; that is
the main limit on the learning signal at this point.

nano-grpo's held-out eval during training (200 problems every 50 steps; a smaller set than the
final eval, so not directly comparable with it):

| Step | 50 | 100 | 150 | 200 | 250 | 300 |
|---|---|---|---|---|---|---|
| pass@1 (greedy) | 12.0% | 23.0% | 28.5% | 31.5% | 33.0% | 30.5% |
| mean@8 | 8.4% | 20.1% | 25.4% | 29.6% | 31.0% | 30.6% |
| pass@8 | 31.5% | 42.5% | 43.5% | 45.5% | 47.5% | 46.5% |

Gains flatten after step ~200.

### Speed

| | nano-grpo | TRL |
|---|---|---|
| Mean seconds per step | 17.3 | 14.6 |
| Total training time (300 steps) | 86 min | 73 min |

nano-grpo is ~18% slower per step (its periodic held-out eval is excluded). Generation is only
11% of its step time and the learner step is 75%, so the gap is in the training step, not in
rollouts.

### Caveats

- One seed per framework: run-to-run noise is not measured, and gaps of a few points are within
  what reseeding alone can move.
- The intervals treat the two evals as independent; both ran on the same 1,000 problems, so a
  paired test would be somewhat tighter.
- TRL's per-step metrics were parsed from its logged training history.

### Next

- 2–3 more seeds per framework to settle parity.
- Profile nano-grpo's learner step to close the speed gap.
- Address the zero-variance groups (larger groups, harder/easier problem mix, or filtering).
