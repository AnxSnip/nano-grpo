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

nano-grpo was ~18% slower per step (its periodic held-out eval is excluded). Generation was only
11% of its step time and the learner step 75%, so the gap was in the training step, not in
rollouts. See "Learner speedup" below: it closes the gap.

### Caveats

- One seed per framework: run-to-run noise is not measured, and gaps of a few points are within
  what reseeding alone can move.
- The intervals treat the two evals as independent; both ran on the same 1,000 problems, so a
  paired test would be somewhat tighter.
- TRL's per-step metrics were parsed from its logged training history.

### Next

- 2–3 more seeds per framework to settle parity.
- Weight sync to vLLM (2.4 s, now 24% of a step) is the next speed target.
- Try `torch_compile`, larger micro-batches and FlashAttention 2 on both trainers.
- Address the zero-variance groups (larger groups, harder/easier problem mix, or filtering).

## Learner speedup (2026-12-10)

The learner step's time followed the longest completion of the step, not the mean: every row
was padded to the step's longest completion, often the 1,024-token cap, and every micro-batch
kept that width. Steps with one 1,024-token completion trained in 17.0 s, others in 11.1 s.

Two changes to the learner (`learner/batch.py`), no change to the loss:

- **Trimmed micro-batches.** Rows are sorted by length and each micro-batch of 8 is cut to its
  own longest prompt and completion. The removed columns are padding only.
- **Completion-only log-probs.** The LM head runs only on completion positions
  (`logits_to_keep`), log-probs are `logit − logsumexp` with no fp32 `[N, C, V]` `log_softmax`
  kept for backward, and the entropy metric is computed one row at a time outside the graph.

Same config, seed and hardware as above, rerun with nano-grpo (1× H100):

| Seconds per step (mean of 300) | nano-grpo before | nano-grpo after | TRL |
|---|---|---|---|
| Learner step | 12.9 | **5.5** | |
| Generation | 1.9 | 2.0 | |
| Weight sync to vLLM | 2.4 | 2.4 | |
| **Whole step** (eval excluded) | 17.3 | **10.0** | 14.6 |
| Wall clock incl. periodic eval | 87 min | **51 min** | 73 min (no eval) |
| Peak GPU memory | 56.6 GB | 50.0 GB | |

The learner step is 2.3× faster and no longer depends on the longest completion (5.65 s on
steps with a 1,024-token completion, 5.41 s otherwise). A whole step is **1.46× faster than TRL**
with the settings both runs share (micro-batch 8, gradient checkpointing, bf16 autocast). TRL
already uses a fused, chunked LM head; its GRPO trainer has no padding-free option and pads every
micro-batch to the step's longest completion. `torch_compile`, larger micro-batches and
FlashAttention 2 were not tried for either trainer.

Final eval of the rerun, same protocol as above:

| Metric | nano-grpo before | nano-grpo after | TRL |
|---|---|---|---|
| pass@1 (greedy) | 24.8% | 26.8% | 26.7% |
| mean@8 | 23.8% | 24.4% | 23.3% |
| pass@8 | 38.8% | 42.7% | 42.7% |
| Format rate | 99.5% | 99.0% | 98.5% |
| Reward timeouts / errors | 0 / 0 | 0 / 0 | 0 / 0 |

The training curves match the first run (last-50-step reward 0.286 in both, KL 0.100 vs 0.103).
The eval differences are within one-seed noise (±4 pts): the change reorders floating-point
sums, so the trajectory differs slightly, but the objective is the same.
