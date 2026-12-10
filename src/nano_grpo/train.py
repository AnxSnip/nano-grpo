"""Synchronous GRPO loop: generate -> reward -> train -> sync (-> eval), with phase timers."""

import copy
import random

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from nano_grpo.config import Config
from nano_grpo.data.countdown import CountdownStream, countdown_eval_set
from nano_grpo.data.gsm8k import load_gsm8k
from nano_grpo.data.prompts import prompt_ids
from nano_grpo.data.types import Problem
from nano_grpo.eval.evaluate import evaluate
from nano_grpo.learner.batch import build_batch
from nano_grpo.learner.grpo_loss import group_advantages, zero_variance_groups
from nano_grpo.learner.ref_model import load_reference
from nano_grpo.learner.trainer import Learner
from nano_grpo.rewards import REWARD_KEYS, RewardPool, total_reward
from nano_grpo.rollout.generator import HFGenerator, VLLMGenerator
from nano_grpo.rollout.weight_sync import push_weights
from nano_grpo.utils.device import compute_dtype, cuda_usable
from nano_grpo.utils.logging import RunLogger
from nano_grpo.utils.profiling import PhaseTimer


class _Sampler:
    """Training problems: endless Countdown stream, or seeded shuffled epochs of GSM8K train."""

    def __init__(self, cfg: Config):
        self.task = cfg.data.task
        if self.task == "countdown":
            self._stream = CountdownStream(cfg.train.seed, cfg.data.num_numbers)
        else:
            self._pool = load_gsm8k("train")
            self._rng = random.Random(cfg.train.seed)
            self._queue: list[Problem] = []

    def next_batch(self, k: int) -> list[Problem]:
        if self.task == "countdown":
            return self._stream.next_batch(k)
        out: list[Problem] = []
        while len(out) < k:
            if not self._queue:
                self._queue = self._rng.sample(self._pool, len(self._pool))
            out.append(self._queue.pop())
        return out


def _eval_problems(cfg: Config) -> list[Problem]:
    if cfg.data.task == "countdown":
        problems = countdown_eval_set(cfg.data.num_numbers)
    else:
        problems = load_gsm8k("test")
    return problems[: cfg.train.eval_size]


def save_checkpoint(model, tok, path, dtype: torch.dtype) -> None:
    """HF checkpoint (safetensors) with weights cast to ``dtype``; the learner is not modified."""
    # config.json keeps the learner's "float32"; load with dtype=... (vLLM: dtype="bfloat16").
    state = {k: v.detach().to(dtype) for k, v in model.state_dict().items()}
    model.save_pretrained(path, state_dict=state)
    tok.save_pretrained(path)


def _setup(cfg: Config, device: str, dtype: torch.dtype):
    tok = AutoTokenizer.from_pretrained(cfg.model.name)
    # fp32 master weights (AdamW state too); bf16 compute comes from autocast in the Learner.
    model = AutoModelForCausalLM.from_pretrained(cfg.model.name, dtype=torch.float32).to(device)
    ref = load_reference(cfg.model.name, dtype, device) if cfg.loss.kl_beta > 0 else None
    if cfg.rollout.backend == "hf":
        gen = HFGenerator(copy.deepcopy(model).to(dtype), tok)  # own copy, before train mode
    else:
        gen = VLLMGenerator(
            cfg.model.name, cfg.rollout.vllm_gpu_mem,
            cfg.data.max_prompt_len + cfg.rollout.max_completion_len, cfg.train.seed,
            cfg.model.dtype,
        )
    model.train()  # HF gradient checkpointing is only active in train mode
    if cfg.model.grad_checkpointing:
        model.gradient_checkpointing_enable()
    return tok, model, gen, Learner(cfg, model, ref)


def run(cfg: Config) -> dict[str, float]:
    seed, G = cfg.train.seed, cfg.rollout.group_size
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = "cuda" if cuda_usable() else "cpu"
    dtype = compute_dtype(cfg.model.dtype, device)  # bf16 on GPU configs, fp32 on CPU
    # First, so an existing run dir or a missing WANDB_API_KEY fails before loading any model.
    logger = RunLogger(cfg)
    metrics: dict[str, float] = {}
    try:
        tok, model, gen, learner = _setup(cfg, device, dtype)
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        sampler = _Sampler(cfg)
        eval_problems = _eval_problems(cfg)
        timer = PhaseTimer(cuda_sync=device == "cuda")
        with RewardPool(cfg.reward.num_workers, cfg.reward.timeout_s) as pool:
            for step in range(1, cfg.train.steps + 1):
                failures = (pool.timeouts, pool.errors)
                problems = sampler.next_batch(cfg.rollout.prompts_per_step)
                prompts = [prompt_ids(tok, p.messages, cfg.data.prefill) for p in problems]
                for p, ids in zip(problems, prompts, strict=True):
                    if len(ids) > cfg.data.max_prompt_len:
                        raise ValueError(
                            f"prompt {p.id} has {len(ids)} tokens > max_prompt_len "
                            f"{cfg.data.max_prompt_len}"
                        )

                with timer("generate"):
                    groups = gen.generate(
                        prompts, G, cfg.rollout.temperature, cfg.rollout.top_p,
                        cfg.rollout.max_completion_len, seed * 100003 + step,
                    )
                flat = [c for g in groups for c in g]
                n_tokens = sum(len(c.token_ids) for c in flat)

                with timer("reward"):
                    parts = pool.score(
                        sampler.task, [c.text for c in flat],
                        [p.target for p in problems for _ in range(G)],
                    )
                    rewards = torch.tensor([total_reward(x) for x in parts], dtype=torch.float32)

                m: dict[str, float] = {
                    f"reward/{k}": float(np.mean([x[k] for x in parts])) for k in REWARD_KEYS
                }
                m["reward/total"] = rewards.mean().item()
                m["len/mean"] = n_tokens / len(flat)
                m["len/truncated_frac"] = sum(c.finish_reason == "length" for c in flat) / len(flat)
                m["zero_var_frac"] = zero_variance_groups(rewards, G).float().mean().item()

                with timer("train"):
                    adv = group_advantages(rewards, G, cfg.loss.adv_norm)
                    rows = learner.select_rows(rewards, G)
                    skipped = rows.numel() == 0
                    m["skipped_step"] = int(skipped)
                    if not skipped:
                        kept = rows[::G] // G  # rows are whole, group-contiguous groups
                        batch = build_batch(
                            [prompts[i] for i in kept], [groups[i] for i in kept],
                            adv[rows], rewards[rows], pad_id,
                        ).to(device)
                        m.update(learner.train_step(batch))

                if not skipped:  # weights unchanged on a skipped step, nothing to sync
                    with timer("sync"):
                        m.update(push_weights(model, gen))

                if cfg.train.eval_every > 0 and step % cfg.train.eval_every == 0:
                    with timer("eval"):
                        ev, _ = evaluate(
                            gen, tok, eval_problems, pool, temperature=0.6,
                            max_tokens=cfg.rollout.max_completion_len, seed=seed,
                            prefill=cfg.data.prefill,
                        )
                    m.update({f"eval/{k}": v for k, v in ev.items()})

                m["reward/timeouts"] = pool.timeouts - failures[0]  # this step (incl. eval)
                m["reward/errors"] = pool.errors - failures[1]
                m.update(timer.summary())
                m["tokens_per_s_gen"] = n_tokens / max(m["time/generate"], 1e-9)
                m["samples_per_s_train"] = (
                    0.0 if skipped else rows.numel() / max(m["time/train"], 1e-9)
                )
                m["peak_mem_gb"] = (
                    torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0.0
                )
                samples = [
                    {"id": problems[i // G].id, "completion": c.text, "reward": rewards[i].item()}
                    for i, c in enumerate(flat[:4])
                ]
                logger.log_step(step, m, samples)
                print(f"step {step}/{cfg.train.steps} reward={m['reward/total']:.3f} "
                      f"skipped={m['skipped_step']} len={m['len/mean']:.1f}", flush=True)
                metrics = m
                if cfg.train.save_every > 0 and step % cfg.train.save_every == 0:
                    save_checkpoint(model, tok, logger.dir / f"step_{step}", dtype)
        save_checkpoint(model, tok, logger.dir / "final", dtype)
    finally:
        logger.close()
    return metrics
