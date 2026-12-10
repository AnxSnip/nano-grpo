"""TRL GRPOTrainer baseline (B2), driven by the same config file as nano-grpo.

`python scripts/trl_baseline.py --config configs/countdown_0.5b.yaml [--set k=v ...] [--no-vllm]`

The config -> GRPOConfig mapping, verified against the pinned TRL source, is in
docs/trl_mapping.md.
"""

import argparse
import json
import os
from collections.abc import Callable

from datasets import Dataset
from trl import GRPOConfig, GRPOTrainer

from nano_grpo.config import Config, config_to_dict, load_config
from nano_grpo.rewards import REWARD_FNS, REWARD_KEYS, RewardPool
from nano_grpo.utils.device import cuda_usable

LOSS_TYPE = {"grpo": "grpo", "token": "dapo", "dr_grpo": "dr_grpo"}
SCALE_REWARDS = {"std": "group", "none": "none"}


def _run_name(cfg: Config) -> str:
    return cfg.log.run_name or f"trl_{cfg.data.task}_{cfg.model.name.split('/')[-1]}"


def build_grpo_config(cfg: Config, **extra) -> GRPOConfig:
    """Map a nano-grpo Config onto TRL's GRPOConfig; ``extra`` overrides any field."""
    r, lo, t = cfg.rollout, cfg.loss, cfg.train
    rows = cfg.rollout.prompts_per_step * r.group_size  # completions per optimizer step
    if rows % t.micro_batch_size:
        raise ValueError(
            f"prompts_per_step*group_size ({rows}) must be divisible by "
            f"train.micro_batch_size ({t.micro_batch_size})"
        )
    use_vllm = r.backend == "vllm"
    kwargs = dict(
        output_dir=os.path.join(t.out_dir, _run_name(cfg)),
        run_name=_run_name(cfg),
        seed=t.seed,
        max_steps=t.steps,
        # batch: one generation of prompts_per_step*G completions per optimizer step
        per_device_train_batch_size=t.micro_batch_size,
        gradient_accumulation_steps=rows // t.micro_batch_size,
        num_generations=r.group_size,
        shuffle_dataset=False,  # keep nano-grpo's problem order
        num_iterations=1,  # one update per generation, like nano-grpo
        # generation
        max_completion_length=r.max_completion_len,
        temperature=r.temperature,
        top_p=r.top_p,
        use_vllm=use_vllm,
        vllm_mode="colocate",
        vllm_gpu_memory_utilization=r.vllm_gpu_mem,
        vllm_max_model_length=cfg.data.max_prompt_len + r.max_completion_len,
        # nano-grpo takes old log-probs from the learner forward and applies no IS correction
        vllm_importance_sampling_correction=False,
        # loss
        loss_type=LOSS_TYPE[lo.loss_agg],
        scale_rewards=SCALE_REWARDS[lo.adv_norm],
        beta=lo.kl_beta,
        # nano-grpo adds beta * k3 as is; TRL 1.19 defaults to k3 * ratio (DeepSeek-V3.2 correction)
        use_bias_correction_kl=False,
        epsilon=lo.clip_eps,
        epsilon_high=lo.clip_high,
        # optimizer: nano-grpo uses AdamW(betas=(0.9, 0.99), wd=0), constant lr, grad clipping
        learning_rate=t.lr,
        lr_scheduler_type="constant",
        warmup_steps=0,
        adam_beta1=0.9,
        adam_beta2=0.99,
        weight_decay=0.0,
        max_grad_norm=t.grad_clip,
        # model / precision
        # No "dtype" in model_init_kwargs: TRL then loads fp32 master weights
        # (grpo_trainer.py:178-181) and bf16=True trains under bf16 autocast, as nano-grpo does.
        bf16=cfg.model.dtype == "bfloat16",
        fp16=False,
        use_cpu=not cuda_usable(),
        gradient_checkpointing=cfg.model.grad_checkpointing,
        # logging
        logging_steps=1,
        save_strategy="no",
        report_to=["wandb"] if cfg.log.wandb_project else "none",
    )
    kwargs.update(extra)
    return GRPOConfig(**kwargs)


def build_dataset(cfg: Config, tok=None) -> Dataset:
    """The problem sequence nano-grpo trains on: steps * prompts_per_step problems, in order.

    Without `data.prefill` the prompts stay conversational and TRL applies the chat template.
    With it, TRL has no way to append text after the assistant header, so each prompt is
    rendered here (chat template + prefill) as a plain string, which TRL tokenizes as is:
    the same token ids as nano-grpo's `prompt_ids(tok, messages, prefill)`.
    """
    from nano_grpo.train import _Sampler

    problems = _Sampler(cfg).next_batch(cfg.train.steps * cfg.rollout.prompts_per_step)
    if cfg.data.prefill:
        if tok is None:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(cfg.model.name)

        def render(m):
            text = tok.apply_chat_template(m, add_generation_prompt=True, tokenize=False)
            return text + cfg.data.prefill
    else:
        def render(m):
            return m

    return Dataset.from_list(
        [{"prompt": render(p.messages), "target": p.target, "id": p.id} for p in problems]
    )


def _text(completion) -> str:
    if isinstance(completion, str):
        return completion
    return "".join(m["content"] for m in completion)  # conversational: list of messages


def make_reward_funcs(task: str, pool: RewardPool | None = None) -> list[Callable]:
    """Two TRL reward functions, ``format`` and ``correct``, from one scoring pass per batch."""
    fn = REWARD_FNS[task]
    cache: dict = {}

    def scores(completions, target) -> list[dict[str, float]]:
        texts = [_text(c) for c in completions]
        key = (tuple(texts), json.dumps(target, sort_keys=True, default=str))
        if key not in cache:
            cache.clear()
            cache[key] = (
                pool.score(task, texts, list(target)) if pool is not None
                else [fn(c, tg) for c, tg in zip(texts, target, strict=True)]
            )
        return cache[key]

    def make(component: str) -> Callable:
        def reward(prompts, completions, target, **kwargs) -> list[float]:
            return [s[component] for s in scores(completions, target)]

        reward.__name__ = component
        return reward

    return [make(k) for k in REWARD_KEYS]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="section.key=value")
    ap.add_argument("--no-vllm", action="store_true", help="generate with HF generate()")
    args = ap.parse_args()
    overrides = args.set + (["rollout.backend=hf"] if args.no_vllm else [])
    cfg = load_config(args.config, overrides)

    grpo_args = build_grpo_config(cfg)
    os.makedirs(grpo_args.output_dir, exist_ok=True)
    resolved = {"nano_config": config_to_dict(cfg), "trl_version": __import__("trl").__version__}
    with open(os.path.join(grpo_args.output_dir, "config.json"), "w") as f:
        json.dump({**resolved, "grpo_config": grpo_args.to_dict()}, f, indent=2, default=str)
    print(f"seed={cfg.train.seed} config={json.dumps(resolved)}", flush=True)

    if cfg.log.wandb_project:
        os.environ.setdefault("WANDB_PROJECT", cfg.log.wandb_project)
    with RewardPool(cfg.reward.num_workers, cfg.reward.timeout_s) as pool:
        trainer = GRPOTrainer(
            model=cfg.model.name,
            reward_funcs=make_reward_funcs(cfg.data.task, pool),
            args=grpo_args,
            train_dataset=build_dataset(cfg),
        )
        trainer.train()
    trainer.save_model(os.path.join(grpo_args.output_dir, "final"))  # model + tokenizer
    for rec in trainer.state.log_history:
        print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
