"""One-batch loss parity: nano-grpo `grpo_loss` vs TRL `GRPOTrainer._compute_loss`.

`python scripts/compare_one_batch.py` (CPU, fp32, tiny model). For every loss_agg x beta it builds
one fixed RolloutBatch, then computes
  - nano:  completion_logprobs + grpo_loss (the nano-grpo learner path),
  - trl:   GRPOTrainer._compute_loss on the same tensors (TRL's own code, not a re-implementation),
  - nano_on_trl_logp: grpo_loss on TRL's per-token log-probs (isolates the loss formula),
  - trl_default_bias_kl: TRL with its default use_bias_correction_kl=True (the mapping sets False),
and the max |diff| of per-token log-probs, advantages and parameter gradients.
"""

import importlib.util
import tempfile
from pathlib import Path

import torch
from transformers import AutoTokenizer
from trl import GRPOTrainer
from trl.trainer.utils import nanstd

from nano_grpo.config import load_config
from nano_grpo.data.countdown import CountdownStream
from nano_grpo.data.prompts import gsm8k_messages, prompt_ids
from nano_grpo.learner.batch import build_batch, completion_logprobs
from nano_grpo.learner.grpo_loss import group_advantages, grpo_loss
from nano_grpo.rollout.types import Completion

ROOT = Path(__file__).resolve().parents[1]
G = 4
COMPLETION_LENS = [8, 3, 5, 1, 2, 8, 6, 4]  # varied, includes a full-length and a 1-token row
REWARDS = [1.1, 0.0, 0.1, 1.1, 0.0, 0.1, 0.1, 1.1]
OVERRIDES = [
    f"rollout.group_size={G}", "rollout.prompts_per_step=2", "rollout.max_completion_len=12",
    "rollout.temperature=0.7", "train.micro_batch_size=8", "model.grad_checkpointing=false",
    "model.dtype=float32",
]


def _baseline_module():
    spec = importlib.util.spec_from_file_location("trl_baseline", ROOT / "scripts/trl_baseline.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _batch(cfg, tok):
    """Two prompts of different length (so left padding is exercised), G random completions each."""
    countdown = CountdownStream(cfg.train.seed, cfg.data.num_numbers).next_batch(1)[0]
    prompts = [
        prompt_ids(tok, countdown.messages),
        prompt_ids(tok, gsm8k_messages("What is 2 + 3?")),
    ]
    assert len(prompts[0]) != len(prompts[1])
    g = torch.Generator().manual_seed(0)
    lens = iter(COMPLETION_LENS)
    groups = [
        [
            Completion("", torch.randint(0, 5000, (next(lens),), generator=g).tolist(), "stop")
            for _ in range(G)
        ]
        for _ in prompts
    ]
    rewards = torch.tensor(REWARDS)
    adv = group_advantages(rewards, G, cfg.loss.adv_norm)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    return build_batch(prompts, groups, adv, rewards, pad_id), rewards


def _trl_advantages(rewards: torch.Tensor) -> torch.Tensor:
    """TRL group advantages: grpo_trainer.py:2933-2958 (_generate_and_score_completions)."""
    mean = torch.nanmean(rewards.view(-1, G), dim=1).repeat_interleave(G)
    std = nanstd(rewards.view(-1, G), dim=1).repeat_interleave(G)
    return (rewards - mean) / (std + 1e-4)


def compare() -> list[dict]:
    torch.manual_seed(0)
    baseline = _baseline_module()
    base_cfg = load_config(str(ROOT / "configs/tiny_cpu.yaml"), OVERRIDES)
    tok = AutoTokenizer.from_pretrained(base_cfg.model.name)
    batch, rewards = _batch(base_cfg, tok)
    adv_diff = (batch.advantages - _trl_advantages(rewards)).abs().max().item()

    P, C = batch.prompt_len, batch.completion_mask.shape[1]
    mask = batch.completion_mask
    g = torch.Generator().manual_seed(1)
    d_old = torch.randn(mask.shape, generator=g) * 0.3  # old != current: exercises clipping
    d_ref = torch.randn(mask.shape, generator=g) * 0.3

    results, trl_logp = [], None
    with tempfile.TemporaryDirectory() as out:
        for loss_agg in ("grpo", "token", "dr_grpo"):
            for beta in (0.0, 0.04):
                cfg = load_config(
                    str(ROOT / "configs/tiny_cpu.yaml"),
                    [*OVERRIDES, f"loss.loss_agg={loss_agg}", f"loss.kl_beta={beta}"],
                )
                args = baseline.build_grpo_config(
                    cfg, output_dir=out, use_cpu=True, bf16=False, report_to="none",
                )
                assert args.use_bias_correction_kl is False
                trainer = GRPOTrainer(
                    model=cfg.model.name,
                    reward_funcs=baseline.make_reward_funcs(cfg.data.task),
                    args=args,
                    train_dataset=baseline.build_dataset(cfg),
                    processing_class=tok,
                )
                model = trainer.model
                model.train()  # TRL's "train" loss path; Qwen2 dropout is 0
                trainer.current_gradient_accumulation_steps = args.gradient_accumulation_steps
                assert args.gradient_accumulation_steps == args.steps_per_generation == 1
                params = [p for p in model.parameters() if p.requires_grad]

                # nano-grpo learner path
                logp = completion_logprobs(model, batch, cfg.rollout.temperature)
                old = (logp.detach() + d_old) * mask
                ref = (logp.detach() + d_ref) * mask
                ref_in = ref if beta > 0 else None
                nano, m = grpo_loss(
                    logp, old, ref_in, batch.advantages, mask, cfg.loss,
                    cfg.rollout.max_completion_len,
                )
                nano_grads = torch.autograd.grad(nano, params)

                # TRL, on the same tensors
                inputs = {
                    "prompt_ids": batch.input_ids[:, :P],
                    "prompt_mask": batch.attention_mask[:, :P],
                    "completion_ids": batch.input_ids[:, P:],
                    "completion_mask": mask.long(),
                    "advantages": batch.advantages,
                    "old_per_token_logps": old,
                    "num_items_in_batch": mask.sum(),
                }
                if beta > 0:
                    inputs["ref_per_token_logps"] = ref
                trl = trainer._compute_loss(model, inputs)
                trl_grads = torch.autograd.grad(trl, params)

                with torch.no_grad():
                    if trl_logp is None:  # log-probs do not depend on the loss mode
                        attn = torch.cat([inputs["prompt_mask"], inputs["completion_mask"]], dim=1)
                        trl_logp = trainer._get_per_token_logps_and_entropies(
                            model, batch.input_ids, attn, C
                        )[0]
                    nano_on_trl, _ = grpo_loss(
                        trl_logp, old, ref_in, batch.advantages, mask, cfg.loss,
                        cfg.rollout.max_completion_len,
                    )
                    logp_diff = ((logp.detach() - trl_logp).abs() * mask).max().item()
                    grad_diff = max(
                        (a - b).abs().max().item()
                        for a, b in zip(nano_grads, trl_grads, strict=True)
                    )
                    # TRL's own default (use_bias_correction_kl=True): KL term times the ratio
                    trainer.args.use_bias_correction_kl = True
                    trl_default = trainer._compute_loss(model, inputs).item()
                    trainer.args.use_bias_correction_kl = False
                results.append({
                    "loss_agg": loss_agg, "trl_loss_type": args.loss_type, "beta": beta,
                    "nano": nano.item(), "trl": trl.item(), "nano_on_trl_logp": nano_on_trl.item(),
                    "abs_diff": abs(nano.item() - trl.item()), "logp_max_abs_diff": logp_diff,
                    "grad_max_abs_diff": grad_diff, "adv_max_abs_diff": adv_diff,
                    "clip_frac": m["clip_frac"], "trl_default_bias_kl": trl_default,
                })
    return results


def main() -> None:
    rows = compare()
    print(f"{'loss_agg':8} {'trl':8} {'beta':>5} {'nano':>13} {'trl':>13} {'|diff|':>9} "
          f"{'logp_diff':>9} {'grad_diff':>9} {'clip_frac':>9} {'trl(bias_kl)':>13}")
    for r in rows:
        print(f"{r['loss_agg']:8} {r['trl_loss_type']:8} {r['beta']:5.2f} {r['nano']:13.8f} "
              f"{r['trl']:13.8f} {r['abs_diff']:9.2e} {r['logp_max_abs_diff']:9.2e} "
              f"{r['grad_max_abs_diff']:9.2e} {r['clip_frac']:9.3f} "
              f"{r['trl_default_bias_kl']:13.8f}")
    print(f"advantages max |diff| = {rows[0]['adv_max_abs_diff']:.2e}")
    worst = max(r["abs_diff"] for r in rows)
    print("PARITY OK" if worst < 1e-5 else f"PARITY GAP: max |diff| = {worst:.3e}")


if __name__ == "__main__":
    main()
