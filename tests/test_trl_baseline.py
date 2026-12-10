"""TRL baseline: GRPOConfig built from the shared nano-grpo config file."""

import importlib.util
from pathlib import Path

import pytest

from nano_grpo.config import load_config

pytestmark = pytest.mark.baseline

ROOT = Path(__file__).resolve().parents[1]


def _script(name: str):
    pytest.importorskip("trl")
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def baseline():
    return _script("trl_baseline")


def _cfg(*overrides):
    return load_config(str(ROOT / "configs" / "countdown_0.5b.yaml"), list(overrides))


def test_mapping(baseline):
    args = baseline.build_grpo_config(_cfg())
    assert args.num_generations == 8
    assert args.beta == 0.04
    assert args.loss_type == "grpo"
    assert args.epsilon == 0.2
    assert args.epsilon_high is None
    assert args.scale_rewards == "group"
    assert args.max_completion_length == 512
    assert args.temperature == 1.0 and args.top_p == 1.0
    assert args.learning_rate == 1e-6 and args.max_grad_norm == 1.0 and args.seed == 0
    assert args.use_vllm is True and args.vllm_mode == "colocate"
    assert args.max_steps == 200
    assert args.lr_scheduler_type == "constant"
    # one optimizer step = prompts_per_step * group_size completions, one generation per step
    assert args.per_device_train_batch_size * args.gradient_accumulation_steps == 16 * 8
    assert args.generation_batch_size == 16 * 8
    assert args.num_iterations == 1
    assert args.vllm_importance_sampling_correction is False
    assert args.use_bias_correction_kl is False  # nano-grpo: plain k3 KL (TRL default: True)
    assert args.shuffle_dataset is False
    # fp32 master weights + bf16 autocast (TRL's default); a "dtype" here would train pure bf16
    assert "dtype" not in (args.model_init_kwargs or {})
    assert args.bf16 is True

    assert baseline.build_grpo_config(_cfg("loss.loss_agg=token")).loss_type == "dapo"
    assert baseline.build_grpo_config(_cfg("loss.loss_agg=dr_grpo")).loss_type == "dr_grpo"
    assert baseline.build_grpo_config(_cfg("loss.adv_norm=none")).scale_rewards == "none"
    assert baseline.build_grpo_config(_cfg("loss.clip_high=0.28")).epsilon_high == 0.28
    assert baseline.build_grpo_config(_cfg("rollout.backend=hf")).use_vllm is False


def test_indivisible_batch_rejected(baseline):
    with pytest.raises(ValueError, match="micro_batch_size"):
        baseline.build_grpo_config(_cfg("train.micro_batch_size=7"))


def test_reward_funcs_split_format_and_correct(baseline):
    fmt, cor = baseline.make_reward_funcs("countdown")
    assert fmt.__name__ == "format" and cor.__name__ == "correct"
    good = [{"role": "assistant", "content": "<think>x</think><answer>(1+2)*3</answer>"}]
    bad = [{"role": "assistant", "content": "no tags"}]
    target = {"numbers": [1, 2, 3], "target": 9}
    kw = {"prompts": [None, None], "completions": [good, bad], "target": [target, target]}
    assert fmt(**kw) == [pytest.approx(0.1), 0.0]
    assert cor(**kw) == [1.0, 0.0]


def test_dataset_matches_nano_stream(baseline):
    from nano_grpo.data.countdown import CountdownStream

    cfg = load_config(str(ROOT / "configs" / "tiny_cpu.yaml"))
    ds = baseline.build_dataset(cfg)
    n = cfg.train.steps * cfg.rollout.prompts_per_step
    assert len(ds) == n
    stream = CountdownStream(cfg.train.seed, cfg.data.num_numbers)
    first = stream.next_batch(cfg.rollout.prompts_per_step)
    assert ds[0]["prompt"] == first[0].messages
    assert ds[0]["target"] == first[0].target


def test_dataset_with_prefill_tokenizes_like_nano(baseline, tiny_tok):
    """With data.prefill, TRL gets a rendered string prompt; TRL tokenizes string prompts with
    processing_class(text=...) (grpo_trainer.py:1874), which must give nano's prompt_ids."""
    from nano_grpo.data.countdown import CountdownStream
    from nano_grpo.data.prompts import prompt_ids

    cfg = load_config(str(ROOT / "configs" / "tiny_cpu.yaml"), ["data.prefill=<think>"])
    ds = baseline.build_dataset(cfg, tiny_tok)
    first = CountdownStream(cfg.train.seed, cfg.data.num_numbers).next_batch(2)
    assert all(isinstance(p, str) and p.endswith("<think>") for p in ds["prompt"])
    trl_ids = tiny_tok(text=ds["prompt"][:2])["input_ids"]
    nano_ids = [prompt_ids(tiny_tok, p.messages, "<think>") for p in first]
    assert [list(x) for x in trl_ids] == nano_ids


def test_dataset_without_prefill_stays_conversational(baseline, tiny_tok):
    cfg = load_config(str(ROOT / "configs" / "tiny_cpu.yaml"))
    assert isinstance(baseline.build_dataset(cfg, tiny_tok)[0]["prompt"], list)


def test_main_saves_final_model(baseline, tmp_path):
    import os
    import subprocess
    import sys

    from transformers import AutoModelForCausalLM

    # Subprocess with CUDA hidden: a visible-but-unusable GPU (old driver) breaks torch's
    # optimizer health check even with use_cpu=True.
    cmd = [
        sys.executable, str(ROOT / "scripts" / "trl_baseline.py"),
        "--config", str(ROOT / "configs" / "tiny_cpu.yaml"), "--no-vllm",
        "--set", f"train.out_dir={tmp_path}", "--set", "train.steps=1",
        "--set", "log.run_name=trl_tiny",
    ]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    proc = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stderr[-3000:]
    final = tmp_path / "trl_tiny" / "final"
    assert (final / "config.json").exists()
    AutoModelForCausalLM.from_pretrained(final)
