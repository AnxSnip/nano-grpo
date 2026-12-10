import json
import math

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from nano_grpo import train
from nano_grpo.config import load_config
from nano_grpo.data.prompts import prompt_ids
from nano_grpo.learner.trainer import Learner
from nano_grpo.rewards import REWARD_KEYS, RewardPool
from nano_grpo.train import run, save_checkpoint


def _cfg(tmp_path, *extra):
    return load_config("configs/tiny_cpu.yaml", [f"train.out_dir={tmp_path}", *extra])


def test_tiny_e2e(tmp_path):
    run(_cfg(tmp_path, "train.save_every=2"))
    (run_dir,) = tmp_path.glob("*")
    for ckpt in ("final", "step_2", "step_4"):
        assert (run_dir / ckpt / "config.json").exists(), ckpt
    assert not (run_dir / "step_5").exists()
    reloaded = AutoModelForCausalLM.from_pretrained(run_dir / "final")
    assert AutoTokenizer.from_pretrained(run_dir / "final").eos_token is not None
    assert all(torch.isfinite(p).all() for p in reloaded.parameters())
    assert (run_dir / "config.yaml").exists() and (run_dir / "samples.jsonl").exists()
    lines = (run_dir / "metrics.jsonl").read_text().splitlines()
    assert len(lines) == 5
    rec = json.loads(lines[-1])
    assert all(math.isfinite(v) for v in rec.values() if isinstance(v, float))
    assert rec["sync/learner_hash"] == rec["sync/generator_hash"]
    for k in ("reward/total", "len/mean", "zero_var_frac", "skipped_step", "loss",
              "time/generate", "frac/train", "eval/pass@1_greedy"):
        assert k in rec, k
    assert "eval/pass@1_greedy" not in json.loads(lines[0])  # eval only at step 5


def test_tiny_e2e_all_zero_variance(tmp_path, monkeypatch):
    zeros = {k: 0.0 for k in REWARD_KEYS}
    monkeypatch.setattr(
        RewardPool, "score", lambda self, task, comps, targets: [dict(zeros) for _ in comps]
    )
    snap = {}
    orig_init = Learner.__init__

    def spy(self, *a, **k):
        orig_init(self, *a, **k)
        snap["model"] = self.model
        snap["before"] = {n: p.detach().clone() for n, p in self.model.named_parameters()}

    monkeypatch.setattr(Learner, "__init__", spy)
    cfg = _cfg(tmp_path, "loss.dynamic_sampling=true", "loss.kl_beta=0")
    run(cfg)
    (run_dir,) = tmp_path.glob("*")
    recs = [json.loads(x) for x in (run_dir / "metrics.jsonl").read_text().splitlines()]
    assert len(recs) == 5
    for r in recs:
        assert r["skipped_step"] == 1 and r["zero_var_frac"] == 1.0
        assert all(math.isfinite(v) for v in r.values() if isinstance(v, float))
        assert "sync/learner_hash" not in r
    for n, p in snap["model"].named_parameters():
        assert torch.equal(p, snap["before"][n]), n


def test_prompt_ids_matches_template(tiny_tok):
    msgs = [{"role": "user", "content": "hi"}]
    ids = prompt_ids(tiny_tok, msgs)
    text = tiny_tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    assert tiny_tok.decode(ids) == text


def test_prompt_ids_prefill_follows_assistant_header(tiny_tok):
    msgs = [{"role": "user", "content": "hi"}]
    ids = prompt_ids(tiny_tok, msgs, prefill="<think>")
    text = tiny_tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    assert tiny_tok.decode(ids) == text + "<think>"
    assert len(ids) > len(prompt_ids(tiny_tok, msgs))


def _spy_learner(monkeypatch):
    snap = {}
    orig_init = Learner.__init__

    def spy(self, *a, **k):
        orig_init(self, *a, **k)
        snap["model"] = self.model
        snap["before"] = {n: p.detach().clone() for n, p in self.model.named_parameters()}

    monkeypatch.setattr(Learner, "__init__", spy)
    return snap


def _alternating_rewards(monkeypatch):
    def score(self, task, comps, targets):
        return [{"format": 0.1 * (i % 2), "correct": 0.0} for i in range(len(comps))]

    monkeypatch.setattr(RewardPool, "score", score)


def test_bf16_config_trains_fp32_master_weights(tmp_path, monkeypatch):
    _alternating_rewards(monkeypatch)
    snap = _spy_learner(monkeypatch)
    run(_cfg(tmp_path, "model.dtype=bfloat16", "train.lr=1e-6", "train.steps=1"))
    model = snap["model"]
    assert all(p.dtype == torch.float32 for p in model.parameters())
    name = "model.layers.0.mlp.down_proj.weight"
    changed = (model.get_parameter(name) != snap["before"][name]).float().mean().item()
    assert changed > 0.9, changed


def test_reward_failures_logged_per_step(tmp_path, monkeypatch):
    zeros = {k: 0.0 for k in REWARD_KEYS}

    def score(self, task, comps, targets):
        self.timeouts += 1
        self.errors += 2
        return [dict(zeros) for _ in comps]

    monkeypatch.setattr(RewardPool, "score", score)
    run(_cfg(tmp_path, "train.steps=2", "train.eval_every=100", "loss.kl_beta=0"))
    (run_dir,) = tmp_path.glob("*")
    recs = [json.loads(x) for x in (run_dir / "metrics.jsonl").read_text().splitlines()]
    assert [(r["reward/timeouts"], r["reward/errors"]) for r in recs] == [(1, 2), (1, 2)]


def test_save_checkpoint_bf16_roundtrip(tiny_model, tiny_tok, tmp_path):
    save_checkpoint(tiny_model, tiny_tok, tmp_path / "ck", torch.bfloat16)
    assert next(tiny_model.parameters()).dtype == torch.float32  # learner untouched
    re = AutoModelForCausalLM.from_pretrained(tmp_path / "ck", dtype=torch.bfloat16)
    for (n, a), b in zip(tiny_model.state_dict().items(), re.state_dict().values(), strict=True):
        assert torch.equal(a.to(torch.bfloat16), b), n


def test_eval_every_zero_disables_eval(tmp_path):
    run(_cfg(tmp_path, "train.steps=1", "train.eval_every=0"))
    (run_dir,) = tmp_path.glob("*")
    (rec,) = [json.loads(x) for x in (run_dir / "metrics.jsonl").read_text().splitlines()]
    assert not any(k.startswith("eval/") for k in rec)


def test_logger_created_before_models(tmp_path, monkeypatch):
    class Boom(RuntimeError):
        pass

    def no_logger(cfg):
        raise Boom("e.g. missing WANDB_API_KEY")

    loads = []
    monkeypatch.setattr(train, "RunLogger", no_logger)
    monkeypatch.setattr(train.AutoModelForCausalLM, "from_pretrained",
                        lambda *a, **k: loads.append(a))
    with pytest.raises(Boom):
        run(_cfg(tmp_path))
    assert loads == []
