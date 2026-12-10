import copy
import dataclasses
import math

import pytest
import torch

from nano_grpo.config import Config, DataCfg, LossCfg, ModelCfg, RolloutCfg, TrainCfg
from nano_grpo.learner.batch import build_batch, completion_logprobs
from nano_grpo.learner.trainer import Learner
from nano_grpo.rollout.types import Completion


def make_cfg(micro=8, **loss):
    return Config(
        model=ModelCfg(name="tiny", dtype="float32", grad_checkpointing=False),
        data=DataCfg(task="countdown"),
        train=TrainCfg(steps=1, lr=1e-3, micro_batch_size=micro, grad_clip=1e6),
        rollout=RolloutCfg(group_size=2, max_completion_len=8),
        loss=LossCfg(**loss),
    )


def make_batch(tok, n=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    prompts, comps = [], []
    for i in range(n // 2):
        prompts.append(torch.randint(10, 100, (3 + i % 3,), generator=g).tolist())
        comps.append([
            Completion("", torch.randint(10, 100, (2 + (2 * i + j) % 5,), generator=g).tolist(),
                       "stop")
            for j in range(2)
        ])
    adv = torch.randn(n, generator=g)
    return build_batch(prompts, comps, adv, torch.zeros(n), tok.pad_token_id)


def perturbed_ref(model):
    ref = copy.deepcopy(model)
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for p in ref.parameters():
            p.add_(0.05 * torch.randn(p.shape, generator=g))
    return ref.eval().requires_grad_(False)


@pytest.mark.parametrize("agg", ["grpo", "token", "dr_grpo"])
def test_microbatching_equals_full_batch(tiny_model, tiny_tok, agg):
    batch = make_batch(tiny_tok)
    ref = perturbed_ref(tiny_model)
    grads = []
    for micro in (2, 8):
        m = copy.deepcopy(tiny_model)
        Learner(make_cfg(micro, loss_agg=agg), m, ref).train_step(batch)
        grads.append([p.grad.clone() for p in m.parameters()])
    assert any(g.abs().sum() > 0 for g in grads[0])
    for a, b in zip(*grads, strict=True):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=0)


def test_positive_advantage_increases_logprob(tiny_model, tiny_tok):
    m = copy.deepcopy(tiny_model)
    prompts = [[5, 6, 7]]
    comps = [[Completion("", [20, 21, 22], "stop"), Completion("", [30, 31, 32], "stop")]]
    batch = build_batch(prompts, comps, torch.tensor([1.0, -1.0]), torch.tensor([1.0, 0.0]),
                        tiny_tok.pad_token_id)

    def seq_logp():
        with torch.no_grad():
            return (completion_logprobs(m, batch, 1.0) * batch.completion_mask).sum(1)

    before = seq_logp()
    learner = Learner(make_cfg(kl_beta=0.0), m, None)
    for _ in range(5):
        learner.train_step(batch)
    after = seq_logp()
    assert after[0] > before[0] and after[1] < before[1]


def test_dynamic_sampling_all_zero_variance_returns_empty(tiny_model):
    learner = Learner(make_cfg(kl_beta=0.0, dynamic_sampling=True), copy.deepcopy(tiny_model), None)
    assert learner.select_rows(torch.tensor([1.0, 1.0, 0.0, 0.0]), 2).numel() == 0


def test_dynamic_sampling_keeps_mixed_groups_and_default_keeps_all(tiny_model):
    r = torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    on = Learner(make_cfg(kl_beta=0.0, dynamic_sampling=True), copy.deepcopy(tiny_model), None)
    assert on.select_rows(r, 2).tolist() == [2, 3]
    off = Learner(make_cfg(kl_beta=0.0), copy.deepcopy(tiny_model), None)
    assert off.select_rows(r, 2).tolist() == [0, 1, 2, 3, 4, 5]


def test_no_ref_model_when_beta_zero(tiny_model, tiny_tok):
    learner = Learner(make_cfg(kl_beta=0.0), copy.deepcopy(tiny_model), None)
    metrics = learner.train_step(make_batch(tiny_tok))
    assert metrics["kl"] == 0.0
    assert set(metrics) == {"loss", "kl", "clip_frac", "entropy", "grad_norm", "num_rows"}
    assert all(isinstance(v, float) and math.isfinite(v) for v in metrics.values())
    assert metrics["num_rows"] == 8.0


def test_beta_positive_requires_ref_model(tiny_model):
    with pytest.raises(ValueError, match="ref_model"):
        Learner(make_cfg(kl_beta=0.04), copy.deepcopy(tiny_model), None)


def test_kl_positive_with_perturbed_ref(tiny_model, tiny_tok):
    learner = Learner(make_cfg(), copy.deepcopy(tiny_model), perturbed_ref(tiny_model))
    m = learner.train_step(make_batch(tiny_tok))
    assert m["kl"] > 0 and m["entropy"] > 0 and m["grad_norm"] > 0
    assert dataclasses.is_dataclass(learner.cfg)


def test_learner_rejects_non_fp32_params(tiny_model):
    # Pure-bf16 weights + AdamW at lr 1e-6 cannot move most weights (0.02 + 1e-6 == 0.02).
    with pytest.raises(ValueError, match="float32"):
        Learner(make_cfg(kl_beta=0.0), copy.deepcopy(tiny_model).to(torch.bfloat16), None)


def test_one_policy_forward_per_micro_batch(tiny_model, tiny_tok):
    m = copy.deepcopy(tiny_model)
    calls = []
    m.register_forward_hook(lambda *_: calls.append(1))
    learner = Learner(make_cfg(micro=4), m, perturbed_ref(tiny_model))
    metrics = learner.train_step(make_batch(tiny_tok))
    assert len(calls) == 2  # 8 rows / micro 4; old_logp == logp.detach() in sync mode
    assert metrics["clip_frac"] == 0.0  # ratio == 1 with one update per batch


def test_explicit_old_logp_path(tiny_model, tiny_tok):
    batch = make_batch(tiny_tok)
    m = copy.deepcopy(tiny_model)
    with torch.no_grad():
        cur = completion_logprobs(m, batch, 1.0)
    old = (cur + 0.5 * torch.randn(cur.shape, generator=torch.Generator().manual_seed(2)))
    old = old * batch.completion_mask
    metrics = Learner(make_cfg(micro=4, kl_beta=0.0), m, None).train_step(batch, old_logp=old)
    assert metrics["clip_frac"] > 0


def test_entropy_is_outside_autograd_graph(tiny_model, tiny_tok):
    lp, ent = completion_logprobs(tiny_model, make_batch(tiny_tok), 1.0, with_entropy=True)
    assert lp.requires_grad and not ent.requires_grad
