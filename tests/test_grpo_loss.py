import math

import pytest
import torch

from nano_grpo.config import LossCfg
from nano_grpo.learner.grpo_loss import (
    aggregate,
    group_advantages,
    grpo_loss,
    kl_k3,
    zero_variance_groups,
)


def test_advantages_std_and_none():
    r = torch.tensor([1.0, 0.0, 1.0, 1.0])
    torch.testing.assert_close(
        group_advantages(r, 2, "std"), torch.tensor([0.7071, -0.7071, 0.0, 0.0]), atol=1e-3, rtol=0
    )
    torch.testing.assert_close(group_advantages(r, 2, "none"), torch.tensor([0.5, -0.5, 0.0, 0.0]))
    assert zero_variance_groups(r, 2).tolist() == [False, True]


def test_advantages_group_size_one_raises():
    with pytest.raises(ValueError):
        group_advantages(torch.tensor([1.0, 0.0]), 1, "std")


def test_aggregate_modes():
    per_tok = torch.tensor([[2.0, 9.0, 9.0], [1.0, 1.0, 1.0]])
    mask = torch.tensor([[1, 0, 0], [1, 1, 1]]).float()
    assert aggregate(per_tok, mask, "grpo", 3).item() == pytest.approx(1.5)
    assert aggregate(per_tok, mask, "token", 3).item() == pytest.approx(1.25)
    assert aggregate(per_tok, mask, "dr_grpo", 3).item() == pytest.approx(5 / 6)


def test_aggregate_empty_row_is_zero_not_nan():
    per_tok = torch.tensor([[2.0, 2.0], [7.0, 7.0]])
    mask = torch.tensor([[1, 1], [0, 0]]).float()
    out = aggregate(per_tok, mask, "grpo", 2)
    assert not torch.isnan(out)
    assert out.item() == pytest.approx(1.0)  # (2 + 0) / 2 sequences
    assert not torch.isnan(aggregate(per_tok, torch.zeros(2, 2), "token", 2))


@pytest.mark.parametrize(
    "adv,ratio,clip_high,expected_loss,clipped",
    [
        (1.0, 1.5, None, -1.2, True),
        (-1.0, 0.5, None, 0.8, True),
        (1.0, 1.5, 0.28, -1.28, True),
        (1.0, 1.1, None, -1.1, False),
        (-1.0, 1.5, None, 1.5, False),
    ],
)
def test_clipping(adv, ratio, clip_high, expected_loss, clipped):
    old = torch.zeros(1, 1)
    logp = torch.log(torch.tensor([[ratio]]))
    cfg = LossCfg(kl_beta=0.0, clip_high=clip_high)
    loss, m = grpo_loss(logp, old, None, torch.tensor([adv]), torch.ones(1, 1), cfg, max_len=1)
    assert loss.item() == pytest.approx(expected_loss, abs=1e-5)
    assert m["clip_frac"] == float(clipped)


def test_kl_k3_values():
    assert kl_k3(torch.tensor(0.0), torch.tensor(0.0)).item() == 0.0
    assert kl_k3(torch.tensor(0.0), torch.log(torch.tensor(2.0))).item() == pytest.approx(
        0.3069, abs=1e-4
    )


def test_kl_term_added_with_beta():
    logp = torch.zeros(1, 1)
    ref = torch.full((1, 1), math.log(2.0))
    cfg = LossCfg(kl_beta=0.04)
    loss, m = grpo_loss(logp, logp, ref, torch.tensor([0.0]), torch.ones(1, 1), cfg, max_len=1)
    assert loss.item() == pytest.approx(0.04 * 0.3069, abs=1e-5)
    assert m["kl"] == pytest.approx(0.3069, abs=1e-4)
    assert m["ratio_mean"] == pytest.approx(1.0)


def test_kl_omitted_without_ref():
    logp = torch.zeros(1, 1)
    adv, mask = torch.tensor([0.0]), torch.ones(1, 1)
    loss, m = grpo_loss(logp, logp, None, adv, mask, LossCfg(), max_len=1)
    assert loss.item() == 0.0 and m["kl"] == 0.0


def test_on_policy_gradient_is_minus_adv_over_len():
    logp = torch.zeros(2, 3, requires_grad=True)
    mask = torch.tensor([[1, 1, 0], [1, 1, 1]]).float()
    loss, _ = grpo_loss(
        logp, logp.detach(), None, torch.tensor([1.0, -1.0]), mask, LossCfg(kl_beta=0.0), max_len=3
    )
    loss.backward()
    torch.testing.assert_close(
        logp.grad, torch.tensor([[-0.25, -0.25, 0.0], [1 / 6, 1 / 6, 1 / 6]])
    )
