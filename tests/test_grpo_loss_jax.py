import math

import numpy as np
import pytest
import torch

jax = pytest.importorskip("jax")
jax.config.update("jax_platforms", "cpu")
import jax.numpy as jnp  # noqa: E402

from nano_grpo.config import LossCfg  # noqa: E402
from nano_grpo.learner import grpo_loss as tl  # noqa: E402
from nano_grpo.learner import grpo_loss_jax as jl  # noqa: E402


def test_advantages_std_and_none():
    r = jnp.array([1.0, 0.0, 1.0, 1.0])
    np.testing.assert_allclose(
        jl.group_advantages(r, 2, "std"), [0.7071, -0.7071, 0.0, 0.0], atol=1e-3
    )
    np.testing.assert_allclose(jl.group_advantages(r, 2, "none"), [0.5, -0.5, 0.0, 0.0])
    assert jl.zero_variance_groups(r, 2).tolist() == [False, True]


def test_advantages_group_size_one_raises():
    with pytest.raises(ValueError):
        jl.group_advantages(jnp.array([1.0, 0.0]), 1, "std")


def test_aggregate_modes():
    per_tok = jnp.array([[2.0, 9.0, 9.0], [1.0, 1.0, 1.0]])
    mask = jnp.array([[1, 0, 0], [1, 1, 1]], dtype=jnp.float32)
    assert float(jl.aggregate(per_tok, mask, "grpo", 3)) == pytest.approx(1.5)
    assert float(jl.aggregate(per_tok, mask, "token", 3)) == pytest.approx(1.25)
    assert float(jl.aggregate(per_tok, mask, "dr_grpo", 3)) == pytest.approx(5 / 6)


def test_aggregate_empty_row_and_nonfinite_padding_are_not_nan():
    per_tok = jnp.array([[2.0, 2.0], [jnp.inf, jnp.nan]])
    mask = jnp.array([[1, 1], [0, 0]], dtype=jnp.float32)
    out = jl.aggregate(per_tok, mask, "grpo", 2)
    assert float(out) == pytest.approx(1.0)
    assert not jnp.isnan(jl.aggregate(per_tok, jnp.zeros((2, 2)), "token", 2))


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
    old = jnp.zeros((1, 1))
    logp = jnp.log(jnp.array([[ratio]]))
    cfg = LossCfg(kl_beta=0.0, clip_high=clip_high)
    loss, m = jl.grpo_loss(logp, old, None, jnp.array([adv]), jnp.ones((1, 1)), cfg, max_len=1)
    assert float(loss) == pytest.approx(expected_loss, abs=1e-5)
    assert float(m["clip_frac"]) == float(clipped)


def test_kl_k3_values():
    assert float(jl.kl_k3(jnp.array(0.0), jnp.array(0.0))) == 0.0
    assert float(jl.kl_k3(jnp.array(0.0), jnp.log(jnp.array(2.0)))) == pytest.approx(
        0.3069, abs=1e-4
    )


def test_kl_term_added_with_beta_and_omitted_without_ref():
    logp = jnp.zeros((1, 1))
    ref = jnp.full((1, 1), math.log(2.0))
    adv, mask = jnp.array([0.0]), jnp.ones((1, 1))
    loss, m = jl.grpo_loss(logp, logp, ref, adv, mask, LossCfg(kl_beta=0.04), max_len=1)
    assert float(loss) == pytest.approx(0.04 * 0.3069, abs=1e-5)
    assert float(m["kl"]) == pytest.approx(0.3069, abs=1e-4)
    assert float(m["ratio_mean"]) == pytest.approx(1.0)
    loss, m = jl.grpo_loss(logp, logp, None, adv, mask, LossCfg(), max_len=1)
    assert float(loss) == 0.0 and float(m["kl"]) == 0.0


def test_on_policy_gradient_is_minus_adv_over_len():
    logp = jnp.zeros((2, 3))
    mask = jnp.array([[1, 1, 0], [1, 1, 1]], dtype=jnp.float32)
    adv = jnp.array([1.0, -1.0])
    cfg = LossCfg(kl_beta=0.0)

    # old_logp is stop_gradient-ed internally, so pass the same values explicitly
    def f(lp):
        return jl.grpo_loss(lp, jax.lax.stop_gradient(lp), None, adv, mask, cfg, 3)[0]

    g = jax.grad(f)(logp)
    np.testing.assert_allclose(g, [[-0.25, -0.25, 0.0], [1 / 6, 1 / 6, 1 / 6]], atol=1e-6)


@pytest.mark.parametrize("adv_norm", ["std", "none"])
@pytest.mark.parametrize("loss_agg", ["grpo", "token", "dr_grpo"])
@pytest.mark.parametrize("clip_high", [None, 0.28])
@pytest.mark.parametrize("kl_beta", [0.0, 0.04])
def test_matches_torch(adv_norm, loss_agg, clip_high, kl_beta):
    rng = np.random.default_rng(0)
    B, G, T = 4, 4, 12
    rewards = rng.integers(0, 2, size=B * G).astype(np.float32)
    logp, old, ref = (rng.normal(-1.0, 0.3, size=(B * G, T)).astype(np.float32) for _ in range(3))
    lens = rng.integers(1, T + 1, size=B * G)
    mask = (np.arange(T)[None, :] < lens[:, None]).astype(np.float32)
    cfg = LossCfg(adv_norm=adv_norm, loss_agg=loss_agg, clip_high=clip_high, kl_beta=kl_beta)

    t_adv = tl.group_advantages(torch.from_numpy(rewards), G, adv_norm)
    t_logp = torch.from_numpy(logp).requires_grad_(True)
    t_loss, t_m = tl.grpo_loss(
        t_logp, torch.from_numpy(old), torch.from_numpy(ref), t_adv, torch.from_numpy(mask), cfg, T
    )
    t_loss.backward()

    j_adv = jl.group_advantages(jnp.asarray(rewards), G, adv_norm)

    def f(lp):
        args = (jnp.asarray(old), jnp.asarray(ref), j_adv, jnp.asarray(mask), cfg, T)
        return jl.grpo_loss(lp, *args)

    (j_loss, j_m), j_grad = jax.value_and_grad(f, has_aux=True)(jnp.asarray(logp))

    np.testing.assert_allclose(j_adv, t_adv.numpy(), atol=1e-5)
    np.testing.assert_allclose(float(j_loss), t_loss.item(), atol=1e-5)
    for k in ("clip_frac", "kl", "ratio_mean"):
        np.testing.assert_allclose(float(j_m[k]), t_m[k], atol=1e-5)
    np.testing.assert_allclose(j_grad, t_logp.grad.numpy(), atol=1e-5)


def test_jit_matches_eager():
    # LossCfg is a non-frozen (unhashable) dataclass: pass its fields as static scalars.
    rng = np.random.default_rng(1)
    logp, old, ref = (jnp.asarray(rng.normal(-1, 0.3, (6, 5)), dtype=jnp.float32) for _ in range(3))
    adv = jnp.asarray(rng.normal(size=6), dtype=jnp.float32)
    mask = jnp.asarray(rng.integers(0, 2, (6, 5)), dtype=jnp.float32)
    cfg = LossCfg(loss_agg="token", clip_high=0.28)

    @jax.jit
    def jitted(lp, o, r, a, m):
        return jl.grpo_loss(lp, o, r, a, m, cfg, 5)

    eager_loss, eager_m = jl.grpo_loss(logp, old, ref, adv, mask, cfg, 5)
    jit_loss, jit_m = jitted(logp, old, ref, adv, mask)
    np.testing.assert_allclose(jit_loss, eager_loss, atol=1e-6)
    for k in eager_m:
        np.testing.assert_allclose(jit_m[k], eager_m[k], atol=1e-6)
