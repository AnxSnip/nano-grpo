"""One identical batch: nano-grpo's grpo_loss == TRL GRPOTrainer._compute_loss (CPU, fp32)."""

import importlib.util
from pathlib import Path

import pytest

pytestmark = pytest.mark.baseline

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def results():
    pytest.importorskip("trl")
    spec = importlib.util.spec_from_file_location(
        "compare_one_batch", ROOT / "scripts" / "compare_one_batch.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return {(r["loss_agg"], r["beta"]): r for r in mod.compare()}


@pytest.mark.parametrize("beta", [0.0, 0.04])
@pytest.mark.parametrize("loss_agg", ["grpo", "token", "dr_grpo"])
def test_loss_parity(results, loss_agg, beta):
    r = results[(loss_agg, beta)]
    assert r["clip_frac"] > 0  # the batch exercises clipping, not just ratio == 1
    assert abs(r["nano"] - r["trl"]) < 1e-5, r
    assert abs(r["nano_on_trl_logp"] - r["trl"]) < 1e-5, r
    assert r["logp_max_abs_diff"] < 1e-5, r
    assert r["grad_max_abs_diff"] < 1e-5, r
    if beta > 0:  # TRL's default use_bias_correction_kl=True is a different KL term
        assert abs(r["trl_default_bias_kl"] - r["trl"]) > 1e-6, r


def test_advantage_parity(results):
    r = next(iter(results.values()))
    assert r["adv_max_abs_diff"] < 1e-6


def test_prompt_ids_match_trl_chat_template(tiny_tok):
    """TRL 1.19 tokenizes prompts with apply_chat_template(conversation=..., tokenize=True,
    add_generation_prompt=True, return_dict=True) (grpo_trainer.py:1853); nano uses prompt_ids."""
    from nano_grpo.data.countdown import CountdownStream
    from nano_grpo.data.prompts import gsm8k_messages, prompt_ids

    convs = [p.messages for p in CountdownStream(0, 4).next_batch(3)] + [
        gsm8k_messages("Tom has 3 apples and buys 2,500 more. How many does he have?"),
        gsm8k_messages("A train leaves at 9:15 and travels 120 km at 80 km/h. When?"),
    ]
    trl_ids = tiny_tok.apply_chat_template(
        conversation=convs, add_generation_prompt=True, tokenize=True, return_dict=True,
    )["input_ids"]
    assert [list(x) for x in trl_ids] == [prompt_ids(tiny_tok, m) for m in convs]
