import pytest

from nano_grpo.data.gsm8k import load_gsm8k
from nano_grpo.rewards.gsm8k import gsm8k_reward

T = {"answer": "1200"}


@pytest.mark.parametrize(
    "ans,cor",
    [
        ("1200", 1.0), ("1,200", 1.0), ("$1,200", 1.0), ("1200.00", 1.0), ("1200.", 1.0),
        ("1200 dollars", 0.0), ("1200 or 1300", 0.0), ("\\boxed{1200}", 0.0),
        ("12,00", 0.0), ("", 0.0), ("-1200", 0.0),
    ],
)
def test_gsm8k_reward(ans, cor):
    assert gsm8k_reward(f"<answer>{ans}</answer>", T)["correct"] == cor


def test_negative_target():
    assert gsm8k_reward("<answer>-3</answer>", {"answer": "-3"})["correct"] == 1.0


def test_no_tag_gets_nothing():
    assert gsm8k_reward("The answer is 1200", T) == {"format": 0.0, "correct": 0.0}


@pytest.mark.network
def test_load_counts():
    assert len(load_gsm8k("train")) == 7473 and len(load_gsm8k("test")) == 1319


@pytest.mark.parametrize("ans", ["9" * 5000, "1." + "9" * 5000, "1" + ",000" * 2000])
def test_long_digit_run_is_zero_not_crash(ans):
    r = gsm8k_reward(f"<answer>{ans}</answer>", {"answer": "1"})
    assert r == {"format": 0.1, "correct": 0.0}
