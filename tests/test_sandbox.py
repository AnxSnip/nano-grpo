import time

import pytest

from nano_grpo.rewards import REWARD_KEYS, RewardPool, resolve_reward, total_reward

T = {"numbers": [3, 5, 7, 2], "target": 24}
ZERO = {"format": 0.0, "correct": 0.0}


def wrap(s):
    return f"<think>ok</think><answer>{s}</answer>"


def test_scores_match_direct_call():
    with RewardPool(2) as pool:
        out = pool.score("countdown", [wrap("(5 - 2) * 7 + 3"), "junk"], [T, T])
    assert out == [{"format": 0.1, "correct": 1.0}, ZERO]


def test_timeout_returns_zero_and_pool_recovers():
    with RewardPool(2, timeout_s=0.5) as pool:
        t0 = time.time()
        out = pool.score("tests._slow_rewards:sleepy", ["hang", "ok"], [{}, {}])
        assert time.time() - t0 < 3
        assert out[0] == ZERO and pool.timeouts == 1
        assert pool.score("countdown", [wrap("(5 - 2) * 7 + 3")], [T])[0]["correct"] == 1.0


def test_raising_reward_scores_zero():
    with RewardPool(1) as pool:
        out = pool.score("tests._slow_rewards:boom", ["a"], [{}])
    assert out == [ZERO] and pool.timeouts == 0 and pool.errors == 1


def test_all_items_raising_are_counted():
    with RewardPool(2) as pool:
        out = pool.score("tests._slow_rewards:boom", ["a", "b", "c"], [{}, {}, {}])
    assert out == [ZERO] * 3 and pool.errors == 3


def test_unknown_task_raises():
    with RewardPool(1) as pool:
        with pytest.raises(KeyError):
            pool.score("countdwn", ["a"], [T])


def test_one_megabyte_output():
    with RewardPool(1, timeout_s=2.0) as pool:
        t0 = time.time()
        out = pool.score("countdown", ["x" * 1_000_000], [T])
    assert out == [ZERO] and time.time() - t0 < 2.0


def test_helpers():
    assert REWARD_KEYS == ("format", "correct")
    assert total_reward({"format": 0.1, "correct": 1.0}) == pytest.approx(1.1)
    assert callable(resolve_reward("gsm8k"))
    with pytest.raises(KeyError):
        resolve_reward("nope")


def test_empty_batch():
    with RewardPool(1) as pool:
        assert pool.score("countdown", [], []) == []


def test_timeout_is_per_completion_budget():
    # 4 x 0.3 s on 2 workers takes ~0.6 s: within 0.5 s * ceil(4 / 2), not within one 0.5 s.
    with RewardPool(2, timeout_s=0.5) as pool:
        out = pool.score("tests._slow_rewards:slow", list("abcd"), [{}] * 4)
    assert out == [{"format": 0.1, "correct": 1.0}] * 4 and pool.timeouts == 0


def test_deadline_scales_with_batch_and_is_capped():
    with RewardPool(2, timeout_s=5.0) as pool:
        assert pool.deadline_s(1) == 5.0 and pool.deadline_s(4) == 10.0
        assert pool.deadline_s(1000) == 120.0
