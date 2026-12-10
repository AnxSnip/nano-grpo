import pytest

from nano_grpo.rewards.countdown import countdown_reward

T = {"numbers": [3, 5, 7, 2], "target": 24}


def wrap(s):
    return f"<think>ok</think><answer>{s}</answer>"


@pytest.mark.parametrize(
    "text,fmt,cor",
    [
        (wrap("(5 - 2) * 7 + 3"), 0.1, 1.0),
        (wrap("(5 + 7) * (3 - 2)"), 0.1, 0.0),
        (wrap("(7 - 3) * (5 + 2) - 4"), 0.1, 0.0),
        (wrap("(7 + 5) * (3 - 2) * 2"), 0.1, 0.0),
        (wrap("9**9**9"), 0.1, 0.0),
        (wrap("__import__('os').system('ls')"), 0.1, 0.0),
        (wrap("(5 - 2) * 7 + 3 = 24"), 0.1, 0.0),
        (wrap("-3 + 5 * 7 - 2 * 4"), 0.1, 0.0),
        (wrap("(" * 10000), 0.1, 0.0),
        (wrap("7 / (5 - 3 - 2)"), 0.1, 0.0),
        ("(5 - 2) * 7 + 3", 0.0, 0.0),
        (wrap("1") + wrap("(5 - 2) * 7 + 3"), 0.0, 0.0),
        ("<answer>(5 - 2) * 7 + 3", 0.0, 0.0),
        (wrap("1") + "<answer>(5 - 2) * 7 + 3", 0.0, 0.0),
        (wrap("  (5 - 2) * 7 + 3 \n"), 0.1, 1.0),
        (wrap("True + 5 * 7 - 2 * 4"), 0.1, 0.0),
    ],
)
def test_countdown_reward(text, fmt, cor):
    assert countdown_reward(text, T) == {"format": fmt, "correct": cor}


def test_one_megabyte_output_is_zero():
    assert countdown_reward("x" * 1_000_000, T) == {"format": 0.0, "correct": 0.0}
