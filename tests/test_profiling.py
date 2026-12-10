import time

import pytest

from nano_grpo.utils.profiling import PhaseTimer


def test_phase_timer_fractions_sum_to_one():
    t = PhaseTimer(cuda_sync=False)
    with t("generate"):
        time.sleep(0.03)
    with t("train"):
        time.sleep(0.01)
    with t("generate"):
        time.sleep(0.01)
    s = t.summary()
    assert s["time/generate"] > s["time/train"] > 0
    assert sum(v for k, v in s.items() if k.startswith("frac/")) == pytest.approx(1.0)


def test_phase_timer_resets_after_summary():
    t = PhaseTimer(cuda_sync=False)
    with t("a"):
        time.sleep(0.01)
    t.summary()
    assert t.summary() == {}
