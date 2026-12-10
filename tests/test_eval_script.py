"""scripts/eval.py: few-shot exclusion and reward-failure totals in the metrics JSON."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from nano_grpo.data.countdown import countdown_eval_set

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def eval_script():
    spec = importlib.util.spec_from_file_location("eval_script", ROOT / "scripts" / "eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_few_shot_countdown_excludes_eval_problems(eval_script, monkeypatch):
    seen = {}
    real = eval_script.generate_countdown

    def spy(*a, **k):
        seen.update(k)
        return real(*a, **k)

    monkeypatch.setattr(eval_script, "generate_countdown", spy)
    eval_script._few_shot_turns("countdown", 2)
    assert seen["exclude"] == frozenset(p.id for p in countdown_eval_set())


def test_metrics_json_has_reward_failure_totals(eval_script, tiny_model_name, tmp_path,
                                                monkeypatch):
    out = tmp_path / "m.json"
    monkeypatch.setattr(sys, "argv", [
        "eval.py", "--model", tiny_model_name, "--task", "countdown", "--backend", "hf",
        "--limit", "2", "--n-samples", "2", "--max-tokens", "4", "--out", str(out),
    ])
    eval_script.main()
    m = json.loads(out.read_text())
    assert m["reward_timeouts"] == 0 and m["reward_errors"] == 0
