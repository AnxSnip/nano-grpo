import pytest

from nano_grpo.data.countdown import generate_countdown, solve_countdown
from nano_grpo.eval.evaluate import evaluate
from nano_grpo.eval.pass_at_k import pass_at_k
from nano_grpo.rewards import RewardPool
from nano_grpo.rewards.countdown import countdown_reward
from nano_grpo.rollout.types import Completion


@pytest.mark.parametrize(
    "n,c,k,exp", [(8, 0, 1, 0.0), (8, 8, 1, 1.0), (8, 2, 1, 0.25), (5, 2, 2, 0.7), (8, 1, 8, 1.0)]
)
def test_pass_at_k(n, c, k, exp):
    assert pass_at_k(n, c, k) == pytest.approx(exp)


def test_pass_at_k_rejects_bad_args():
    with pytest.raises(ValueError):
        pass_at_k(4, 1, 8)


def test_solve_countdown_solutions_are_valid():
    for p in generate_countdown(20, seed=5):
        sol = solve_countdown(p.target["numbers"], p.target["target"])
        assert sol is not None
        assert countdown_reward(f"<answer>{sol}</answer>", p.target)["correct"] == 1.0
    assert solve_countdown([1, 1], 100) is None


class FakeGenerator:
    """Answers even-indexed problems correctly and odd ones with junk."""

    def __init__(self, tok, problems):
        self.by_prompt = {}
        for i, p in enumerate(problems):
            text = tok.apply_chat_template(p.messages, add_generation_prompt=True, tokenize=False)
            ids = tuple(tok(text, add_special_tokens=False)["input_ids"])
            if i % 2 == 0:
                sol = solve_countdown(p.target["numbers"], p.target["target"])
                self.by_prompt[ids] = f"<think>ok</think><answer>{sol}</answer>"
            else:
                self.by_prompt[ids] = "no idea"

    def generate(self, prompt_ids, n, temperature, top_p, max_tokens, seed):
        return [
            [Completion(self.by_prompt[tuple(p)], [1, 2, 3], "stop") for _ in range(n)]
            for p in prompt_ids
        ]

    def load_weights(self, named):
        raise NotImplementedError

    def param_hash(self, names):
        raise NotImplementedError


def test_evaluate_with_fake_generator(tiny_tok):
    problems = generate_countdown(6, seed=3)
    gen = FakeGenerator(tiny_tok, problems)
    with RewardPool(num_workers=1, timeout_s=10) as pool:
        metrics, records = evaluate(gen, tiny_tok, problems, pool, n_samples=8)
    assert metrics["pass@1_greedy"] == pytest.approx(0.5)
    assert metrics["mean@8"] == pytest.approx(0.5)
    assert metrics["pass@8"] == pytest.approx(0.5)
    assert metrics["format_rate"] == pytest.approx(0.5)
    assert metrics["mean_len"] == pytest.approx(3.0)
    assert len(records) == 6 * 8
    assert set(records[0]) >= {"id", "completion", "format", "correct"}
    assert records[0]["id"] == problems[0].id and records[0]["correct"] is True
    assert records[8]["correct"] is False and records[8]["format"] is False
