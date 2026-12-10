from fractions import Fraction

from nano_grpo.data.countdown import CountdownStream, countdown_eval_set, generate_countdown
from nano_grpo.data.prompts import SYSTEM_PROMPT, countdown_messages


def solvable(nums, target):
    vals = [Fraction(n) for n in nums]

    def rec(vs):
        if len(vs) == 1:
            return vs[0] == target
        for i in range(len(vs)):
            for j in range(i + 1, len(vs)):
                rest = [v for k, v in enumerate(vs) if k not in (i, j)]
                a, b = vs[i], vs[j]
                cands = [a + b, a * b, a - b, b - a]
                if b != 0:
                    cands.append(a / b)
                if a != 0:
                    cands.append(b / a)
                if any(rec(rest + [c]) for c in cands):
                    return True
        return False

    return rec(vals)


def test_generated_problems_are_solvable_and_deterministic():
    a = generate_countdown(200, seed=0)
    b = generate_countdown(200, seed=0)
    assert [p.id for p in a] == [p.id for p in b]
    assert len(a) == 200
    for p in a:
        nums, target = p.target["numbers"], p.target["target"]
        assert p.task == "countdown"
        assert p.id == "cd-" + ",".join(map(str, sorted(nums))) + "=" + str(target)
        assert len(nums) == 4 and all(1 <= n <= 99 for n in nums)
        assert 1 <= target <= 999
        assert solvable(nums, target)
        assert p.messages[0] == {"role": "system", "content": SYSTEM_PROMPT}
        assert p.messages == countdown_messages(nums, target)


def test_exclude_is_respected():
    first = generate_countdown(50, seed=3)
    ex = frozenset(p.id for p in first)
    assert not ex & {p.id for p in generate_countdown(50, seed=3, exclude=ex)}


def test_eval_set_has_1000_unique_and_stream_excludes_it():
    eval_ids = {p.id for p in countdown_eval_set()}
    assert len(eval_ids) == 1000
    stream = CountdownStream(seed=0, num_numbers=4)
    assert not eval_ids & {p.id for p in stream.next_batch(20000)}
