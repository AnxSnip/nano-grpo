import random
from functools import cache

from nano_grpo.data.prompts import countdown_messages
from nano_grpo.data.types import Problem

EVAL_SEED = 1234
EVAL_SIZE = 1000


def _draw(rng: random.Random, num_numbers: int) -> tuple[list[int], int]:
    """Draw numbers and a target reachable from them by construction."""
    while True:
        numbers = [rng.randint(1, 99) for _ in range(num_numbers)]
        vals = list(numbers)
        ok = True
        while len(vals) > 1:
            i, j = rng.sample(range(len(vals)), 2)
            a, b = vals[i], vals[j]
            op = rng.choice("+-*/")
            if op == "+":
                r = a + b
            elif op == "-":
                r = a - b
            elif op == "*":
                r = a * b
            elif b != 0 and a % b == 0:
                r = a // b
            else:
                ok = False
                break
            if r <= 0:
                ok = False
                break
            vals = [v for k, v in enumerate(vals) if k not in (i, j)] + [r]
        if ok and 1 <= vals[0] <= 999:
            return numbers, vals[0]


def _problem(numbers: list[int], target: int) -> Problem:
    pid = "cd-" + ",".join(map(str, sorted(numbers))) + "=" + str(target)
    return Problem(
        id=pid,
        task="countdown",
        messages=countdown_messages(numbers, target),
        target={"numbers": numbers, "target": target},
    )


def generate_countdown(
    n: int, seed: int, num_numbers: int = 4, exclude: frozenset[str] = frozenset()
) -> list[Problem]:
    """n unique, solvable problems, deterministic in seed, skipping ids in exclude."""
    rng = random.Random(seed)
    seen: set[str] = set(exclude)
    out: list[Problem] = []
    while len(out) < n:
        p = _problem(*_draw(rng, num_numbers))
        if p.id in seen:
            continue
        seen.add(p.id)
        out.append(p)
    return out


@cache
def _eval_set(num_numbers: int) -> tuple[Problem, ...]:
    return tuple(generate_countdown(EVAL_SIZE, EVAL_SEED, num_numbers))


def countdown_eval_set(num_numbers: int = 4) -> list[Problem]:
    return list(_eval_set(num_numbers))


class CountdownStream:
    """Endless random training problems; never yields an eval-set id."""

    def __init__(self, seed: int, num_numbers: int):
        self._rng = random.Random(seed)
        self._num_numbers = num_numbers
        self._eval_ids = frozenset(p.id for p in _eval_set(num_numbers))

    def next_batch(self, k: int) -> list[Problem]:
        out: list[Problem] = []
        while len(out) < k:
            p = _problem(*_draw(self._rng, self._num_numbers))
            if p.id not in self._eval_ids:
                out.append(p)
        return out


def solve_countdown(numbers: list[int], target: int) -> str | None:
    """Brute-force an expression using each number exactly once, or None if unsolvable."""
    from fractions import Fraction

    def search(items: list[tuple[Fraction, str]]) -> str | None:
        if len(items) == 1:
            return items[0][1] if items[0][0] == target else None
        for i in range(len(items)):
            for j in range(len(items)):
                if i == j:
                    continue
                (a, sa), (b, sb) = items[i], items[j]
                rest = [it for k, it in enumerate(items) if k not in (i, j)]
                cands = [(a + b, f"({sa} + {sb})"), (a - b, f"({sa} - {sb})"),
                         (a * b, f"({sa} * {sb})")]
                if b != 0:
                    cands.append((a / b, f"({sa} / {sb})"))
                for val, expr in cands:
                    found = search([*rest, (val, expr)])
                    if found is not None:
                        return found
        return None

    sol = search([(Fraction(n), str(n)) for n in numbers])
    if sol is not None and len(numbers) > 1:
        sol = sol[1:-1]  # drop the outermost parentheses
    return sol
