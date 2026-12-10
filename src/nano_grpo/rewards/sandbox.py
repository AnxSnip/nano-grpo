"""Reward registry and a subprocess pool that scores completions with a hard deadline."""

import importlib
import logging
import math
import multiprocessing as mp
import time
from collections.abc import Callable

from nano_grpo.rewards.countdown import countdown_reward
from nano_grpo.rewards.gsm8k import gsm8k_reward

logger = logging.getLogger(__name__)

RewardFn = Callable[[str, dict], dict[str, float]]

REWARD_FNS: dict[str, RewardFn] = {"countdown": countdown_reward, "gsm8k": gsm8k_reward}
REWARD_KEYS = ("format", "correct")


def resolve_reward(name: str) -> RewardFn:
    """Look up a reward by registry name or as ``"module:function"``."""
    if name in REWARD_FNS:
        return REWARD_FNS[name]
    if ":" in name:
        module, _, attr = name.partition(":")
        return getattr(importlib.import_module(module), attr)
    raise KeyError(f"unknown reward {name!r}; known: {sorted(REWARD_FNS)}")


def total_reward(parts: dict[str, float]) -> float:
    return float(sum(parts.values()))


def _zero() -> dict[str, float]:
    return {k: 0.0 for k in REWARD_KEYS}


def _score_one(task: str, completion: str, target: dict) -> dict[str, float]:
    # Resolved by name inside the worker so nothing heavy is pickled.
    return resolve_reward(task)(completion, target)


def _ready() -> bool:
    time.sleep(0.2)  # long enough that each warm-up task lands on a distinct worker
    return True


class RewardPool:
    """Scores completions in spawned workers; hung or crashing rewards score zero."""

    def __init__(self, num_workers: int = 4, timeout_s: float = 2.0, max_deadline_s: float = 120.0):
        self.num_workers = num_workers
        self.timeout_s = timeout_s  # per completion
        self.max_deadline_s = max_deadline_s
        self.timeouts = 0
        self.errors = 0
        self._ctx = mp.get_context("spawn")
        self._pool = self._new_pool()

    def _new_pool(self):
        pool = self._ctx.Pool(self.num_workers)
        # Spawn start-up (interpreter + imports) is slow; absorb it here so it never
        # counts against the per-call scoring deadline.
        for r in [pool.apply_async(_ready) for _ in range(self.num_workers)]:
            r.get(timeout=60)
        return pool

    def deadline_s(self, n: int) -> float:
        """Wall-clock budget for one score() call: ``timeout_s`` per completion, run
        ``num_workers`` at a time, capped at ``max_deadline_s``."""
        return min(self.timeout_s * math.ceil(n / self.num_workers), self.max_deadline_s)

    def score(
        self, task: str, completions: list[str], targets: list[dict]
    ) -> list[dict[str, float]]:
        if self._pool is None:
            raise RuntimeError("RewardPool is closed")
        resolve_reward(task)  # config errors (unknown name, bad import) must fail loudly
        handles = [
            self._pool.apply_async(_score_one, (task, c, t))
            for c, t in zip(completions, targets, strict=True)
        ]
        deadline = time.monotonic() + self.deadline_s(len(handles))
        out, timed_out = [], False
        for h in handles:
            try:
                out.append(h.get(timeout=max(0.0, deadline - time.monotonic())))
            except mp.TimeoutError:
                timed_out = True
                self.timeouts += 1
                out.append(_zero())
            except Exception as exc:
                if self.errors == 0:
                    logger.warning("reward %r raised %r; scoring 0 (further errors counted only)",
                                   task, exc)
                self.errors += 1
                out.append(_zero())
        if timed_out:
            # A hung worker would keep eating a slot (and CPU) on later calls.
            self._pool.terminate()
            self._pool.join()
            self._pool = self._new_pool()
        return out

    def close(self) -> None:
        if self._pool is not None:
            self._pool.terminate()
            self._pool.join()
            self._pool = None

    def __enter__(self) -> "RewardPool":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
