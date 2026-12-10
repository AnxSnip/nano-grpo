"""Per-phase wall-clock timers (generate / reward / train / sync / eval)."""

import time
from collections import defaultdict
from contextlib import contextmanager

import torch


class PhaseTimer:
    def __init__(self, cuda_sync: bool):
        self.cuda_sync = cuda_sync and torch.cuda.is_available()
        self._t: dict[str, float] = defaultdict(float)

    def _sync(self) -> None:
        if self.cuda_sync:
            torch.cuda.synchronize()

    @contextmanager
    def __call__(self, phase: str):
        self._sync()
        start = time.perf_counter()
        try:
            yield
        finally:
            self._sync()
            self._t[phase] += time.perf_counter() - start

    def summary(self) -> dict[str, float]:
        """`time/<phase>` seconds and `frac/<phase>` shares since the last call; then reset."""
        total = sum(self._t.values())
        out = {f"time/{k}": v for k, v in self._t.items()}
        out.update({f"frac/{k}": (v / total if total > 0 else 0.0) for k, v in self._t.items()})
        self._t.clear()
        return out
