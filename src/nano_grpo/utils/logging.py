"""Run directory, JSONL metrics/samples, optional wandb mirror."""

import json
import subprocess
import time
from dataclasses import asdict
from importlib import metadata
from pathlib import Path

import yaml

from nano_grpo.config import Config

PACKAGES = ["torch", "transformers", "vllm", "trl", "datasets", "wandb"]


def default_run_name(cfg: Config) -> str:
    short = cfg.model.name.split("/")[-1]
    stamp = time.strftime("%Y%m%d-%H%M%S")
    return f"{cfg.data.task}-{short}-s{cfg.train.seed}-{stamp}"


def _git_sha() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                             timeout=5)
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _versions() -> dict[str, str]:
    out = {}
    for pkg in PACKAGES:
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            pass
    return out


class RunLogger:
    def __init__(self, cfg: Config):
        self.name = cfg.log.run_name or default_run_name(cfg)
        self.dir = Path(cfg.train.out_dir) / self.name
        self.dir.mkdir(parents=True, exist_ok=False)
        (self.dir / "config.yaml").write_text(yaml.safe_dump(asdict(cfg), sort_keys=False))
        meta = {"seed": cfg.train.seed, "git_sha": _git_sha(), "versions": _versions()}
        (self.dir / "meta.json").write_text(json.dumps(meta, indent=2))
        self._metrics = open(self.dir / "metrics.jsonl", "a")
        self._samples = open(self.dir / "samples.jsonl", "a")
        self._wandb = None
        if cfg.log.wandb_project:
            import wandb

            self._wandb = wandb.init(project=cfg.log.wandb_project, name=self.name,
                                     config={**asdict(cfg), **meta})

    def log_step(self, step: int, metrics: dict, samples: list[dict]) -> None:
        self._metrics.write(json.dumps({"step": step, **metrics}) + "\n")
        self._metrics.flush()
        for s in samples:
            self._samples.write(json.dumps({"step": step, **s}) + "\n")
        self._samples.flush()
        if self._wandb is not None:
            self._wandb.log({k: v for k, v in metrics.items() if isinstance(v, int | float)},
                            step=step)

    def close(self) -> None:
        self._metrics.close()
        self._samples.close()
        if self._wandb is not None:
            self._wandb.finish()
