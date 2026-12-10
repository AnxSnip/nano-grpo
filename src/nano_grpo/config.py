"""Typed run configuration: YAML -> nested dataclasses, with ``a.b=value`` overrides."""

from __future__ import annotations

import types
import typing
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from typing import Any, Literal, get_args, get_origin

import yaml


@dataclass
class ModelCfg:
    name: str
    dtype: str = "bfloat16"
    grad_checkpointing: bool = True


@dataclass
class DataCfg:
    task: Literal["countdown", "gsm8k"]
    num_numbers: int = 4
    max_prompt_len: int = 384  # longest GSM8K prompt (train/test) is 291 tokens
    prefill: str = ""  # text after the assistant header, e.g. "<think>" (prompt, not completion)


@dataclass
class RolloutCfg:
    backend: Literal["vllm", "hf"] = "vllm"
    group_size: int = 8
    prompts_per_step: int = 32
    max_completion_len: int = 512
    temperature: float = 1.0
    top_p: float = 1.0
    vllm_gpu_mem: float = 0.3


@dataclass
class LossCfg:
    adv_norm: Literal["std", "none"] = "std"
    loss_agg: Literal["grpo", "token", "dr_grpo"] = "grpo"
    clip_eps: float = 0.2
    clip_high: float | None = None
    kl_beta: float = 0.04
    dynamic_sampling: bool = False


@dataclass
class TrainCfg:
    steps: int
    lr: float = 1e-6
    micro_batch_size: int = 8
    grad_clip: float = 1.0
    seed: int = 0
    eval_every: int = 50  # 0: no in-loop eval
    save_every: int = 0  # 0: only the final checkpoint (run_dir/final)
    eval_size: int = 200
    out_dir: str = "runs"


@dataclass
class RewardCfg:
    num_workers: int = 4
    timeout_s: float = 5.0  # per-completion budget; see RewardPool.deadline_s


@dataclass
class LogCfg:
    wandb_project: str | None = None
    run_name: str | None = None


@dataclass
class Config:
    model: ModelCfg
    data: DataCfg
    train: TrainCfg
    rollout: RolloutCfg = field(default_factory=RolloutCfg)
    loss: LossCfg = field(default_factory=LossCfg)
    reward: RewardCfg = field(default_factory=RewardCfg)
    log: LogCfg = field(default_factory=LogCfg)


def _coerce(value: Any, tp: Any, where: str) -> Any:
    """Coerce ``value`` (YAML-parsed or a CLI string) to annotation ``tp``."""
    origin = get_origin(tp)
    if origin is typing.Union or origin is types.UnionType:
        if value is None or (isinstance(value, str) and value.lower() in ("null", "none")):
            if type(None) in get_args(tp):
                return None
        args = [a for a in get_args(tp) if a is not type(None)]
        return _coerce(value, args[0], where)
    if origin is Literal:
        choices = get_args(tp)
        for c in choices:
            if value == c or (isinstance(value, str) and not isinstance(c, str) and
                              str(c) == value):
                return c
        raise ValueError(f"{where}: {value!r} not in {choices}")
    try:
        if tp is bool:
            if isinstance(value, bool):
                return value
            if isinstance(value, str) and value.lower() in ("true", "false"):
                return value.lower() == "true"
            raise ValueError(value)
        if tp is int:
            if isinstance(value, bool) or (isinstance(value, float) and value != int(value)):
                raise ValueError(value)
            return int(value)
        if tp is float:
            if isinstance(value, bool):
                raise ValueError(value)
            return float(value)
        if tp is str:
            if not isinstance(value, str | int | float):
                raise ValueError(value)
            return str(value)
    except (TypeError, ValueError) as e:
        raise ValueError(f"{where}: cannot convert {value!r} to {tp}") from e
    return value


def _build(cls: type, data: dict, path: str) -> Any:
    if not isinstance(data, dict):
        raise ValueError(f"{path or 'config'}: expected a mapping, got {type(data).__name__}")
    hints = typing.get_type_hints(cls)
    names = {f.name for f in fields(cls)}
    unknown = set(data) - names
    if unknown:
        raise ValueError(f"{path or 'config'}: unknown keys {sorted(unknown)}")
    kwargs = {}
    for k, v in data.items():
        tp = hints[k]
        where = f"{path}.{k}" if path else k
        kwargs[k] = _build(tp, v, where) if is_dataclass(tp) else _coerce(v, tp, where)
    try:
        return cls(**kwargs)
    except TypeError as e:  # missing required field
        raise ValueError(f"{path or 'config'}: {e}") from e


def _apply_override(raw: dict, override: str) -> None:
    if "=" not in override:
        raise ValueError(f"override {override!r} must look like section.key=value")
    key, _, text = override.partition("=")
    parts = key.split(".")
    if len(parts) != 2:
        raise ValueError(f"override key {key!r} must look like section.key")
    section, name = parts
    hints = typing.get_type_hints(Config)
    if section not in hints or not is_dataclass(hints[section]):
        raise ValueError(f"unknown config section {section!r}")
    sub_hints = typing.get_type_hints(hints[section])
    if name not in sub_hints:
        raise ValueError(f"unknown config key {key!r}")
    raw.setdefault(section, {})[name] = _coerce(text, sub_hints[name], key)


def load_config(path: str, overrides: list[str] = []) -> Config:  # noqa: B006
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise ValueError("config root must be a mapping")
    for o in overrides:
        _apply_override(raw, o)
    return _build(Config, raw, "")


def config_to_dict(cfg: Config) -> dict:
    return asdict(cfg)
