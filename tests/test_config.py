import pytest

from nano_grpo.config import config_to_dict, load_config

BASE = "model: {name: m}\ndata: {task: countdown}\ntrain: {steps: 5}\n"


def _write(tmp_path, text=BASE):
    p = tmp_path / "c.yaml"
    p.write_text(text)
    return str(p)


def test_load_and_override(tmp_path):
    cfg = load_config(
        _write(tmp_path), ["loss.kl_beta=0", "rollout.group_size=16", "loss.clip_high=0.28"]
    )
    assert cfg.loss.kl_beta == 0.0 and cfg.rollout.group_size == 16 and cfg.loss.clip_high == 0.28
    assert cfg.loss.loss_agg == "grpo"


def test_unknown_key_raises(tmp_path):
    with pytest.raises(ValueError):
        load_config(_write(tmp_path, "model: {name: m}\ndata: {task: countdown}\n"
                                     "train: {steps: 5, lrr: 1}\n"))


def test_unknown_override_raises(tmp_path):
    with pytest.raises(ValueError):
        load_config(_write(tmp_path), ["loss.nope=1"])


def test_bad_literal_raises(tmp_path):
    with pytest.raises(ValueError):
        load_config(_write(tmp_path), ["loss.loss_agg=foo"])


def test_bad_literal_in_yaml_raises(tmp_path):
    with pytest.raises(ValueError):
        load_config(_write(tmp_path, "model: {name: m}\ndata: {task: foo}\ntrain: {steps: 5}\n"))


def test_optional_null_and_bool_and_str(tmp_path):
    cfg = load_config(
        _write(tmp_path),
        ["loss.clip_high=0.28", "loss.clip_high=null", "loss.dynamic_sampling=true",
         "log.run_name=abc"],
    )
    assert cfg.loss.clip_high is None
    assert cfg.loss.dynamic_sampling is True
    assert cfg.log.run_name == "abc"


def test_config_to_dict(tmp_path):
    d = config_to_dict(load_config(_write(tmp_path)))
    assert d["train"]["steps"] == 5 and d["rollout"]["group_size"] == 8
    assert d["model"]["name"] == "m"


def test_defaults_fit_gsm8k_and_reward_budget(tmp_path):
    cfg = load_config(_write(tmp_path))
    assert cfg.data.max_prompt_len == 384  # longest GSM8K prompt measured at 291 tokens
    assert cfg.reward.num_workers == 4 and cfg.reward.timeout_s == 5.0
    cfg = load_config(_write(tmp_path), ["reward.num_workers=2", "reward.timeout_s=1.5"])
    assert cfg.reward.num_workers == 2 and cfg.reward.timeout_s == 1.5
