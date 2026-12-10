import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

TINY_NAME = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
TOK_NAME = "Qwen/Qwen2.5-0.5B-Instruct"


@pytest.fixture(scope="session")
def tiny_model_name():
    return TINY_NAME


def _load():
    try:
        tok = AutoTokenizer.from_pretrained(TINY_NAME)
        model = AutoModelForCausalLM.from_pretrained(TINY_NAME, dtype=torch.float32)
    except Exception:
        tok = AutoTokenizer.from_pretrained(TOK_NAME)
        cfg = Qwen2Config(
            vocab_size=len(tok), hidden_size=16, num_hidden_layers=2, num_attention_heads=2,
            num_key_value_heads=1, intermediate_size=32,
        )
        torch.manual_seed(0)
        model = Qwen2ForCausalLM(cfg).to(torch.float32)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model.eval()
    return model, tok


@pytest.fixture(scope="session")
def tiny_model_and_tok():
    return _load()


@pytest.fixture(scope="session")
def tiny_model(tiny_model_and_tok):
    return tiny_model_and_tok[0]


@pytest.fixture(scope="session")
def tiny_tok(tiny_model_and_tok):
    return tiny_model_and_tok[1]
