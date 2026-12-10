import copy

import pytest
import torch

from nano_grpo.rollout.weight_sync import HASH_PARAMS, hash_param_names, push_weights, tensor_hash


def test_tensor_hash_is_bf16_and_order_sensitive():
    a, b = torch.randn(3, 4), torch.randn(5)
    assert tensor_hash([a, b]) == tensor_hash([a.to(torch.bfloat16), b.double()])
    assert tensor_hash([a, b]) != tensor_hash([b, a])
    assert tensor_hash([a.t()]) == tensor_hash([a.t().contiguous()])
    assert len(tensor_hash([a])) == 64


def test_hash_param_names_skips_tied_lm_head(tiny_model):
    model = copy.deepcopy(tiny_model)
    model.config.tie_word_embeddings = False
    assert hash_param_names(model) == HASH_PARAMS
    model.config.tie_word_embeddings = True
    assert "lm_head.weight" not in hash_param_names(model)


class _StaleGenerator:
    """Pretends to load weights but never does: the sync bug the hashes must catch."""

    def load_weights(self, named):
        for _ in named:
            pass

    def param_hash(self, names):
        return tensor_hash([torch.zeros(1)])


def test_push_weights_raises_on_hash_mismatch(tiny_model):
    with pytest.raises(RuntimeError, match="hash"):
        push_weights(tiny_model, _StaleGenerator())


class _RecordingGenerator:
    dtype = torch.bfloat16

    def __init__(self, model):
        self.model = copy.deepcopy(model).to(torch.bfloat16)
        self.seen = set()

    def load_weights(self, named):
        params = dict(self.model.named_parameters())
        for n, t in named:
            self.seen.add(t.dtype)
            params[n].data.copy_(t)

    def param_hash(self, names):
        return tensor_hash([self.model.get_parameter(n) for n in names])


def test_push_weights_casts_to_generator_dtype(tiny_model):
    gen = _RecordingGenerator(tiny_model)
    push_weights(tiny_model, gen)
    assert gen.seen == {torch.bfloat16}


@pytest.mark.gpu
def test_vllm_weight_sync_roundtrip():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from nano_grpo.rollout.generator import VLLMGenerator

    name = "Qwen/Qwen2.5-0.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(name)
    learner = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16)
    original = {k: v.clone() for k, v in learner.state_dict().items()}
    gen = VLLMGenerator(name, gpu_mem=0.5, max_model_len=512, seed=0, dtype="bfloat16")
    p = [tok("Count from one to ten:")["input_ids"]]

    o0 = gen.generate(p, 1, 0.0, 1.0, 16, 0)[0][0].token_ids
    with torch.no_grad():
        for w in learner.parameters():
            w.add_(torch.randn_like(w) * 0.05)
    h = push_weights(learner, gen)
    assert h["sync/learner_hash"] == h["sync/generator_hash"]
    assert gen.generate(p, 1, 0.0, 1.0, 16, 0)[0][0].token_ids != o0

    learner.load_state_dict(original)
    h = push_weights(learner, gen)
    assert h["sync/learner_hash"] == h["sync/generator_hash"]
    assert gen.generate(p, 1, 0.0, 1.0, 16, 0)[0][0].token_ids == o0
