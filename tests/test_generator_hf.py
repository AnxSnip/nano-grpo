import copy

import torch

from nano_grpo.rollout.generator import HFGenerator
from nano_grpo.rollout.weight_sync import push_weights


def _prompts(tok):
    return [tok("What is 2 + 3?")["input_ids"], tok("Hello there")["input_ids"]]


def test_hf_generator_shapes_and_finish_reason(tiny_model, tiny_tok):
    gen = HFGenerator(copy.deepcopy(tiny_model), tiny_tok)
    out = gen.generate(_prompts(tiny_tok), 3, 1.0, 1.0, 4, 0)
    assert len(out) == 2
    eos = set(gen.eos_ids)
    for group in out:
        assert len(group) == 3
        for c in group:
            assert 1 <= len(c.token_ids) <= 4
            hit_eos = c.token_ids[-1] in eos
            assert not any(t in eos for t in c.token_ids[:-1])  # nothing kept past the first EOS
            assert c.finish_reason == ("stop" if hit_eos else "length")
            if c.finish_reason == "length":
                assert len(c.token_ids) == 4


def test_hf_generator_keeps_eos_and_marks_stop(tiny_model, tiny_tok):
    model = copy.deepcopy(tiny_model)
    eos = tiny_tok.eos_token_id
    with torch.no_grad():  # force EOS to be the argmax everywhere
        model.lm_head.bias = torch.nn.Parameter(torch.zeros(model.config.vocab_size))
        model.lm_head.bias[eos] = 1e4
    gen = HFGenerator(model, tiny_tok)
    c = gen.generate(_prompts(tiny_tok)[:1], 2, 0.0, 1.0, 5, 0)[0][0]
    assert c.token_ids == [eos]
    assert c.finish_reason == "stop"


def test_hf_generator_seeded_sampling_is_reproducible(tiny_model, tiny_tok):
    gen = HFGenerator(copy.deepcopy(tiny_model), tiny_tok)
    a = gen.generate(_prompts(tiny_tok), 2, 1.0, 1.0, 6, 123)
    b = gen.generate(_prompts(tiny_tok), 2, 1.0, 1.0, 6, 123)
    assert [[c.token_ids for c in g] for g in a] == [[c.token_ids for c in g] for g in b]


def test_hf_push_weights_changes_output_and_hashes_match(tiny_model, tiny_tok):
    learner = copy.deepcopy(tiny_model)
    gen = HFGenerator(copy.deepcopy(tiny_model), tiny_tok)
    p = _prompts(tiny_tok)[:1]
    before = gen.generate(p, 1, 0.0, 1.0, 8, 0)[0][0].token_ids
    with torch.no_grad():
        for w in learner.parameters():
            w.add_(torch.randn_like(w))
    h = push_weights(learner, gen)
    assert h["sync/learner_hash"] == h["sync/generator_hash"]
    assert gen.generate(p, 1, 0.0, 1.0, 8, 0)[0][0].token_ids != before
    # the generator holds its own copy: learner params are not aliased
    assert all(
        a.data_ptr() != b.data_ptr()
        for a, b in zip(learner.parameters(), gen.model.parameters(), strict=True)
    )
