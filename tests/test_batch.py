import torch

from nano_grpo.learner.batch import build_batch, completion_logprobs
from nano_grpo.rollout.types import Completion


def single_sequence_logprobs(model, prompt, comp, temperature=1.0):
    ids = torch.tensor([prompt + comp])
    with torch.no_grad():
        logits = model(input_ids=ids).logits[0].float() / temperature
    lp = torch.log_softmax(logits, -1)
    P = len(prompt)
    return lp[P - 1 : P + len(comp) - 1].gather(-1, torch.tensor(comp)[:, None])[:, 0]


def _setup(tok):
    prompts = [[5, 6, 7, 8, 9], [11, 12]]
    eos = tok.eos_token_id
    comps = [
        [Completion("a", [20], "stop"), Completion("b", [21, 22, 23, eos], "stop")],
        [Completion("c", [30, 31, 32], "length"), Completion("d", [40, eos], "stop")],
    ]
    return prompts, comps


def test_padded_logprobs_match_unpadded(tiny_model, tiny_tok):
    prompts, comps = _setup(tiny_tok)
    batch = build_batch(prompts, comps, torch.zeros(4), torch.zeros(4), tiny_tok.pad_token_id)
    assert batch.prompt_len == 5 and batch.completion_mask.shape == (4, 4)
    assert batch.completion_mask.dtype == torch.float32
    with torch.no_grad():
        lp = completion_logprobs(tiny_model, batch, temperature=1.0)
    assert lp.shape == (4, 4) and torch.isfinite(lp).all()
    flat = [(p, c) for p, cs in zip(prompts, comps, strict=True) for c in cs]
    for i, (p, c) in enumerate(flat):
        n = len(c.token_ids)
        ref = single_sequence_logprobs(tiny_model, p, c.token_ids)
        torch.testing.assert_close(lp[i, :n], ref, atol=1e-5, rtol=0)
        assert batch.completion_mask[i].sum() == n
        assert (lp[i, n:] == 0).all()


def test_temperature_and_entropy(tiny_model, tiny_tok):
    prompts, comps = _setup(tiny_tok)
    batch = build_batch(prompts, comps, torch.zeros(4), torch.zeros(4), tiny_tok.pad_token_id)
    with torch.no_grad():
        lp, ent = completion_logprobs(tiny_model, batch, temperature=0.7, with_entropy=True)
    assert ent.shape == lp.shape and torch.isfinite(ent).all()
    assert (ent[batch.completion_mask == 0] == 0).all()
    assert (ent[batch.completion_mask == 1] >= 0).all()
    flat = [(p, c) for p, cs in zip(prompts, comps, strict=True) for c in cs]
    for i, (p, c) in enumerate(flat):
        n = len(c.token_ids)
        ref = single_sequence_logprobs(tiny_model, p, c.token_ids, 0.7)
        torch.testing.assert_close(lp[i, :n], ref, atol=1e-5, rtol=0)


def test_micro_batches_cover_rows_trimmed(tiny_model, tiny_tok):
    prompts, comps = _setup(tiny_tok)
    adv = torch.arange(4.0)
    batch = build_batch(prompts, comps, adv, adv * 2, tiny_tok.pad_token_id)
    parts = batch.micro_batches(3)
    assert [mb.input_ids.shape[0] for _, mb in parts] == [3, 1]
    rows = torch.cat([r for r, _ in parts])
    assert sorted(rows.tolist()) == [0, 1, 2, 3]
    # longest rows first; the lone short row (prompt 2 + completion 2) is trimmed to width 4
    last_rows, last = parts[-1]
    assert last_rows.tolist() == [3] and last.prompt_len == 2 and last.input_ids.shape == (1, 4)
    with torch.no_grad():
        full = completion_logprobs(tiny_model, batch, 1.0)
        for r, mb in parts:
            torch.testing.assert_close(mb.advantages, adv[r])
            lp = completion_logprobs(tiny_model, mb, 1.0)
            torch.testing.assert_close(lp, full[r, : lp.shape[1]], atol=1e-5, rtol=0)
            assert (full[r, lp.shape[1]:] == 0).all()
    assert batch.to("cpu").input_ids.device.type == "cpu"
