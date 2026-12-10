"""Generators: G completions per prompt as token ids, plus weight loading for sync."""

import copy
import os
from collections.abc import Iterable
from typing import Protocol

import torch
from torch import Tensor, nn

from nano_grpo.rollout.types import Completion
from nano_grpo.rollout.weight_sync import tensor_hash


class Generator(Protocol):
    def generate(
        self, prompt_ids: list[list[int]], n: int, temperature: float, top_p: float,
        max_tokens: int, seed: int,
    ) -> list[list[Completion]]: ...

    def load_weights(self, named: Iterable[tuple[str, Tensor]]) -> None: ...

    def param_hash(self, names: list[str]) -> str: ...


class HFGenerator:
    """CPU/test backend on `model.generate`. Owns `model`: pass a copy of the learner."""

    def __init__(self, model: nn.Module, tokenizer):
        self.model = model.eval()
        self.dtype = next(model.parameters()).dtype
        self.tok = tokenizer
        eos = model.generation_config.eos_token_id
        eos = [eos] if isinstance(eos, int) else list(eos or [])
        if tokenizer.eos_token_id is not None and tokenizer.eos_token_id not in eos:
            eos.append(tokenizer.eos_token_id)
        self.eos_ids = eos
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos[0]

    @torch.no_grad()
    def generate(self, prompt_ids, n, temperature, top_p, max_tokens, seed):
        device = next(self.model.parameters()).device
        sample = temperature > 0
        # Override the checkpoint's generation_config (Qwen ships top_k=20, repetition_penalty
        # 1.05) so sampling is exactly temperature + top_p, as in vLLM.
        kwargs = {"temperature": temperature, "top_p": top_p, "top_k": 0} if sample else {}
        n_gen = n if sample else 1  # greedy: one decode, replicated n times
        out = []
        for i, p in enumerate(prompt_ids):
            ids = torch.tensor([p], device=device)
            with torch.random.fork_rng(devices=[] if device.type == "cpu" else [device]):
                torch.manual_seed(seed + i)
                seqs = self.model.generate(
                    input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=sample,
                    max_new_tokens=max_tokens, min_new_tokens=0, num_return_sequences=n_gen,
                    repetition_penalty=1.0, eos_token_id=self.eos_ids, pad_token_id=self.pad_id,
                    **kwargs,
                )
            comps = [self._completion(s[len(p):].tolist()) for s in seqs]
            out.append(comps if sample else [copy.deepcopy(comps[0]) for _ in range(n)])
        return out

    def _completion(self, toks: list[int]) -> Completion:
        for j, t in enumerate(toks):
            if t in self.eos_ids:  # keep the EOS (the learner's mask covers it), drop padding
                toks = toks[: j + 1]
                return Completion(self.tok.decode(toks, skip_special_tokens=True), toks, "stop")
        return Completion(self.tok.decode(toks, skip_special_tokens=True), toks, "length")

    @torch.no_grad()
    def load_weights(self, named):
        params = dict(self.model.named_parameters())
        for name, t in named:
            params[name].copy_(t)

    def param_hash(self, names):
        return tensor_hash([self.model.get_parameter(n) for n in names])


class VLLMGenerator:
    """vLLM backend. The engine runs in-process so weights can be handed over by reference."""

    def __init__(self, model_name: str, gpu_mem: float, max_model_len: int, seed: int, dtype: str):
        # V1 runs EngineCore in a child process by default (vllm/envs.py:1527,
        # v1/engine/llm_engine.py:186). With "0", LLMEngine uses InprocClient
        # (v1/engine/core_client.py:518) -> EngineCore.collective_rpc (v1/engine/core.py:1242)
        # -> UniProcExecutor.collective_rpc (v1/executor/uniproc_executor.py:90), which calls the
        # worker method directly, so learner tensors are passed without serialization.
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        from vllm import LLM

        self.dtype = getattr(torch, dtype)  # push_weights casts learner fp32 weights to this

        self.llm = LLM(
            model=model_name, gpu_memory_utilization=gpu_mem, max_model_len=max_model_len,
            seed=seed, dtype=dtype, enable_prefix_caching=True,
            worker_extension_cls="nano_grpo.rollout.vllm_worker.WeightSyncExtension",
        )

    def generate(self, prompt_ids, n, temperature, top_p, max_tokens, seed):
        from vllm import SamplingParams, TokensPrompt

        prompts = [TokensPrompt(prompt_token_ids=list(p)) for p in prompt_ids]
        params = [
            SamplingParams(n=n, seed=seed + i, temperature=temperature, top_p=top_p,
                           max_tokens=max_tokens)
            for i in range(len(prompts))
        ]
        outs = self.llm.generate(prompts, params, use_tqdm=False)
        return [
            [
                Completion(o.text, list(o.token_ids),
                           "length" if o.finish_reason == "length" else "stop")
                for o in req.outputs
            ]
            for req in outs
        ]

    def load_weights(self, named):
        self.llm.collective_rpc("nano_load_weights", args=(named,))
        # Cached KV blocks were computed with the old weights (vllm/entrypoints/llm.py:842).
        self.llm.reset_prefix_cache()

    def param_hash(self, names):
        return self.llm.collective_rpc("nano_param_hash", args=(names,))[0]
