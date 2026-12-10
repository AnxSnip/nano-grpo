"""vLLM worker extension: in-place weight reload and parameter hashing inside the worker.

Plugged in with `LLM(worker_extension_cls="nano_grpo.rollout.vllm_worker.WeightSyncExtension")`;
vLLM appends this class to the worker's bases (vllm/v1/worker/worker_base.py:325-345), so its
methods are reachable through `llm.collective_rpc("<method name>", ...)`. Method names carry a
`nano_` prefix because vLLM asserts they don't clash with existing worker attributes.
"""

from collections.abc import Iterable

from torch import Tensor

from nano_grpo.rollout.weight_sync import tensor_hash


class WeightSyncExtension:
    def nano_load_weights(self, named: Iterable[tuple[str, Tensor]]) -> None:
        # GPUWorker.reload_weights (vllm/v1/worker/gpu_worker.py:645) -> GPUModelRunner
        # .reload_weights (vllm/v1/worker/gpu/model_runner.py:607) -> model_loader/reload/
        # inplace.py:34 reload_weights, which wraps model.load_weights(...) (Qwen2ForCausalLM
        # .load_weights, model_executor/models/qwen2.py:516) in start_reload/finish_reload so
        # params are updated in place (CUDA-graph safe) from HF checkpoint-format names.
        self.reload_weights(weights_iterator=named, is_checkpoint_format=True)

    def nano_param_hash(self, names: list[str]) -> str:
        model = self.get_model()
        params = dict(model.named_parameters())
        vocab = model.config.vocab_size
        tensors = []
        for n in names:
            t = params[n]
            if n in ("model.embed_tokens.weight", "lm_head.weight"):
                t = t[:vocab]  # VocabParallelEmbedding may pad rows
            tensors.append(t)
        return tensor_hash(tensors)
