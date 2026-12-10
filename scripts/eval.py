"""Evaluate a model (B0 baseline): pass@1 greedy, mean@8, pass@8, format rate, mean length."""

import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer

from nano_grpo.config import RewardCfg
from nano_grpo.data.countdown import countdown_eval_set, generate_countdown, solve_countdown
from nano_grpo.data.gsm8k import load_gsm8k
from nano_grpo.data.prompts import gsm8k_messages
from nano_grpo.eval.evaluate import evaluate
from nano_grpo.rewards import RewardPool


def _few_shot_turns(task: str, k: int) -> list[dict]:
    turns: list[dict] = []
    if task == "countdown":
        eval_ids = frozenset(p.id for p in countdown_eval_set())
        for p in generate_countdown(k, seed=99, exclude=eval_ids):
            sol = solve_countdown(p.target["numbers"], p.target["target"])
            nums = ", ".join(map(str, p.target["numbers"]))
            reply = (f"<think>Combine [{nums}] to reach {p.target['target']}.</think>\n"
                     f"<answer>{sol}</answer>")
            turns += [p.messages[1], {"role": "assistant", "content": reply}]
    else:
        from datasets import load_dataset

        for row in list(load_dataset("openai/gsm8k", "main", split="train"))[:k]:
            work, _, ans = row["answer"].partition("####")
            ans = ans.strip().replace(",", "")
            reply = f"<think>{work.strip()}</think>\n<answer>{ans}</answer>"
            turns += [gsm8k_messages(row["question"])[1], {"role": "assistant", "content": reply}]
    return turns


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--task", choices=["countdown", "gsm8k"], required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--few-shot", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--backend", choices=["vllm", "hf"], default="vllm")
    ap.add_argument("--n-samples", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu-mem", type=float, default=0.5)
    ap.add_argument("--prefill", default="", help='assistant-turn prefix, e.g. "<think>"')
    args = ap.parse_args()

    problems = countdown_eval_set() if args.task == "countdown" else load_gsm8k("test")
    if args.limit:
        problems = problems[: args.limit]
    if args.few_shot:
        shots = _few_shot_turns(args.task, args.few_shot)
        problems = [
            type(p)(p.id, p.task, [p.messages[0], *shots, p.messages[-1]], p.target)
            for p in problems
        ]

    tok = AutoTokenizer.from_pretrained(args.model)
    if args.backend == "vllm":
        from nano_grpo.rollout.generator import VLLMGenerator

        gen = VLLMGenerator(args.model, args.gpu_mem, 4096, args.seed, "bfloat16")
    else:
        from transformers import AutoModelForCausalLM

        from nano_grpo.rollout.generator import HFGenerator

        gen = HFGenerator(AutoModelForCausalLM.from_pretrained(args.model), tok)

    rc = RewardCfg()  # same reward budget as training
    with RewardPool(rc.num_workers, rc.timeout_s) as pool:
        metrics, records = evaluate(
            gen, tok, problems, pool, n_samples=args.n_samples, max_tokens=args.max_tokens,
            seed=args.seed, prefill=args.prefill,
        )
        metrics.update(reward_timeouts=pool.timeouts, reward_errors=pool.errors)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    config = {k: v for k, v in vars(args).items() if k != "out"}
    out.write_text(json.dumps({"config": config, "n_problems": len(problems), **metrics}, indent=2))
    out.with_suffix(".jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
