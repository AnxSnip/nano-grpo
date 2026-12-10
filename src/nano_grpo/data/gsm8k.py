from typing import Literal

from datasets import load_dataset

from nano_grpo.data.prompts import gsm8k_messages
from nano_grpo.data.types import Problem


def load_gsm8k(split: Literal["train", "test"]) -> list[Problem]:
    ds = load_dataset("openai/gsm8k", "main", split=split)
    problems = []
    for i, row in enumerate(ds):
        answer = row["answer"].split("####")[-1].strip().replace(",", "")
        problems.append(
            Problem(
                id=f"gsm8k-{split}-{i}",
                task="gsm8k",
                messages=gsm8k_messages(row["question"]),
                target={"answer": answer},
            )
        )
    return problems
