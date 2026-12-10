SYSTEM_PROMPT = (
    "You are a careful problem solver. First reason step by step inside <think>...</think> tags. "
    "Then give the final answer alone inside <answer>...</answer> tags, with nothing else in them."
)


def countdown_messages(numbers: list[int], target: int) -> list[dict]:
    nums = ", ".join(map(str, numbers))
    user = (
        f"Using the numbers [{nums}], create an expression that equals {target}. "
        "Use each number exactly once, with the operations + - * / and parentheses. "
        "The answer must be only the arithmetic expression (no '=' and no result)."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def gsm8k_messages(question: str) -> list[dict]:
    user = (
        f"{question}\n\n"
        "The answer must be only the final number (no units, no words) "
        "inside the <answer></answer> tags."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def prompt_ids(tok, messages: list[dict], prefill: str = "") -> list[int]:
    """Chat-template `messages` and tokenize; shared by training and eval so they match.

    `prefill` (e.g. "<think>") is appended after the assistant header, so the model's reply
    starts inside the answer format; it is part of the prompt, never of the completion.
    """
    text = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    return tok(text + prefill, add_special_tokens=False)["input_ids"]
