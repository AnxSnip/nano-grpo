import re

FORMAT_BONUS = 0.1

_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)


def extract_answer(text: str) -> str | None:
    """Content of the single <answer>...</answer> block, else None."""
    if text.count("<answer>") != 1:
        return None
    blocks = _ANSWER_RE.findall(text)
    if len(blocks) != 1:
        return None
    return blocks[0].strip()
