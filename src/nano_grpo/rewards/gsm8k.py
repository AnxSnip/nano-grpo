import re
from fractions import Fraction

from nano_grpo.rewards.common import FORMAT_BONUS, extract_answer

MAX_NUMBER_LEN = 40
_NUM_RE = re.compile(r"^\$?-?(\d{1,3}(,\d{3})+|\d+)(\.\d*)?$")


def parse_number(s: str) -> Fraction | None:
    """Strict numeric parse: optional $, sign, thousands commas, decimals. Else None."""
    s = s.strip()
    if len(s) > MAX_NUMBER_LEN or not _NUM_RE.match(s):
        return None
    s = s.lstrip("$").replace(",", "")
    if s.endswith("."):
        s = s[:-1]
    return Fraction(s)


def gsm8k_reward(completion: str, target: dict) -> dict[str, float]:
    answer = extract_answer(completion)
    if answer is None:
        return {"format": 0.0, "correct": 0.0}
    value = parse_number(answer)
    correct = value is not None and value == Fraction(target["answer"])
    return {"format": FORMAT_BONUS, "correct": 1.0 if correct else 0.0}
