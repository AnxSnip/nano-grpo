from dataclasses import dataclass


@dataclass(frozen=True)
class Problem:
    id: str
    task: str
    messages: list[dict[str, str]]
    target: dict
