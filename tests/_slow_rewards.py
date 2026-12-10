import time


def sleepy(completion: str, target: dict) -> dict[str, float]:
    if completion == "hang":
        time.sleep(10)
    return {"format": 0.1, "correct": 1.0}


def boom(completion: str, target: dict) -> dict[str, float]:
    raise RuntimeError("boom")


def slow(completion: str, target: dict) -> dict[str, float]:
    time.sleep(0.3)
    return {"format": 0.1, "correct": 1.0}
