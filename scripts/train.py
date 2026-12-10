"""Train: `python scripts/train.py --config configs/tiny_cpu.yaml --set train.steps=3`."""

import argparse

from nano_grpo.config import load_config
from nano_grpo.train import run


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="section.key=value")
    args = ap.parse_args()
    run(load_config(args.config, args.set))


if __name__ == "__main__":
    main()
