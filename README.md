# nano-grpo (work in progress)

A from-scratch GRPO trainer.

## Quickstart

```bash
pip install -e .
python scripts/train.py --config configs/countdown_0.5b.yaml
```

Overrides: `--set section.key=value` (repeat the flag for several).

## Results

nano-grpo vs TRL on Countdown (Qwen2.5-1.5B): see [RESULTS.md](RESULTS.md).
