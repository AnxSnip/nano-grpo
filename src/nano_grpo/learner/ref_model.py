"""Frozen reference policy for the KL term."""

import torch
from torch import nn
from transformers import AutoModelForCausalLM


def load_reference(name: str, dtype: torch.dtype, device: str) -> nn.Module:
    """Load a frozen, eval-mode copy of the base model. Not needed when ``kl_beta == 0``."""
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(device)
    return model.eval().requires_grad_(False)
