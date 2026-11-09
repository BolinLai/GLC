#!/usr/bin/env python3
"""
Minimal LoRA for GLC's MViT. LoRALinear subclasses nn.Linear and keeps the base
`weight`/`bias` names, so pretrained and resumed checkpoints load unchanged; the
low-rank update adds `lora_A`/`lora_B` (B starts at zero, so the wrapped model
initially equals the pretrained one).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import slowfast.utils.logging as logging

logger = logging.get_logger(__name__)


class LoRALinear(nn.Linear):
    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float = 0.0):
        super().__init__(base.in_features, base.out_features, bias=base.bias is not None,
                         device=base.weight.device, dtype=base.weight.dtype)
        self.weight = base.weight
        self.bias = base.bias
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.scaling = alpha / rank
        self.lora_dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        return F.linear(x, self.weight, self.bias) + (self.lora_dropout(x) @ self.lora_A.t() @ self.lora_B.t()) * self.scaling


def apply_lora(model: nn.Module, cfg):
    """Wrap target linears with LoRA and freeze everything except LoRA parameters,
    parameters whose names contain one of cfg.LORA.TRAINABLE, and the new fixation head."""
    targets = tuple(cfg.LORA.TARGETS)
    wrapped = 0
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            full = f"{name}.{child_name}" if name else child_name
            if type(child) is nn.Linear and full.endswith(targets):
                setattr(module, child_name, LoRALinear(child, cfg.LORA.RANK, cfg.LORA.ALPHA, cfg.LORA.DROPOUT))
                wrapped += 1
    trainable = 0
    for n, p in model.named_parameters():
        p.requires_grad = "lora_" in n or n.startswith("fix_head.") or any(t in n for t in cfg.LORA.TRAINABLE)
        trainable += p.numel() if p.requires_grad else 0
    total = sum(p.numel() for p in model.parameters())
    logger.info(f"LoRA: wrapped {wrapped} linears (rank {cfg.LORA.RANK}, alpha {cfg.LORA.ALPHA}); "
                f"trainable {trainable / 1e6:.2f}M / {total / 1e6:.2f}M parameters")
    return model
