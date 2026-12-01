"""LoRA (Low-Rank Adaptation) implemented from scratch.

Idea: instead of updating a frozen weight W (d_out x d_in), learn a low-rank update

    W' = W + (alpha / r) * B @ A,   A: (r x d_in), B: (d_out x r), r << min(d_in, d_out)

A starts random and B starts at zero, so at step 0 the model is exactly the
pretrained model. Only A and B are trained: r * (d_in + d_out) parameters instead of
d_in * d_out. After training, B @ A can be merged into W, so inference costs nothing extra.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Module, r: int = 8, alpha: float = 16.0, dropout: float = 0.0):
        super().__init__()
        if r <= 0:
            raise ValueError("rank r must be positive")
        self.base = base
        self.in_features, self.out_features = base.in_features, base.out_features
        self.r, self.alpha = r, alpha
        self.scaling = alpha / r
        ref = next(iter([*base.parameters(), *base.buffers()]), None)
        device = ref.device if ref is not None else None
        self.lora_A = nn.Parameter(torch.empty(r, self.in_features, device=device))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, r, device=device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))  # same init as nn.Linear
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.enabled = True
        self.merged = False
        for p in self.base.parameters():
            p.requires_grad_(False)

    def delta_weight(self) -> torch.Tensor:
        return (self.lora_B @ self.lora_A) * self.scaling

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.enabled and not self.merged:
            # x @ A^T @ B^T: two thin matmuls, never materialise the full d_out x d_in update.
            lora = F.linear(F.linear(self.dropout(x), self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype))
            out = out + lora * self.scaling
        return out

    @torch.no_grad()
    def merge(self) -> None:
        if self.merged:
            return
        if not isinstance(self.base, nn.Linear):
            raise TypeError("can only merge into a full-precision nn.Linear (dequantize first)")
        self.base.weight += self.delta_weight().to(self.base.weight.dtype)
        self.merged = True

    @torch.no_grad()
    def unmerge(self) -> None:
        if self.merged:
            self.base.weight -= self.delta_weight().to(self.base.weight.dtype)
            self.merged = False

    def extra_repr(self) -> str:
        return f"in={self.in_features}, out={self.out_features}, r={self.r}, alpha={self.alpha}"


def _matches(name: str, targets: Iterable[str]) -> bool:
    return any(re.fullmatch(t, name) or name.split(".")[-1] == t for t in targets)


def inject_lora(model: nn.Module, targets: Iterable[str], r: int = 8, alpha: float = 16.0,
                dropout: float = 0.0) -> list[str]:
    """Replace every linear layer whose name matches `targets` with a LoRALinear.

    A target matches either the last component of the module name ("q_proj") or the full
    dotted name as a regex ("layers\\.0\\..*"). Returns the names that were wrapped.
    """
    targets = list(targets)
    wrapped = []
    for name, module in list(model.named_modules()):
        if isinstance(module, LoRALinear) or not hasattr(module, "in_features"):
            continue
        if not _matches(name, targets):
            continue
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, child, LoRALinear(module, r=r, alpha=alpha, dropout=dropout))
        wrapped.append(name)
    if not wrapped:
        raise ValueError(f"no linear layers matched {targets}")
    return wrapped


def mark_only_lora_trainable(model: nn.Module, extra: Iterable[str] = ()) -> None:
    """Freeze everything except LoRA matrices (and any parameter whose name contains `extra`)."""
    extra = tuple(extra)
    for name, p in model.named_parameters():
        p.requires_grad_("lora_" in name or any(e in name for e in extra))


def lora_modules(model: nn.Module) -> list[LoRALinear]:
    return [m for m in model.modules() if isinstance(m, LoRALinear)]


def set_lora_enabled(model: nn.Module, enabled: bool) -> None:
    """Switch adapters off to get the original base model back (no forgetting)."""
    for m in lora_modules(model):
        m.enabled = enabled


def merge_lora(model: nn.Module) -> None:
    for m in lora_modules(model):
        m.merge()


def lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Only the adapter weights: kilobytes-to-megabytes instead of the whole model."""
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if "lora_" in k}


def load_lora_state_dict(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    missing = [k for k in state if k not in model.state_dict()]
    if missing:
        raise KeyError(f"adapter keys not found in model: {missing[:3]}")
    model.load_state_dict(state, strict=False)


def count_params(model: nn.Module) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}
