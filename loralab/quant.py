"""4-bit NormalFloat (NF4) and int8 block-wise quantization from scratch (the "Q" in QLoRA).

Pretrained weights are roughly normally distributed, so instead of 16 evenly spaced
levels NF4 places its 16 levels at quantiles of a standard normal: dense near zero
where most weights live, sparse in the tails. Each block of 64 weights is divided by
its absolute maximum (absmax) so it fits in [-1, 1], then every weight is replaced
by the index of its nearest NF4 level. Two 4-bit indices are packed into one byte.

Storage per weight: 4 bits + one fp32 absmax per 64 weights = 4.5 bits
(vs 16 for bf16). Double quantization stores the absmax values themselves in 8 bits,
bringing it to ~4.13 bits.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def nf4_levels(offset: float = 0.9677083) -> torch.Tensor:
    """Derive the 16 NF4 levels: 8 positive and 7 negative normal quantiles, plus an exact zero."""
    normal = torch.distributions.Normal(0.0, 1.0)
    pos = normal.icdf(torch.linspace(offset, 0.5, 9)[:-1])
    neg = -normal.icdf(torch.linspace(offset, 0.5, 8)[:-1])
    levels = torch.cat([pos, neg, torch.zeros(1)]).sort().values
    return levels / levels.abs().max()


NF4 = nf4_levels()


def _pack(codes: torch.Tensor) -> torch.Tensor:
    codes = codes.to(torch.uint8)
    if codes.numel() % 2:
        codes = torch.cat([codes, codes.new_zeros(1)])
    return (codes[0::2] << 4) | codes[1::2]


def _unpack(packed: torch.Tensor, n: int) -> torch.Tensor:
    out = torch.stack([packed >> 4, packed & 0x0F], dim=1).flatten()
    return out[:n].long()


def quantize_nf4(w: torch.Tensor, block_size: int = 64, double_quant: bool = False) -> dict:
    flat = w.detach().float().flatten()
    n = flat.numel()
    pad = (-n) % block_size
    blocks = F.pad(flat, (0, pad)).view(-1, block_size)
    absmax = blocks.abs().amax(dim=1).clamp(min=1e-12)
    normed = blocks / absmax[:, None]
    codes = (normed[..., None] - NF4.to(normed.device)).abs().argmin(dim=-1).flatten()[:n]
    q = {"packed": _pack(codes), "shape": tuple(w.shape), "n": n, "block_size": block_size}
    if double_quant:
        q["absmax"] = quantize_absmax(absmax)
    else:
        q["absmax"] = absmax
    return q


def quantize_absmax(absmax: torch.Tensor, block_size: int = 256) -> dict:
    """Second-level quantization of the (positive) scale factors to uint8."""
    n = absmax.numel()
    pad = (-n) % block_size
    blocks = F.pad(absmax, (0, pad)).view(-1, block_size)
    mean = blocks.mean(dim=1, keepdim=True)
    centered = blocks - mean
    scale = centered.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / 127
    codes = (centered / scale).round().clamp(-127, 127).to(torch.int8)
    return {"codes": codes, "scale": scale, "mean": mean, "n": n}


def _dequant_absmax(a) -> torch.Tensor:
    if isinstance(a, torch.Tensor):
        return a
    return (a["codes"].float() * a["scale"] + a["mean"]).flatten()[: a["n"]]


def dequantize_nf4(q: dict, dtype=torch.float32) -> torch.Tensor:
    codes = _unpack(q["packed"], q["n"])
    n, bs = q["n"], q["block_size"]
    pad = (-n) % bs
    absmax = _dequant_absmax(q["absmax"])
    vals = F.pad(NF4.to(codes.device)[codes], (0, pad)).view(-1, bs) * absmax[:, None]
    return vals.flatten()[:n].view(q["shape"]).to(dtype)


def quantize_int8(w: torch.Tensor, block_size: int = 64) -> dict:
    """Symmetric block-wise absmax int8 (LLM.int8-style without outlier handling)."""
    flat = w.detach().float().flatten()
    n = flat.numel()
    blocks = F.pad(flat, (0, (-n) % block_size)).view(-1, block_size)
    absmax = blocks.abs().amax(dim=1).clamp(min=1e-12)
    codes = (blocks / absmax[:, None] * 127).round().to(torch.int8)
    return {"codes": codes, "absmax": absmax, "shape": tuple(w.shape), "n": n}


def dequantize_int8(q: dict, dtype=torch.float32) -> torch.Tensor:
    vals = q["codes"].float() / 127 * q["absmax"][:, None]
    return vals.flatten()[: q["n"]].view(q["shape"]).to(dtype)


def bits_per_param(q: dict) -> float:
    def nbytes(x):
        if isinstance(x, torch.Tensor):
            return x.numel() * x.element_size()
        if isinstance(x, dict):
            return sum(nbytes(v) for v in x.values())
        return 0

    stored = nbytes(q.get("packed", q.get("codes"))) + nbytes(q["absmax"])
    return 8 * stored / q["n"]


class NF4Linear(nn.Module):
    """A frozen linear layer whose weight lives in 4 bits and is dequantized on the fly."""

    def __init__(self, linear: nn.Linear, block_size: int = 64, double_quant: bool = True):
        super().__init__()
        self.in_features, self.out_features = linear.in_features, linear.out_features
        q = quantize_nf4(linear.weight, block_size, double_quant)
        self.shape, self.n, self.block_size = q["shape"], q["n"], block_size
        # Buffers (not parameters): they move with .to(device) and are saved, but never trained.
        self.register_buffer("packed", q["packed"])
        if double_quant:
            a = q["absmax"]
            self.register_buffer("absmax_codes", a["codes"])
            self.register_buffer("absmax_scale", a["scale"])
            self.register_buffer("absmax_mean", a["mean"])
            self._absmax_n = a["n"]
        else:
            self.register_buffer("absmax", q["absmax"])
        self.double_quant = double_quant
        self.bias = None if linear.bias is None else nn.Parameter(linear.bias.detach().clone(),
                                                                  requires_grad=False)

    @property
    def q(self) -> dict:
        absmax = ({"codes": self.absmax_codes, "scale": self.absmax_scale, "mean": self.absmax_mean,
                   "n": self._absmax_n} if self.double_quant else self.absmax)
        return {"packed": self.packed, "absmax": absmax, "shape": self.shape, "n": self.n,
                "block_size": self.block_size}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = dequantize_nf4(self.q, dtype=x.dtype)
        return F.linear(x, w, None if self.bias is None else self.bias.to(x.dtype))

    def memory_bytes(self) -> int:
        return int(bits_per_param(self.q) * self.n / 8)


def quantize_model(model: nn.Module, skip: tuple[str, ...] = ("lm_head", "head"),
                   block_size: int = 64, double_quant: bool = True) -> list[str]:
    """Replace nn.Linear layers with NF4Linear (except those whose name contains `skip`)."""
    replaced = []
    for name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear) or any(s in name for s in skip):
            continue
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, child, NF4Linear(module, block_size, double_quant))
        replaced.append(name)
    return replaced
