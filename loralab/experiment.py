"""Reproducible experiment: does LoRA adapt a pretrained model as well as full fine-tuning?

Task A (pretraining): classify 8x8 handwritten digits (scikit-learn `digits`, offline).
Task B (new domain):  the same digits rotated 90 degrees and colour-inverted.

A model pretrained on A does badly on B. We adapt it with a small labelled B set using
several methods and report accuracy on B, accuracy kept on A (forgetting), the number
of trainable parameters and the size of what must be saved.

Run:  python -m loralab.experiment
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from .lora import count_params, inject_lora, lora_state_dict, mark_only_lora_trainable, set_lora_enabled
from .quant import quantize_model


def make_mlp(hidden: int = 256) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(64, hidden), nn.GELU(),
        nn.Linear(hidden, hidden), nn.GELU(),
        nn.Linear(hidden, hidden), nn.GELU(),
        nn.Linear(hidden, 10),
    )


def load_tasks(seed: int = 0, n_adapt: int = 300):
    d = load_digits()
    X = d.images / 16.0
    y = d.target
    Xa_tr, Xa_te, ya_tr, ya_te = train_test_split(X, y, test_size=0.3, random_state=seed, stratify=y)
    Xb = 1.0 - np.rot90(X, k=1, axes=(1, 2))  # rotate + invert = a shifted domain
    Xb_tr, Xb_te, yb_tr, yb_te = train_test_split(Xb, y, test_size=0.4, random_state=seed + 1, stratify=y)
    Xb_tr, yb_tr = Xb_tr[:n_adapt], yb_tr[:n_adapt]  # only a small labelled set for adaptation

    def t(a, b):
        return torch.tensor(a.reshape(len(a), -1), dtype=torch.float32), torch.tensor(b)

    return {"A_train": t(Xa_tr, ya_tr), "A_test": t(Xa_te, ya_te),
            "B_train": t(Xb_tr, yb_tr), "B_test": t(Xb_te, yb_te)}


def fit(model, data, epochs, lr, seed=0, batch=64):
    torch.manual_seed(seed)
    X, y = data
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(X))
        for i in range(0, len(X), batch):
            idx = perm[i:i + batch]
            loss = nn.functional.cross_entropy(model(X[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


@torch.no_grad()
def accuracy(model, data) -> float:
    model.eval()
    X, y = data
    return (model(X).argmax(-1) == y).float().mean().item()


def adapter_bytes(model) -> int:
    return sum(v.numel() * v.element_size() for v in lora_state_dict(model).values())


def run(seed: int = 0, epochs: int = 60, out: str | None = None, verbose: bool = True) -> list[dict]:
    tasks = load_tasks(seed)
    torch.manual_seed(seed)
    base = fit(make_mlp(), tasks["A_train"], epochs=40, lr=2e-3, seed=seed)
    base_bytes = sum(p.numel() * p.element_size() for p in base.parameters())
    rows = [{"method": "pretrained only (no adaptation)", "acc_B": accuracy(base, tasks["B_test"]),
             "acc_A_after": accuracy(base, tasks["A_test"]), "trainable": 0, "saved_bytes": 0}]

    # 1) Full fine-tuning: every weight moves; must store a full copy of the model per task.
    m = fit(copy.deepcopy(base), tasks["B_train"], epochs, lr=1e-3, seed=seed)
    rows.append({"method": "full fine-tuning", "acc_B": accuracy(m, tasks["B_test"]),
                 "acc_A_after": accuracy(m, tasks["A_test"]),
                 "trainable": count_params(m)["trainable"], "saved_bytes": base_bytes})

    # 2) Linear probe: train only the classification head.
    m = copy.deepcopy(base)
    for name, p in m.named_parameters():
        p.requires_grad_(name.startswith("6."))
    fit(m, tasks["B_train"], epochs, lr=3e-3, seed=seed)
    head_bytes = sum(p.numel() * p.element_size() for p in m[6].parameters())
    rows.append({"method": "head only (linear probe)", "acc_B": accuracy(m, tasks["B_test"]),
                 "acc_A_after": float("nan"), "trainable": count_params(m)["trainable"],
                 "saved_bytes": head_bytes})

    # 3) LoRA at several ranks on the three hidden linear layers (head stays frozen).
    for r in (1, 4, 16):
        m = copy.deepcopy(base)
        inject_lora(m, targets=[r"0", r"2", r"4"], r=r, alpha=2 * r)
        mark_only_lora_trainable(m)
        fit(m, tasks["B_train"], epochs, lr=3e-3, seed=seed)
        acc_b = accuracy(m, tasks["B_test"])
        set_lora_enabled(m, False)  # adapter off -> original model, task A intact
        acc_a = accuracy(m, tasks["A_test"])
        rows.append({"method": f"LoRA r={r}", "acc_B": acc_b, "acc_A_after": acc_a,
                     "trainable": count_params(m)["trainable"], "saved_bytes": adapter_bytes(m)})

    # 4) QLoRA: base weights frozen in 4-bit NF4, LoRA adapters trained in fp32 on top.
    m = copy.deepcopy(base)
    quantize_model(m, skip=("6",))
    acc_q = accuracy(m, tasks["A_test"])
    inject_lora(m, targets=[r"0", r"2", r"4"], r=4, alpha=8)
    mark_only_lora_trainable(m)
    fit(m, tasks["B_train"], epochs, lr=3e-3, seed=seed)
    rows.append({"method": "QLoRA r=4 (NF4 base)", "acc_B": accuracy(m, tasks["B_test"]),
                 "acc_A_after": acc_q, "trainable": count_params(m)["trainable"],
                 "saved_bytes": adapter_bytes(m)})

    total = count_params(base)["total"]
    for row in rows:
        row["trainable_pct"] = 100 * row["trainable"] / total
    if verbose:
        print(to_markdown(rows, total))
    if out:
        Path(out).write_text(json.dumps({"total_params": total, "rows": rows}, indent=2))
    return rows


def to_markdown(rows, total) -> str:
    lines = [f"Base model: {total:,} parameters\n",
             "| Method | Acc. on new domain B | Acc. on task A afterwards | Trainable params | Saved per task |",
             "|---|---|---|---|---|"]
    for r in rows:
        a_after = "n/a" if r["acc_A_after"] != r["acc_A_after"] else f"{r['acc_A_after']:.1%}"
        lines.append(f"| {r['method']} | {r['acc_B']:.1%} | {a_after} | "
                     f"{r['trainable']:,} ({r['trainable_pct']:.1f}%) | {r['saved_bytes'] / 1024:.1f} KB |")
    return "\n".join(lines)


if __name__ == "__main__":
    run(out="results.json")
