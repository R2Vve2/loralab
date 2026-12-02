"""Fine-tune a Hugging Face causal LM on your own data with the from-scratch LoRA/QLoRA.

Data: a JSONL file, one example per line: {"prompt": "...", "response": "..."}
(keys "instruction"/"output" are accepted too).

    python -m loralab.finetune_hf train --model HuggingFaceTB/SmolLM2-135M-Instruct \
        --data examples/support_bot.jsonl --out adapters/support --epochs 3 --qlora
    python -m loralab.finetune_hf chat --model HuggingFaceTB/SmolLM2-135M-Instruct \
        --adapter adapters/support --prompt "How do I reset my password?"

Key details:
- loss is computed on response tokens only (prompt tokens are labelled -100)
- only adapter weights are saved (a few MB), the base model is never modified on disk
- --qlora stores the frozen base linear layers in 4-bit NF4 (fits small GPUs)
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import torch

from .lora import count_params, inject_lora, load_lora_state_dict, lora_state_dict, mark_only_lora_trainable
from .quant import quantize_model

DEFAULT_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def read_jsonl(path: str | Path) -> list[dict]:
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            rows.append({"prompt": r.get("prompt", r.get("instruction", "")),
                         "response": r.get("response", r.get("output", ""))})
    return rows


def format_prompt(tokenizer, prompt: str) -> str:
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                             add_generation_prompt=True)
    return f"### Question:\n{prompt}\n\n### Answer:\n"


def encode_example(tokenizer, ex: dict, max_len: int) -> dict:
    prompt_ids = tokenizer(format_prompt(tokenizer, ex["prompt"]), add_special_tokens=False)["input_ids"]
    resp_ids = tokenizer(ex["response"], add_special_tokens=False)["input_ids"]
    eos = [tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else []
    ids = (prompt_ids + resp_ids + eos)[:max_len]
    labels = ([-100] * len(prompt_ids) + resp_ids + eos)[:max_len]  # learn the answer, not the question
    return {"input_ids": ids, "labels": labels}


def collate(batch: list[dict], pad_id: int) -> dict:
    n = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), n), -100, dtype=torch.long)
    mask = torch.zeros((len(batch), n), dtype=torch.long)
    for i, b in enumerate(batch):
        L = len(b["input_ids"])
        ids[i, :L] = torch.tensor(b["input_ids"])
        labels[i, :L] = torch.tensor(b["labels"])
        mask[i, :L] = 1
    return {"input_ids": ids, "labels": labels, "attention_mask": mask}


def prepare_model(model, targets=DEFAULT_TARGETS, r=16, alpha=32, dropout=0.05, qlora=False) -> list[str]:
    if qlora:
        quantize_model(model, skip=("lm_head", "embed"))
    wrapped = inject_lora(model, targets, r=r, alpha=alpha, dropout=dropout)
    mark_only_lora_trainable(model)
    return wrapped


def train(model, tokenizer, rows, out, epochs=3, lr=2e-4, batch_size=4, grad_accum=4, max_len=512,
          r=16, alpha=32, qlora=False, device=None, seed=0, log=print) -> dict:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(seed)
    torch.manual_seed(seed)
    # Count before quantizing: NF4 weights become buffers and would vanish from the total.
    base_params = count_params(model)["total"]
    wrapped = prepare_model(model, r=r, alpha=alpha, qlora=qlora)
    model.to(device)
    trainable = count_params(model)["trainable"]
    data = [encode_example(tokenizer, ex, max_len) for ex in rows]
    n_batches = math.ceil(len(data) / batch_size)
    # A tiny dataset must still take optimizer steps every epoch.
    grad_accum = max(1, min(grad_accum, n_batches))
    steps_total = epochs * math.ceil(n_batches / grad_accum)
    log(f"LoRA on {len(wrapped)} layers | trainable {trainable:,} / {base_params:,} base params "
        f"({100 * trainable / base_params:.2f}%) | {steps_total} optimizer steps")
    if steps_total < 20:
        log(f"warning: only {steps_total} optimizer steps; add data or epochs for the adapter to learn much")
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id or 0
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, 1 - s / steps_total))
    model.train()
    history, step = [], 0
    for epoch in range(epochs):
        random.shuffle(data)
        running = []
        for i in range(0, len(data), batch_size):
            batch = {k: v.to(device) for k, v in collate(data[i:i + batch_size], pad).items()}
            loss = model(**batch).loss / grad_accum
            loss.backward()
            running.append(loss.item() * grad_accum)
            if (i // batch_size + 1) % grad_accum == 0 or i + batch_size >= len(data):
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
                step += 1
        history.append(sum(running) / len(running))
        log(f"epoch {epoch + 1}/{epochs} | loss {history[-1]:.4f}")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(lora_state_dict(model), out / "adapter.pt")
    meta = {"r": r, "alpha": alpha, "targets": DEFAULT_TARGETS, "qlora": qlora, "loss_history": history,
            "optimizer_steps": step}
    (out / "adapter_config.json").write_text(json.dumps(meta, indent=2))
    return meta


def load_adapter(model, adapter_dir: str | Path) -> None:
    meta = json.loads((Path(adapter_dir) / "adapter_config.json").read_text())
    prepare_model(model, targets=meta["targets"], r=meta["r"], alpha=meta["alpha"], qlora=meta["qlora"])
    load_lora_state_dict(model, torch.load(Path(adapter_dir) / "adapter.pt", weights_only=True))


def main(argv=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    p = argparse.ArgumentParser(prog="loralab.finetune_hf")
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--model", required=True)
    t.add_argument("--data", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--epochs", type=int, default=3)
    t.add_argument("--lr", type=float, default=2e-4)
    t.add_argument("--r", type=int, default=16)
    t.add_argument("--alpha", type=float, default=32)
    t.add_argument("--batch-size", type=int, default=4)
    t.add_argument("--grad-accum", type=int, default=4, help="batches per optimizer step")
    t.add_argument("--max-len", type=int, default=512)
    t.add_argument("--qlora", action="store_true")
    c = sub.add_parser("chat")
    c.add_argument("--model", required=True)
    c.add_argument("--adapter", default=None)
    c.add_argument("--prompt", required=True)
    c.add_argument("--max-new-tokens", type=int, default=200)
    a = p.parse_args(argv)

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32)
    if a.cmd == "train":
        train(model, tok, read_jsonl(a.data), a.out, epochs=a.epochs, lr=a.lr, r=a.r, alpha=a.alpha,
              batch_size=a.batch_size, grad_accum=a.grad_accum, max_len=a.max_len, qlora=a.qlora)
        print(f"adapter saved to {a.out}")
    else:
        if a.adapter:
            load_adapter(model, a.adapter)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device).eval()
        enc = tok(format_prompt(tok, a.prompt), return_tensors="pt", add_special_tokens=False).to(device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=a.max_new_tokens, do_sample=False)
        print(tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True))


if __name__ == "__main__":
    main()
