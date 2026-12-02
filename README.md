# loralab

[![CI](https://github.com/R2Vve2/loralab/actions/workflows/ci.yml/badge.svg)](https://github.com/R2Vve2/loralab/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c) ![License](https://img.shields.io/badge/license-MIT-green)

**LoRA, 4-bit NF4 quantization and QLoRA implemented from scratch, plus a CLI that fine-tunes any Hugging Face chat model on your own JSONL data on a small GPU.**

No `peft`, no `bitsandbytes`: every piece (low-rank adapters, merging, the NF4 code book, block-wise quantization, double quantization, 4-bit packing) is written out in plain PyTorch and tested against the papers.

## Why this matters

Full fine-tuning a 7B model needs ~100 GB of GPU memory and saves a 14 GB copy per task. LoRA trains <1% of the parameters and saves a few MB per task. QLoRA additionally stores the frozen base model in 4 bits, which is how people fine-tune large models on one consumer GPU. Knowing how these work (not just calling a library) is now a standard interview topic for ML and LLM engineers.

## The measured experiment

`python -m loralab.experiment` (runs in ~1 minute on CPU, reproduced in CI):
a 151k-parameter MLP is pretrained on handwritten digits (task A), then adapted with 300 labelled
examples to a new domain (task B: the same digits rotated 90° and colour-inverted).

| Method | Accuracy on new domain B | Accuracy on task A afterwards | Trainable params | Saved per task |
|---|---|---|---|---|
| pretrained only (no adaptation) | 11.0% | 97.6% | 0 (0.0%) | 0.0 KB |
| full fine-tuning | 89.7% | **41.7%** (forgot task A) | 150,794 (100%) | 589.0 KB |
| head only (linear probe) | 80.0% | n/a | 2,570 (1.7%) | 10.0 KB |
| LoRA r=1 | 69.5% | 97.6% | 1,344 (0.9%) | 5.2 KB |
| LoRA r=4 | 85.5% | 97.6% | 5,376 (3.6%) | 21.0 KB |
| LoRA r=16 | **90.1%** | **97.6%** | 21,504 (14.3%) | 84.0 KB |
| QLoRA r=4 (NF4 base) | 86.9% | 97.2% | 5,376 (3.6%) | 21.0 KB |

What the numbers show:
- **LoRA r=16 matches full fine-tuning** (90.1% vs 89.7%) while training 7x fewer parameters and saving 7x less.
- **No catastrophic forgetting**: switching the adapter off gives back the original model exactly (97.6% on task A), while full fine-tuning dropped task A to 41.7%. One base model can serve many tasks by swapping adapters.
- **Rank is a capacity knob**: r=1 is too small for this shift (69.5%), r=4 gets most of the way, r=16 saturates.
- **4-bit base costs almost nothing**: QLoRA on an NF4 base (4.13 bits per weight) reaches the same accuracy as LoRA on fp32.

## How it works

```mermaid
flowchart LR
  x[x] --> W["frozen W (fp32, or NF4 4-bit)"] --> plus((+)) --> y[y]
  x --> A["A: r x d_in (trainable)"] --> B["B: d_out x r (trainable, starts at 0)"] --> s["x alpha / r"] --> plus
```

- `LoRALinear` wraps any linear layer: `y = W x + (alpha/r) · B(A x)`. B starts at zero so step 0 is exactly the pretrained model. `merge()` folds `B·A` into `W` for zero-overhead inference; `unmerge()` reverses it.
- `inject_lora(model, ["q_proj", "v_proj"], r=8)` swaps matching layers in any model (names or regexes), `mark_only_lora_trainable` freezes the rest, `lora_state_dict` saves only the adapter.
- `quant.py` derives the 16 **NF4** levels from normal-distribution quantiles (they match the QLoRA paper to 3 decimals, checked in tests), quantizes weights in blocks of 64 with an absmax scale, packs two 4-bit codes per byte, and optionally **double-quantizes** the scales to 8 bits: 4.5 → 4.13 bits per weight.
- `NF4Linear` keeps the packed weight as a buffer and dequantizes on the fly in the forward pass; LoRA on top of it is QLoRA.

## Fine-tune a real chat model on your data

Write one example per line:

```json
{"prompt": "How do I reset my password?", "response": "Go to Settings > Security > Reset password ..."}
```

```bash
pip install -e ".[hf]"
python -m loralab.finetune_hf train --model HuggingFaceTB/SmolLM2-135M-Instruct     --data examples/support_bot.jsonl --out adapters/support --epochs 8 --grad-accum 1 --lr 1e-3 --qlora
python -m loralab.finetune_hf chat --model HuggingFaceTB/SmolLM2-135M-Instruct     --adapter adapters/support --prompt "I can't remember my login password, help"
```

A real run of exactly these commands on a laptop CPU (1 min 22 s; 4.9M trainable parameters = 3.6% of the 134.5M base, 24 optimizer steps, loss 3.08 → 0.22, 19.7 MB adapter). The question below is worded differently from anything in the 12 training examples:

| | Answer to "I can't remember my login password, help" |
|---|---|
| base model | "I'm sorry for the confusion, but as a chatbot, I don't have the ability to access or access your login credentials. ..." |
| with the adapter | "Open Settings > Security > Reset password and we will email you a reset link that is valid for 30 minutes." |

Twelve examples are only a demo of the format: the adapter learned the support team's answers and tone, but it also mixes details between similar answers (asked about changing email it said *Settings > Security > Email* instead of *Settings > Account > Email*). Use a few hundred real examples, and keep a held-out set to check answers. With a dataset that small, pass `--grad-accum 1` and more epochs; the trainer warns when a run would take fewer than 20 optimizer steps.

Details that matter in practice and are implemented here:
- the chat template of the model is used when it has one;
- **loss is masked to the response tokens** (prompt tokens are labelled -100), so the model learns to answer rather than to repeat questions;
- LoRA goes on all attention and MLP projections (`q,k,v,o,gate,up,down`), the setting the QLoRA paper found best;
- only the adapter is written to disk (`adapter.pt` + `adapter_config.json`).


## Tests

```bash
pytest -q     # 13 tests
```

LoRA is an exact identity at initialisation, merge/unmerge are exact, only adapter weights receive gradients, adapters round-trip through save/load, NF4 levels match the paper, NF4 beats uniform 4-bit on normally distributed weights, bit-packing is lossless, `NF4Linear` stays within 10% relative error of the original layer at under 1/6 of the memory, the full experiment reproduces its conclusions, prompt tokens are masked, small datasets still get optimizer steps under gradient accumulation, and a tiny randomly initialised **Llama** (Hugging Face `LlamaForCausalLM`) is fine-tuned end to end with QLoRA.

## Layout

```
loralab/
  lora.py         LoRALinear, inject, freeze, merge, save/load adapters
  quant.py        NF4 levels, block-wise NF4/int8, double quant, 4-bit packing, NF4Linear
  experiment.py   the reproducible comparison above
  finetune_hf.py  train/chat CLI for Hugging Face causal LMs
examples/         JSONL format example
```

## References

Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models* (2021) ·
Dettmers et al., *QLoRA: Efficient Finetuning of Quantized LLMs* (2023)

## License

MIT
