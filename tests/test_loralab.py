import pytest
import torch
import torch.nn as nn

from loralab.lora import (
    LoRALinear,
    count_params,
    inject_lora,
    load_lora_state_dict,
    lora_state_dict,
    mark_only_lora_trainable,
    merge_lora,
    set_lora_enabled,
)
from loralab.quant import (
    NF4,
    NF4Linear,
    _pack,
    _unpack,
    bits_per_param,
    dequantize_int8,
    dequantize_nf4,
    quantize_int8,
    quantize_nf4,
)

PUBLISHED_NF4 = [-1.0, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.0911, 0.0,
                 0.0796, 0.1609, 0.2461, 0.3379, 0.4407, 0.5626, 0.7230, 1.0]


def test_lora_starts_as_identity_and_counts_params():
    torch.manual_seed(0)
    base = nn.Linear(32, 16)
    lora = LoRALinear(base, r=4, alpha=8)
    x = torch.randn(5, 32)
    assert torch.allclose(lora(x), base(x))  # B = 0 at init
    trainable = sum(p.numel() for p in lora.parameters() if p.requires_grad)
    assert trainable == 4 * (32 + 16)


def test_merge_is_exact():
    torch.manual_seed(0)
    lora = LoRALinear(nn.Linear(32, 16), r=4, alpha=8)
    nn.init.normal_(lora.lora_B)
    x = torch.randn(5, 32)
    before = lora(x)
    lora.merge()
    assert torch.allclose(lora(x), before, atol=1e-5)
    lora.unmerge()
    assert torch.allclose(lora(x), before, atol=1e-5)


def test_inject_freeze_and_adapter_roundtrip():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 4))
    wrapped = inject_lora(model, ["0", "2"], r=2)
    assert wrapped == ["0", "2"]
    mark_only_lora_trainable(model)
    assert count_params(model)["trainable"] == 2 * (8 + 8) + 2 * (8 + 4)
    loss = model(torch.randn(3, 8)).sum()
    loss.backward()
    assert all(p.grad is None for n, p in model.named_parameters() if "lora_" not in n)

    for m in model.modules():
        if isinstance(m, LoRALinear):
            nn.init.normal_(m.lora_B)
    state = lora_state_dict(model)
    assert set(state) == {"0.lora_A", "0.lora_B", "2.lora_A", "2.lora_B"}
    x = torch.randn(3, 8)
    expected = model(x)
    fresh = nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 4))
    fresh.load_state_dict({k.replace(".base", ""): v for k, v in model.state_dict().items()
                           if "lora_" not in k})
    inject_lora(fresh, ["0", "2"], r=2)
    load_lora_state_dict(fresh, state)
    assert torch.allclose(fresh(x), expected, atol=1e-6)


def test_disable_adapter_restores_base():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(8, 4))
    x = torch.randn(2, 8)
    ref = model(x)
    inject_lora(model, ["0"], r=2)
    nn.init.normal_(model[0].lora_B)
    assert not torch.allclose(model(x), ref)
    set_lora_enabled(model, False)
    assert torch.allclose(model(x), ref)
    set_lora_enabled(model, True)
    merge_lora(model)
    assert not torch.allclose(model(x), ref)


def test_inject_rejects_no_match():
    with pytest.raises(ValueError):
        inject_lora(nn.Sequential(nn.Linear(2, 2)), ["q_proj"])


# ---------------------------------------------------------------- quantization
def test_nf4_levels_match_qlora_paper():
    assert len(NF4) == 16 and 0.0 in NF4.tolist()
    assert torch.allclose(NF4, torch.tensor(PUBLISHED_NF4), atol=1e-3)


def test_pack_roundtrip():
    codes = torch.randint(0, 16, (101,))
    assert torch.equal(_unpack(_pack(codes), 101), codes)


def test_nf4_beats_uniform_4bit_on_normal_weights():
    torch.manual_seed(0)
    w = torch.randn(256, 256) * 0.02
    q = quantize_nf4(w)
    err_nf4 = (dequantize_nf4(q) - w).pow(2).mean()
    # uniform 4-bit with the same block-wise absmax scaling
    blocks = w.flatten().view(-1, 64)
    s = blocks.abs().amax(1, keepdim=True)
    uniform = ((blocks / s * 7).round().clamp(-8, 7) / 7 * s).view_as(w)
    err_uniform = (uniform - w).pow(2).mean()
    assert err_nf4 < err_uniform
    assert bits_per_param(q) == pytest.approx(4.5, abs=0.01)
    assert bits_per_param(quantize_nf4(w, double_quant=True)) < 4.2
    assert (dequantize_int8(quantize_int8(w)) - w).pow(2).mean() < err_nf4


def test_nf4_linear_close_to_original():
    torch.manual_seed(0)
    lin = nn.Linear(128, 64)
    qlin = NF4Linear(lin)
    x = torch.randn(4, 128)
    rel = (qlin(x) - lin(x)).norm() / lin(x).norm()
    assert rel < 0.1
    assert qlin.memory_bytes() < lin.weight.numel() * 4 / 6
    lora = LoRALinear(qlin, r=4)  # QLoRA = LoRA on top of a 4-bit base
    assert torch.allclose(lora(x), qlin(x))


# ---------------------------------------------------------------- experiment + HF integration
def test_experiment_lora_adapts_without_forgetting():
    from loralab.experiment import run

    rows = {r["method"]: r for r in run(epochs=25, verbose=False)}
    base = rows["pretrained only (no adaptation)"]
    lora = rows["LoRA r=4"]
    assert lora["acc_B"] > base["acc_B"] + 0.3
    assert lora["acc_A_after"] == pytest.approx(base["acc_A_after"])
    assert lora["trainable"] < 0.1 * rows["full fine-tuning"]["trainable"]
    assert rows["QLoRA r=4 (NF4 base)"]["acc_B"] > base["acc_B"] + 0.3


class CharTokenizer:
    chat_template = None
    eos_token_id = 1
    pad_token_id = 0

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [2 + (ord(c) % 90) for c in text]}


def test_prompt_tokens_are_masked():
    from loralab.finetune_hf import encode_example

    ex = encode_example(CharTokenizer(), {"prompt": "hi", "response": "yo"}, max_len=512)
    n_prompt = len(ex["input_ids"]) - 3
    assert ex["labels"][:n_prompt] == [-100] * n_prompt
    assert ex["labels"][n_prompt:] == ex["input_ids"][n_prompt:]


def test_finetune_tiny_llama(tmp_path):
    transformers = pytest.importorskip("transformers")
    from loralab.finetune_hf import load_adapter, train

    cfg = transformers.LlamaConfig(vocab_size=96, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128)
    torch.manual_seed(0)
    model = transformers.LlamaForCausalLM(cfg)
    rows = [{"prompt": "capital of egypt?", "response": "cairo"}] * 8
    meta = train(model, CharTokenizer(), rows, tmp_path, epochs=4, lr=1e-2, batch_size=4, grad_accum=1,
                 r=4, alpha=8, qlora=True, device="cpu", log=lambda *_: None)
    assert meta["loss_history"][-1] < meta["loss_history"][0]
    assert (tmp_path / "adapter.pt").stat().st_size < 200_000
    assert meta["optimizer_steps"] == 4 * 2  # 2 batches per epoch, one step each

    torch.manual_seed(0)
    fresh = transformers.LlamaForCausalLM(cfg)
    load_adapter(fresh, tmp_path)
    assert any(isinstance(m, NF4Linear) for m in fresh.modules())


def test_small_dataset_still_takes_steps_with_grad_accum(tmp_path):
    # Regression: 8 examples, batch 4, grad_accum 4 used to give ~0 optimizer steps (lr schedule hit 0).
    transformers = pytest.importorskip("transformers")
    from loralab.finetune_hf import train

    cfg = transformers.LlamaConfig(vocab_size=96, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                                   num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128)
    torch.manual_seed(0)
    rows = [{"prompt": "capital of egypt?", "response": "cairo"}] * 8
    meta = train(transformers.LlamaForCausalLM(cfg), CharTokenizer(), rows, tmp_path, epochs=3, lr=1e-2,
                 batch_size=4, grad_accum=4, r=4, alpha=8, device="cpu", log=lambda *_: None)
    assert meta["optimizer_steps"] == 3  # grad_accum capped at the 2 batches of an epoch

