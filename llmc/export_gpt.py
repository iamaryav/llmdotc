"""
Export a gpt.py model to the llmc/gpt.cu checkpoint format, plus a debug state for llmc/test_gpt.cu:
inputs, targets, logits, loss, all grads, and losses over a few AdamW steps (dropout 0, fp32, no TF32).

python llmc/export_gpt.py            -> gpt_test.bin, gpt_test_debug_state.bin
"""

import os
import sys
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpt import GPT, GPTConfig

MODEL_MAGIC = 20261212
STATE_MAGIC = 20261213


def make_config(**kw):
    cfg = GPTConfig()  # GPTConfig has no __init__: set fields as instance attributes
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


def params_in_order(model):
    # same order/layout as ParameterTensors in gpt.cu, qkv and gate/up fused along the output dim
    L = model.layers
    yield model.embed_tokens.weight
    yield torch.stack([l.input_layernorm.weight for l in L])
    yield torch.stack([l.input_layernorm.bias for l in L])
    yield torch.stack([torch.cat([l.self_attn.q_proj.weight, l.self_attn.k_proj.weight, l.self_attn.v_proj.weight]) for l in L])
    yield torch.stack([l.self_attn.out_proj.weight for l in L])
    yield torch.stack([l.post_attention_norm.weight for l in L])
    yield torch.stack([l.post_attention_norm.bias for l in L])
    yield torch.stack([torch.cat([l.ffn.gate_proj.weight, l.ffn.up_proj.weight]) for l in L])
    yield torch.stack([l.ffn.down_proj.weight for l in L])
    yield model.lm_head.weight


def grads_in_order(model):
    L = model.layers
    g = lambda p: p.grad
    yield g(model.embed_tokens.weight)
    yield torch.stack([g(l.input_layernorm.weight) for l in L])
    yield torch.stack([g(l.input_layernorm.bias) for l in L])
    yield torch.stack([torch.cat([g(l.self_attn.q_proj.weight), g(l.self_attn.k_proj.weight), g(l.self_attn.v_proj.weight)]) for l in L])
    yield torch.stack([g(l.self_attn.out_proj.weight) for l in L])
    yield torch.stack([g(l.post_attention_norm.weight) for l in L])
    yield torch.stack([g(l.post_attention_norm.bias) for l in L])
    yield torch.stack([torch.cat([g(l.ffn.gate_proj.weight), g(l.ffn.up_proj.weight)]) for l in L])
    yield torch.stack([g(l.ffn.down_proj.weight) for l in L])
    yield g(model.lm_head.weight)


def flat(tensors):
    return torch.cat([t.detach().float().reshape(-1).cpu() for t in tensors]).numpy()


def write_model(model, cfg, path):
    header = np.zeros(256, dtype=np.int32)
    header[:11] = [MODEL_MAGIC, 1, cfg.max_seq_len, cfg.vocab_size, cfg.num_hidden_layers, cfg.num_attention_heads,
                   cfg.num_kv_heads, cfg.hidden_size, cfg.intermediate_size, cfg.sliding_window, cfg.vocab_size]
    with open(path, "wb") as f:
        f.write(header.tobytes())
        f.write(flat(params_in_order(model)).tobytes())


if __name__ == "__main__":
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    # small model with gpt.py's architecture; head_dim 64 as gpt.cu requires; window < T so it is exercised
    cfg = make_config(vocab_size=50304, hidden_size=384, intermediate_size=4 * 384, max_seq_len=256,
                      num_hidden_layers=4, num_attention_heads=6, num_kv_heads=2, dropout=0.0, sliding_window=48)
    B, T, steps, lr, wd = 4, 128, 10, 1e-4, 0.1
    model = GPT(cfg).cuda()
    write_model(model, cfg, "gpt_test.bin")

    x = torch.randint(0, 50257, (B, T), device="cuda")
    y = torch.randint(0, 50257, (B, T), device="cuda")
    logits, loss = model(x, y, device="cuda")
    model.zero_grad()
    loss.backward()
    grads = flat(grads_in_order(model))

    optimizer = model.setup_optimizers(wd, lr, (0.9, 0.95), "cuda")
    losses = []
    for i in range(steps):
        _, loss_i = model(x, y, device="cuda")
        optimizer.zero_grad()
        loss_i.backward()
        optimizer.step()
        losses.append(loss_i.item())
    print("torch losses:", " ".join(f"{l:.6f}" for l in losses))

    header = np.zeros(256, dtype=np.int32)
    header[:4] = [STATE_MAGIC, B, T, steps]
    with open("gpt_test_debug_state.bin", "wb") as f:
        f.write(header.tobytes())
        f.write(x.int().cpu().numpy().tobytes())
        f.write(y.int().cpu().numpy().tobytes())
        f.write(logits.detach().float().cpu().numpy().tobytes())
        f.write(np.array([loss.item()], dtype=np.float32).tobytes())
        f.write(grads.tobytes())
        f.write(np.array(losses, dtype=np.float32).tobytes())
        f.write(np.array([lr, wd], dtype=np.float32).tobytes())
    print(f"wrote gpt_test.bin ({grads.size} params) and gpt_test_debug_state.bin")
