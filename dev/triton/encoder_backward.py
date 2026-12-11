"""
Triton token embedding backward (Triton counterpart of dev/cuda/encoder_backward.cu)
dwte[idx[b,t], :] += dout[b,t,:]   (repeated tokens collide -> atomics)
dwpe[t, :] += sum over b of dout[b,t,:] (optional, GPT-2 path)

version 1: program per (b*t, C block), atomic adds into dwte (fast, order nondeterministic)
version 2: deterministic: tokens sorted once, program per unique token sums its rows in fixed order

python dev/triton/encoder_backward.py
"""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from common import check, bench, setup


@triton.jit
def encoder_backward_kernel1(dwte_ptr, dout_ptr, idx_ptr, C, BLOCK: tl.constexpr):
    bt = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < C
    tok = tl.load(idx_ptr + bt).to(tl.int64)
    d = tl.load(dout_ptr + bt * C + cols, mask=mask)
    tl.atomic_add(dwte_ptr + tok * C + cols, d, mask=mask)


@triton.jit
def encoder_backward_kernel2(dwte_ptr, dout_ptr, order_ptr, starts_ptr, tokens_ptr, C, BLOCK: tl.constexpr):
    # program per (unique token, C block): rows order[starts[u] : starts[u+1]] all map to tokens[u]
    u = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < C
    start = tl.load(starts_ptr + u)
    end = tl.load(starts_ptr + u + 1)
    tok = tl.load(tokens_ptr + u).to(tl.int64)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for j in range(start, end):
        bt = tl.load(order_ptr + j).to(tl.int64)
        acc += tl.load(dout_ptr + bt * C + cols, mask=mask)
    old = tl.load(dwte_ptr + tok * C + cols, mask=mask)
    tl.store(dwte_ptr + tok * C + cols, old + acc, mask=mask)


def encoder_backward1(dwte, dout, idx, BLOCK=1024):
    B, T, C = dout.shape
    encoder_backward_kernel1[(B * T, triton.cdiv(C, BLOCK))](dwte, dout, idx, C, BLOCK=BLOCK)


def encoder_backward2(dwte, dout, idx, BLOCK=1024):
    # bucket rows by token with a stable sort (the input batch is fixed per step, done on GPU by torch)
    B, T, C = dout.shape
    flat = idx.reshape(-1).long()
    sorted_tok, order = torch.sort(flat, stable=True)
    tokens, counts = torch.unique_consecutive(sorted_tok, return_counts=True)
    starts = torch.zeros(tokens.numel() + 1, device=idx.device, dtype=torch.int64)
    starts[1:] = torch.cumsum(counts, 0)
    encoder_backward_kernel2[(tokens.numel(), triton.cdiv(C, BLOCK))](dwte, dout, order, starts, tokens, C, BLOCK=BLOCK)


if __name__ == "__main__":
    setup()
    B, T, C, V = 8, 1024, 768, 50304
    idx = torch.randint(0, 500, (B, T), device="cuda", dtype=torch.int32)  # small range -> many repeats
    wte = torch.randn(V, C, device="cuda", requires_grad=True)
    dout = torch.randn(B, T, C, device="cuda")
    F.embedding(idx.long(), wte).backward(dout)
    for name, fn in [("version 1 (atomics)", encoder_backward1), ("version 2 (sorted)", encoder_backward2)]:
        dwte = torch.zeros(V, C, device="cuda")
        fn(dwte, dout, idx)
        check(f"dwte {name}", dwte, wte.grad, atol=1e-4, rtol=1e-5)
    dwte = torch.zeros(V, C, device="cuda")
    n_bytes = 2 * B * T * C * 4
    bench(lambda: encoder_backward1(dwte, dout, idx), "triton v1 atomics", n_bytes)
    bench(lambda: encoder_backward2(dwte, dout, idx), "triton v2 sorted", n_bytes)
