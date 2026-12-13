"""
Triton flash attention forward, causal multi-head attention (Triton counterpart of
dev/cuda/attention_forward.cu version 2). For GQA + sliding window see gqa_attention_forward.py.

qkv (B,T,3C) packed [q | k | v], NH heads, HS = C/NH
out (B,T,C), lse (B,NH,T) = logsumexp of the scaled scores, saved for the backward pass

program per (block of BM queries, b*NH): K/V tiles of BN keys up to the diagonal, online softmax,
scores and p@v on tensor tiles with tl.dot, (T,T) matrix never stored

python dev/triton/attention_forward.py
"""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from common import check, bench, setup


@triton.jit
def attention_forward_kernel(out_ptr, lse_ptr, qkv_ptr, T, NH, scale,
                             HS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // NH
    h = bh % NH
    C = NH * HS
    base = qkv_ptr + b.to(tl.int64) * T * 3 * C + h * HS

    rm = pid_m * BM + tl.arange(0, BM)  # query positions
    d = tl.arange(0, HS)
    q = tl.load(base + rm[:, None] * 3 * C + d[None, :], mask=rm[:, None] < T, other=0.0)
    q = q * scale  # pre-scale once

    m_i = tl.full([BM], -float("inf"), tl.float32)  # running max
    l_i = tl.zeros([BM], tl.float32)                # running sum of exp(s - m)
    acc = tl.zeros([BM, HS], tl.float32)

    hi = tl.minimum(T, pid_m * BM + BM)  # causal: no key past the block's last query
    for start_n in range(0, hi, BN):
        rn = start_n + tl.arange(0, BN)
        kmask = rn[:, None] < T
        k = tl.load(base + rn[:, None] * 3 * C + C + d[None, :], mask=kmask, other=0.0)
        v = tl.load(base + rn[:, None] * 3 * C + 2 * C + d[None, :], mask=kmask, other=0.0)
        s = tl.dot(q, tl.trans(k), input_precision="ieee")  # (BM, BN)
        s = tl.where((rn[None, :] <= rm[:, None]) & (rn[None, :] < T), s, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))  # key 0 is always visible, so m_new is finite
        p = tl.exp(s - m_new[:, None])
        alpha = tl.exp(m_i - m_new)  # rescale old state when the max grows
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p, v, input_precision="ieee")
        m_i = m_new

    acc = acc / l_i[:, None]
    tl.store(out_ptr + (b.to(tl.int64) * T + rm[:, None]) * C + h * HS + d[None, :], acc, mask=rm[:, None] < T)
    tl.store(lse_ptr + bh.to(tl.int64) * T + rm, m_i + tl.log(l_i), mask=rm < T)


def attention_forward(qkv, NH, BM=64, BN=32, num_warps=4):
    B, T, C3 = qkv.shape
    C = C3 // 3
    HS = C // NH
    out = torch.empty(B, T, C, device=qkv.device)
    lse = torch.empty(B, NH, T, device=qkv.device)
    attention_forward_kernel[(triton.cdiv(T, BM), B * NH)](out, lse, qkv, T, NH, HS ** -0.5,
                                                           HS=HS, BM=BM, BN=BN, num_warps=num_warps)
    return out, lse


def reference(qkv, NH):
    # materialized causal attention, same math as attention_forward_cpu
    B, T, C3 = qkv.shape
    C = C3 // 3
    HS = C // NH
    q, k, v = (x.view(B, T, NH, HS).transpose(1, 2) for x in qkv.split(C, dim=-1))
    att = q @ k.transpose(-2, -1) * (HS ** -0.5)
    causal = torch.tril(torch.ones(T, T, device=qkv.device, dtype=torch.bool))
    att = att.masked_fill(~causal, float("-inf"))
    lse = torch.logsumexp(att, dim=-1)
    out = (F.softmax(att, dim=-1) @ v).transpose(1, 2).reshape(B, T, C)
    return out, lse


if __name__ == "__main__":
    setup()
    B, T, C, NH = 4, 1024, 768, 12
    qkv = torch.randn(B, T, 3 * C, device="cuda")
    out, lse = attention_forward(qkv, NH)
    ref_out, ref_lse = reference(qkv, NH)
    check("out", out, ref_out, atol=1e-4, rtol=1e-4)
    check("lse", lse, ref_lse, atol=1e-4, rtol=1e-5)
    for BM, BN, nw in [(32, 32, 4), (64, 64, 4), (64, 32, 4)]:
        bench(lambda: attention_forward(qkv, NH, BM, BN, nw), f"triton BM={BM} BN={BN}")
    bench(lambda: reference(qkv, NH), "torch reference (materialized)")
    q, k, v = (x.view(B, T, NH, C // NH).transpose(1, 2) for x in qkv.split(C, dim=-1))
    bench(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True), "torch sdpa")
