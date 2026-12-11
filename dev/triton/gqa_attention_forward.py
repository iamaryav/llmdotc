"""
Triton flash attention forward with GQA + causal sliding window (Triton counterpart of
dev/cuda/gqa_attention_forward.cu version 2). Also covers plain MHA: NKV = NH, W = T.

qkv (B,T,(NH + 2*NKV)*HS) packed [q | k | v], RoPE + QK-norm already applied (as in gpt.py)
query head h uses kv head h // G, G = NH // NKV; key t2 visible to query t iff t2 <= t and t - t2 < W
out (B,T,NH*HS), lse (B,NH,T) saved for the backward pass

program per (block of BM queries, b*NH): K/V tiles of BN keys inside the window, online softmax,
scores and p@v on tensor tiles with tl.dot

python dev/triton/gqa_attention_forward.py
"""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from common import check, bench, setup


@triton.jit
def gqa_attention_forward_kernel(out_ptr, lse_ptr, qkv_ptr, T, NH, NKV, W, scale,
                                 HS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // NH
    h = bh % NH
    kvh = h // (NH // NKV)
    ROW = (NH + 2 * NKV) * HS
    base = qkv_ptr + b.to(tl.int64) * T * ROW

    rm = pid_m * BM + tl.arange(0, BM)  # query positions
    d = tl.arange(0, HS)
    q = tl.load(base + rm[:, None] * ROW + h * HS + d[None, :], mask=rm[:, None] < T, other=0.0)
    q = q * scale  # pre-scale once

    m_i = tl.full([BM], -float("inf"), tl.float32)
    l_i = tl.zeros([BM], tl.float32)
    acc = tl.zeros([BM, HS], tl.float32)

    # keys any query of this block can see: [q_start - W + 1, q_end]
    lo = tl.maximum(0, pid_m * BM - W + 1)
    lo = (lo // BN) * BN
    hi = tl.minimum(T, pid_m * BM + BM)
    for start_n in range(lo, hi, BN):
        rn = start_n + tl.arange(0, BN)
        k = tl.load(base + rn[:, None] * ROW + (NH + kvh) * HS + d[None, :], mask=rn[:, None] < T, other=0.0)
        v = tl.load(base + rn[:, None] * ROW + (NH + NKV + kvh) * HS + d[None, :], mask=rn[:, None] < T, other=0.0)
        s = tl.dot(q, tl.trans(k), input_precision="ieee")  # (BM, BN)
        visible = (rn[None, :] <= rm[:, None]) & (rm[:, None] - rn[None, :] < W) & (rn[None, :] < T)
        s = tl.where(visible, s, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)  # rows with nothing visible yet
        p = tl.exp(s - m_safe[:, None])
        alpha = tl.exp(m_i - m_safe)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p, v, input_precision="ieee")
        m_i = m_new

    acc = acc / l_i[:, None]
    out_rows = out_ptr + (b.to(tl.int64) * T + rm[:, None]) * NH * HS + h * HS + d[None, :]
    tl.store(out_rows, acc, mask=rm[:, None] < T)
    tl.store(lse_ptr + bh.to(tl.int64) * T + rm, m_i + tl.log(l_i), mask=rm < T)


def gqa_attention_forward(qkv, NH, NKV, HS, W, BM=64, BN=32, num_warps=4):  # fastest on GTX 1650
    B, T, _ = qkv.shape
    out = torch.empty(B, T, NH * HS, device=qkv.device)
    lse = torch.empty(B, NH, T, device=qkv.device)
    gqa_attention_forward_kernel[(triton.cdiv(T, BM), B * NH)](out, lse, qkv, T, NH, NKV, W, HS ** -0.5,
                                                               HS=HS, BM=BM, BN=BN, num_warps=num_warps)
    return out, lse


def reference(qkv, NH, NKV, HS, W):
    # attention core of gpt.py CausalSelfAttention.forward (after RoPE and QK-norm), dropout off
    B, T, _ = qkv.shape
    q, k, v = qkv.split([NH * HS, NKV * HS, NKV * HS], dim=-1)
    q = q.view(B, T, NH, HS).transpose(1, 2)
    k = k.view(B, T, NKV, HS).transpose(1, 2).repeat_interleave(NH // NKV, dim=1)
    v = v.view(B, T, NKV, HS).transpose(1, 2).repeat_interleave(NH // NKV, dim=1)
    att = q @ k.transpose(-2, -1) * (HS ** -0.5)
    causal = torch.tril(torch.ones(T, T, device=qkv.device, dtype=torch.bool))
    window = (torch.arange(T, device=qkv.device)[:, None] - torch.arange(T, device=qkv.device)[None, :]).abs() < W
    att = att.masked_fill(~(causal & window), float("-inf"))
    lse = torch.logsumexp(att, dim=-1)
    out = (F.softmax(att, dim=-1) @ v).transpose(1, 2).reshape(B, T, NH * HS)
    return out, lse


if __name__ == "__main__":
    setup()
    B, T, HS = 4, 1024, 64
    for label, NH, NKV, W in [("gpt.py GQA + window", 12, 2, 512), ("plain MHA causal", 12, 12, 1024)]:
        print(f"\n{label}: NH={NH} NKV={NKV} W={W}")
        qkv = torch.randn(B, T, (NH + 2 * NKV) * HS, device="cuda")
        out, lse = gqa_attention_forward(qkv, NH, NKV, HS, W)
        ref_out, ref_lse = reference(qkv, NH, NKV, HS, W)
        check("out", out, ref_out, atol=1e-4, rtol=1e-4)
        check("lse", lse, ref_lse, atol=1e-4, rtol=1e-5)
        for BM, BN, nw in [(32, 32, 4), (64, 64, 4), (64, 32, 4)]:
            bench(lambda: gqa_attention_forward(qkv, NH, NKV, HS, W, BM, BN, nw), f"triton BM={BM} BN={BN}")
        bench(lambda: reference(qkv, NH, NKV, HS, W), "torch reference (materialized)")
