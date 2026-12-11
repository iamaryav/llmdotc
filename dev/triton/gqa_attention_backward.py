"""
Triton flash attention backward with GQA + causal sliding window (Triton counterpart of
dev/cuda/gqa_attention_backward.cu version 2). Also covers plain MHA: NKV = NH, W = T.

Recomputes p = exp(q.k * scale - lse) tile by tile, never stores a (T,T) matrix, no atomics:
1. D[b,h,t]  = dout . out (row dots)
2. dk, dv    program per (key block, b*NKV), loops over the G query heads and the query blocks that
             can see these keys: dv += p^T @ dout, dk += ds^T @ q * scale, ds = p * (dp - D), dp = dout @ v^T
3. dq        program per (query block, b*NH), loops over the key blocks in the window: dq += ds @ k * scale
dqkv (B,T,(NH + 2*NKV)*HS) is written packed like qkv.

python dev/triton/gqa_attention_backward.py
"""

import torch
import triton
import triton.language as tl
from common import check, bench, setup
from gqa_attention_forward import gqa_attention_forward, reference


@triton.jit
def attention_D_kernel(D_ptr, dout_ptr, out_ptr, T, NH, HS: tl.constexpr, BM: tl.constexpr):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // NH
    h = bh % NH
    rm = pid_m * BM + tl.arange(0, BM)
    d = tl.arange(0, HS)
    off = (b.to(tl.int64) * T + rm[:, None]) * NH * HS + h * HS + d[None, :]
    mask = rm[:, None] < T
    dot = tl.sum(tl.load(dout_ptr + off, mask=mask, other=0.0) * tl.load(out_ptr + off, mask=mask, other=0.0), axis=1)
    tl.store(D_ptr + bh.to(tl.int64) * T + rm, dot, mask=rm < T)


@triton.jit
def attention_dkdv_kernel(dqkv_ptr, dout_ptr, qkv_ptr, lse_ptr, D_ptr, T, NH, NKV, W, scale,
                          HS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid_n = tl.program_id(0)
    bkv = tl.program_id(1)
    b = bkv // NKV
    kvh = bkv % NKV
    G = NH // NKV
    ROW = (NH + 2 * NKV) * HS
    base = qkv_ptr + b.to(tl.int64) * T * ROW
    rn = pid_n * BN + tl.arange(0, BN)  # this program's keys
    d = tl.arange(0, HS)
    kmask = rn[:, None] < T
    k = tl.load(base + rn[:, None] * ROW + (NH + kvh) * HS + d[None, :], mask=kmask, other=0.0)
    v = tl.load(base + rn[:, None] * ROW + (NH + NKV + kvh) * HS + d[None, :], mask=kmask, other=0.0)
    dk = tl.zeros([BN, HS], tl.float32)
    dv = tl.zeros([BN, HS], tl.float32)

    # queries that can see these keys: t in [k_start, k_end + W - 1]
    q_lo = (pid_n * BN // BM) * BM
    q_hi = tl.minimum(T, pid_n * BN + BN - 1 + W)
    for g in range(0, G):
        h = kvh * G + g
        for start_m in range(q_lo, q_hi, BM):
            rm = start_m + tl.arange(0, BM)
            qmask = rm[:, None] < T
            q = tl.load(base + rm[:, None] * ROW + h * HS + d[None, :], mask=qmask, other=0.0)
            do = tl.load(dout_ptr + (b.to(tl.int64) * T + rm[:, None]) * NH * HS + h * HS + d[None, :], mask=qmask, other=0.0)
            lse = tl.load(lse_ptr + (b * NH + h).to(tl.int64) * T + rm, mask=rm < T, other=0.0)
            Dv = tl.load(D_ptr + (b * NH + h).to(tl.int64) * T + rm, mask=rm < T, other=0.0)
            sT = tl.dot(k, tl.trans(q), input_precision="ieee") * scale  # (BN, BM)
            visible = (rn[:, None] <= rm[None, :]) & (rm[None, :] - rn[:, None] < W) & (rm[None, :] < T) & (rn[:, None] < T)
            pT = tl.where(visible, tl.exp(sT - lse[None, :]), 0.0)
            dv += tl.dot(pT, do, input_precision="ieee")
            dpT = tl.dot(v, tl.trans(do), input_precision="ieee")
            dsT = pT * (dpT - Dv[None, :])
            dk += tl.dot(dsT, q, input_precision="ieee")

    out = dqkv_ptr + (b.to(tl.int64) * T + rn[:, None]) * ROW + d[None, :]
    tl.store(out + (NH + kvh) * HS, dk * scale, mask=kmask)
    tl.store(out + (NH + NKV + kvh) * HS, dv, mask=kmask)


@triton.jit
def attention_dq_kernel(dqkv_ptr, dout_ptr, qkv_ptr, lse_ptr, D_ptr, T, NH, NKV, W, scale,
                        HS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // NH
    h = bh % NH
    kvh = h // (NH // NKV)
    ROW = (NH + 2 * NKV) * HS
    base = qkv_ptr + b.to(tl.int64) * T * ROW
    rm = pid_m * BM + tl.arange(0, BM)
    d = tl.arange(0, HS)
    qmask = rm[:, None] < T
    q = tl.load(base + rm[:, None] * ROW + h * HS + d[None, :], mask=qmask, other=0.0)
    do = tl.load(dout_ptr + (b.to(tl.int64) * T + rm[:, None]) * NH * HS + h * HS + d[None, :], mask=qmask, other=0.0)
    lse = tl.load(lse_ptr + bh.to(tl.int64) * T + rm, mask=rm < T, other=0.0)
    Dv = tl.load(D_ptr + bh.to(tl.int64) * T + rm, mask=rm < T, other=0.0)
    dq = tl.zeros([BM, HS], tl.float32)

    lo = tl.maximum(0, pid_m * BM - W + 1)
    lo = (lo // BN) * BN
    hi = tl.minimum(T, pid_m * BM + BM)
    for start_n in range(lo, hi, BN):
        rn = start_n + tl.arange(0, BN)
        kmask = rn[:, None] < T
        k = tl.load(base + rn[:, None] * ROW + (NH + kvh) * HS + d[None, :], mask=kmask, other=0.0)
        v = tl.load(base + rn[:, None] * ROW + (NH + NKV + kvh) * HS + d[None, :], mask=kmask, other=0.0)
        s = tl.dot(q, tl.trans(k), input_precision="ieee") * scale
        visible = (rn[None, :] <= rm[:, None]) & (rm[:, None] - rn[None, :] < W) & (rn[None, :] < T)
        p = tl.where(visible, tl.exp(s - lse[:, None]), 0.0)
        dp = tl.dot(do, tl.trans(v), input_precision="ieee")
        ds = p * (dp - Dv[:, None])
        dq += tl.dot(ds, k, input_precision="ieee")

    tl.store(dqkv_ptr + (b.to(tl.int64) * T + rm[:, None]) * ROW + h * HS + d[None, :], dq * scale, mask=qmask)


def gqa_attention_backward(dout, qkv, out, lse, NH, NKV, HS, W, BM=32, BN=32, num_warps=4):
    B, T, _ = qkv.shape
    scale = HS ** -0.5
    D = torch.empty(B, NH, T, device=qkv.device)
    dqkv = torch.empty_like(qkv)
    attention_D_kernel[(triton.cdiv(T, 64), B * NH)](D, dout, out, T, NH, HS=HS, BM=64)
    attention_dkdv_kernel[(triton.cdiv(T, BN), B * NKV)](dqkv, dout, qkv, lse, D, T, NH, NKV, W, scale,
                                                         HS=HS, BM=BM, BN=BN, num_warps=num_warps)
    attention_dq_kernel[(triton.cdiv(T, BM), B * NH)](dqkv, dout, qkv, lse, D, T, NH, NKV, W, scale,
                                                      HS=HS, BM=BM, BN=BN, num_warps=num_warps)
    return dqkv


if __name__ == "__main__":
    setup()
    B, T, HS = 4, 1024, 64
    for label, NH, NKV, W in [("gpt.py GQA + window", 12, 2, 512), ("plain MHA causal", 12, 12, 1024)]:
        print(f"\n{label}: NH={NH} NKV={NKV} W={W}")
        qkv = torch.randn(B, T, (NH + 2 * NKV) * HS, device="cuda", requires_grad=True)
        dout = torch.randn(B, T, NH * HS, device="cuda")
        ref_out, _ = reference(qkv, NH, NKV, HS, W)
        ref_out.backward(dout)
        out, lse = gqa_attention_forward(qkv.detach(), NH, NKV, HS, W)
        dqkv = gqa_attention_backward(dout, qkv.detach(), out, lse, NH, NKV, HS, W)
        check("dqkv", dqkv, qkv.grad, atol=1e-3, rtol=1e-3)
        for BM, BN in [(32, 32), (64, 32), (32, 64)]:
            bench(lambda: gqa_attention_backward(dout, qkv.detach(), out, lse, NH, NKV, HS, W, BM, BN), f"triton BM={BM} BN={BN}")
