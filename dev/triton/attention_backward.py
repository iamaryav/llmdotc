"""
Triton flash attention backward, causal multi-head attention (Triton counterpart of
dev/cuda/attention_backward.cu version 4). For GQA + sliding window see gqa_attention_backward.py.

Recomputes att = exp(q.k * scale - lse) tile by tile, never stores a (T,T) matrix, no atomics:
1. D[b,h,t]  = dout . out = rowsum(att * datt)
2. dk, dv    program per (key block, b*NH), loops over query blocks at or after these keys:
             dv += att^T @ dout, dk += dpreatt^T @ q * scale, dpreatt = att * (datt - D), datt = dout @ v^T
3. dq        program per (query block, b*NH), loops over key blocks up to the diagonal: dq += dpreatt @ k * scale
dinp (B,T,3C) is written packed like qkv.

python dev/triton/attention_backward.py
"""

import torch
import triton
import triton.language as tl
from common import check, bench, setup
from attention_forward import attention_forward, reference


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
def attention_dkdv_kernel(dinp_ptr, dout_ptr, qkv_ptr, lse_ptr, D_ptr, T, NH, scale,
                          HS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid_n = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // NH
    h = bh % NH
    C = NH * HS
    base = qkv_ptr + b.to(tl.int64) * T * 3 * C + h * HS
    rn = pid_n * BN + tl.arange(0, BN)  # this program's keys
    d = tl.arange(0, HS)
    kmask = rn[:, None] < T
    k = tl.load(base + rn[:, None] * 3 * C + C + d[None, :], mask=kmask, other=0.0)
    v = tl.load(base + rn[:, None] * 3 * C + 2 * C + d[None, :], mask=kmask, other=0.0)
    dk = tl.zeros([BN, HS], tl.float32)
    dv = tl.zeros([BN, HS], tl.float32)

    q_lo = (pid_n * BN // BM) * BM  # causal: only queries t >= first key see these keys
    for start_m in range(q_lo, T, BM):
        rm = start_m + tl.arange(0, BM)
        qmask = rm[:, None] < T
        q = tl.load(base + rm[:, None] * 3 * C + d[None, :], mask=qmask, other=0.0)
        do = tl.load(dout_ptr + (b.to(tl.int64) * T + rm[:, None]) * C + h * HS + d[None, :], mask=qmask, other=0.0)
        lse = tl.load(lse_ptr + bh.to(tl.int64) * T + rm, mask=rm < T, other=0.0)
        Dv = tl.load(D_ptr + bh.to(tl.int64) * T + rm, mask=rm < T, other=0.0)
        sT = tl.dot(k, tl.trans(q), input_precision="ieee") * scale  # (BN, BM), transposed scores
        visible = (rn[:, None] <= rm[None, :]) & (rm[None, :] < T) & (rn[:, None] < T)
        pT = tl.where(visible, tl.exp(sT - lse[None, :]), 0.0)  # recomputed att^T
        dv += tl.dot(pT, do, input_precision="ieee")
        dpT = tl.dot(v, tl.trans(do), input_precision="ieee")    # datt^T
        dsT = pT * (dpT - Dv[None, :])                           # dpreatt^T
        dk += tl.dot(dsT, q, input_precision="ieee")

    out = dinp_ptr + (b.to(tl.int64) * T + rn[:, None]) * 3 * C + h * HS + d[None, :]
    tl.store(out + C, dk * scale, mask=kmask)
    tl.store(out + 2 * C, dv, mask=kmask)


@triton.jit
def attention_dq_kernel(dinp_ptr, dout_ptr, qkv_ptr, lse_ptr, D_ptr, T, NH, scale,
                        HS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // NH
    h = bh % NH
    C = NH * HS
    base = qkv_ptr + b.to(tl.int64) * T * 3 * C + h * HS
    rm = pid_m * BM + tl.arange(0, BM)
    d = tl.arange(0, HS)
    qmask = rm[:, None] < T
    q = tl.load(base + rm[:, None] * 3 * C + d[None, :], mask=qmask, other=0.0)
    do = tl.load(dout_ptr + (b.to(tl.int64) * T + rm[:, None]) * C + h * HS + d[None, :], mask=qmask, other=0.0)
    lse = tl.load(lse_ptr + bh.to(tl.int64) * T + rm, mask=rm < T, other=0.0)
    Dv = tl.load(D_ptr + bh.to(tl.int64) * T + rm, mask=rm < T, other=0.0)
    dq = tl.zeros([BM, HS], tl.float32)

    hi = tl.minimum(T, pid_m * BM + BM)  # causal: no key past the block's last query
    for start_n in range(0, hi, BN):
        rn = start_n + tl.arange(0, BN)
        kmask = rn[:, None] < T
        k = tl.load(base + rn[:, None] * 3 * C + C + d[None, :], mask=kmask, other=0.0)
        v = tl.load(base + rn[:, None] * 3 * C + 2 * C + d[None, :], mask=kmask, other=0.0)
        s = tl.dot(q, tl.trans(k), input_precision="ieee") * scale
        p = tl.where((rn[None, :] <= rm[:, None]) & (rn[None, :] < T), tl.exp(s - lse[:, None]), 0.0)
        dp = tl.dot(do, tl.trans(v), input_precision="ieee")
        ds = p * (dp - Dv[:, None])
        dq += tl.dot(ds, k, input_precision="ieee")

    tl.store(dinp_ptr + (b.to(tl.int64) * T + rm[:, None]) * 3 * C + h * HS + d[None, :], dq * scale, mask=qmask)


def attention_backward(dout, qkv, out, lse, NH, BM=32, BN=32, num_warps=4):
    B, T, C3 = qkv.shape
    HS = C3 // 3 // NH
    scale = HS ** -0.5
    D = torch.empty(B, NH, T, device=qkv.device)
    dinp = torch.empty_like(qkv)
    attention_D_kernel[(triton.cdiv(T, 64), B * NH)](D, dout, out, T, NH, HS=HS, BM=64)
    attention_dkdv_kernel[(triton.cdiv(T, BN), B * NH)](dinp, dout, qkv, lse, D, T, NH, scale,
                                                        HS=HS, BM=BM, BN=BN, num_warps=num_warps)
    attention_dq_kernel[(triton.cdiv(T, BM), B * NH)](dinp, dout, qkv, lse, D, T, NH, scale,
                                                      HS=HS, BM=BM, BN=BN, num_warps=num_warps)
    return dinp


if __name__ == "__main__":
    setup()
    B, T, C, NH = 4, 1024, 768, 12
    qkv = torch.randn(B, T, 3 * C, device="cuda", requires_grad=True)
    dout = torch.randn(B, T, C, device="cuda")
    ref_out, _ = reference(qkv, NH)
    ref_out.backward(dout)
    out, lse = attention_forward(qkv.detach(), NH)
    dinp = attention_backward(dout, qkv.detach(), out, lse, NH)
    check("dinp", dinp, qkv.grad, atol=1e-3, rtol=1e-3)
    for BM, BN in [(32, 32), (64, 32), (32, 64)]:
        bench(lambda: attention_backward(dout, qkv.detach(), out, lse, NH, BM, BN), f"triton BM={BM} BN={BN}")
