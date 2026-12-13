"""
Triton single-token decode attention with split-K / flash-decoding (Triton counterpart of
dev/cuda/attention_decode.cu version 3). GQA, sliding-window ring-buffer KV cache.

q (B,NH*HS) of the new token (RoPE + QK-norm applied); k_cache, v_cache (B,NKV,W,HS) with the new token
already appended (kv_cache_append first); pos (B) its absolute position, keys p in (pos - W, pos], slot p % W
out (B,NH*HS)

1. program per (split, b*NH): its slice of the window in tiles of BN keys, online softmax;
   one query row is too small for tl.dot, so scores and p@v are broadcast-multiply + sum
   writes unnormalized partials acc (HS), m, l
2. program per b*NH merges the S partials: rescale to the global max, divide by the total sum
S = 1 is plain one-program-per-head decode

python dev/triton/attention_decode.py
"""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from common import check, bench, setup


@triton.jit
def attention_decode_split_kernel(acc_ptr, m_ptr, l_ptr, q_ptr, k_cache_ptr, v_cache_ptr, pos_ptr, NH, NKV, W, scale,
                                  HS: tl.constexpr, BN: tl.constexpr, S: tl.constexpr):
    split = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // NH
    h = bh % NH
    kvh = h // (NH // NKV)
    pos = tl.load(pos_ptr + b)
    lo = tl.maximum(0, pos - W + 1)
    per_split = tl.cdiv(W, S)
    p_lo = lo + split * per_split
    p_hi = tl.minimum(pos + 1, p_lo + per_split)  # exclusive
    d = tl.arange(0, HS)
    q = tl.load(q_ptr + bh.to(tl.int64) * HS + d) * scale
    cache_off = (b * NKV + kvh).to(tl.int64) * W * HS

    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros([HS], tl.float32)
    for start in range(p_lo, p_hi, BN):
        p = start + tl.arange(0, BN)
        valid = p < p_hi
        rows = cache_off + (p % W)[:, None] * HS + d[None, :]
        k = tl.load(k_cache_ptr + rows, mask=valid[:, None], other=0.0)
        v = tl.load(v_cache_ptr + rows, mask=valid[:, None], other=0.0)
        s = tl.where(valid, tl.sum(k * q[None, :], axis=1), -float("inf"))  # (BN,)
        m_new = tl.maximum(m_i, tl.max(s, axis=0))  # first tile always has a valid key
        pr = tl.exp(s - m_new)
        alpha = tl.exp(m_i - m_new)
        l_i = l_i * alpha + tl.sum(pr, axis=0)
        acc = acc * alpha + tl.sum(pr[:, None] * v, axis=0)
        m_i = m_new

    out = bh.to(tl.int64) * S + split
    tl.store(acc_ptr + out * HS + d, acc)
    tl.store(m_ptr + out, m_i)  # empty split: m = -inf, l = 0, acc = 0
    tl.store(l_ptr + out, l_i)


@triton.jit
def attention_decode_combine_kernel(out_ptr, acc_ptr, m_ptr, l_ptr, HS: tl.constexpr, S: tl.constexpr):
    bh = tl.program_id(0)
    s = tl.arange(0, S)
    d = tl.arange(0, HS)
    m = tl.load(m_ptr + bh.to(tl.int64) * S + s)
    l = tl.load(l_ptr + bh.to(tl.int64) * S + s)
    acc = tl.load(acc_ptr + (bh.to(tl.int64) * S + s[:, None]) * HS + d[None, :])
    w = tl.exp(m - tl.max(m, axis=0))  # 0 for empty splits
    out = tl.sum(acc * w[:, None], axis=0) / tl.sum(l * w, axis=0)
    tl.store(out_ptr + bh.to(tl.int64) * HS + d, out)


def attention_decode(q, k_cache, v_cache, pos, NH, NKV, S=8, BN=32, num_warps=4):
    B = q.shape[0]
    W, HS = k_cache.shape[2], k_cache.shape[3]
    acc = torch.empty(B * NH, S, HS, device=q.device)
    m = torch.empty(B * NH, S, device=q.device)
    l = torch.empty(B * NH, S, device=q.device)
    out = torch.empty(B, NH * HS, device=q.device)
    attention_decode_split_kernel[(S, B * NH)](acc, m, l, q, k_cache, v_cache, pos, NH, NKV, W, HS ** -0.5,
                                               HS=HS, BN=BN, S=S, num_warps=num_warps)
    attention_decode_combine_kernel[(B * NH,)](out, acc, m, l, HS=HS, S=S)
    return out


def reference(q, k_cache, v_cache, pos, NH, NKV):
    # gpt.py kv_cache path with seq_len 1: the query sees every key still in the window
    B = q.shape[0]
    W, HS = k_cache.shape[2], k_cache.shape[3]
    outs = []
    for b in range(B):
        p = int(pos[b])
        slots = torch.arange(max(0, p - W + 1), p + 1, device=q.device) % W
        kb = k_cache[b][:, slots].repeat_interleave(NH // NKV, dim=0)  # (NH, n, HS)
        vb = v_cache[b][:, slots].repeat_interleave(NH // NKV, dim=0)
        qb = q[b].view(NH, 1, HS)
        att = F.softmax(qb @ kb.transpose(-2, -1) * HS ** -0.5, dim=-1)
        outs.append((att @ vb).reshape(NH * HS))
    return torch.stack(outs)


if __name__ == "__main__":
    setup()
    B, NH, NKV, HS, W = 4, 12, 2, 64, 512
    pos = torch.tensor([5, 300, 511, 1000], device="cuda", dtype=torch.int32)  # short, partial, full, wrapped
    q = torch.randn(B, NH * HS, device="cuda")
    k_cache = torch.randn(B, NKV, W, HS, device="cuda")
    v_cache = torch.randn(B, NKV, W, HS, device="cuda")
    ref = reference(q, k_cache, v_cache, pos.cpu(), NH, NKV)
    keys = sum(min(int(p) + 1, W) for p in pos.cpu())
    nbytes = keys * NH * HS * 2 * 4  # every query head reads its K and V rows
    for S in [1, 4, 8]:
        out = attention_decode(q, k_cache, v_cache, pos, NH, NKV, S)
        check(f"out S={S}", out, ref, atol=1e-4, rtol=1e-4)
    for S, BN in [(1, 32), (4, 32), (8, 32), (8, 64)]:
        bench(lambda: attention_decode(q, k_cache, v_cache, pos, NH, NKV, S, BN), f"triton S={S} BN={BN}", bytes_moved=nbytes)
