"""
Triton chunked prefill attention (Triton counterpart of dev/cuda/attention_prefill.cu version 2).
Tn new queries attend to the sliding-window KV cache + the chunk itself, GQA, causal window W.

qkv (B,Tn,(NH + 2*NKV)*HS) packed [q | k | v] for the new tokens, RoPE + QK-norm already applied
k_cache, v_cache (B,NKV,W,HS) ring buffers (position p in slot p % W), pos (B) first new position
query at tq sees keys p in (tq - W, tq]: p >= pos[b] from the chunk, p < pos[b] from the cache
out (B,Tn,NH*HS). Run before kv_cache_append for the same chunk.

program per (block of BM queries, b*NH): key tiles of BN absolute positions, each tile gathered from
cache or chunk, online softmax, tl.dot for scores and p@v

python dev/triton/attention_prefill.py
"""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from common import check, bench, setup


@triton.jit
def attention_prefill_kernel(out_ptr, qkv_ptr, k_cache_ptr, v_cache_ptr, pos_ptr, Tn, NH, NKV, W, scale,
                             HS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // NH
    h = bh % NH
    kvh = h // (NH // NKV)
    ROW = (NH + 2 * NKV) * HS
    p0 = tl.load(pos_ptr + b)
    chunk = qkv_ptr + b.to(tl.int64) * Tn * ROW
    cache_off = (b * NKV + kvh).to(tl.int64) * W * HS

    t = pid_m * BM + tl.arange(0, BM)  # chunk index of each query
    tq = p0 + t                        # absolute position
    d = tl.arange(0, HS)
    q = tl.load(chunk + t[:, None] * ROW + h * HS + d[None, :], mask=t[:, None] < Tn, other=0.0) * scale

    m_i = tl.full([BM], -float("inf"), tl.float32)
    l_i = tl.zeros([BM], tl.float32)
    acc = tl.zeros([BM, HS], tl.float32)

    lo = tl.maximum(0, p0 + pid_m * BM - W + 1)  # first key any query of this block can see
    hi = p0 + tl.minimum(Tn, pid_m * BM + BM)    # one past the last query
    for start_n in range(lo, hi, BN):
        p = start_n + tl.arange(0, BN)
        in_chunk = (p >= p0) & (p < hi)
        in_cache = p < p0
        c_rows = chunk + (p - p0)[:, None] * ROW + d[None, :]
        s_rows = (cache_off + (p % W)[:, None] * HS) + d[None, :]
        k = tl.where(in_chunk[:, None], tl.load(c_rows + (NH + kvh) * HS, mask=in_chunk[:, None], other=0.0),
                     tl.load(k_cache_ptr + s_rows, mask=in_cache[:, None], other=0.0))
        v = tl.where(in_chunk[:, None], tl.load(c_rows + (NH + NKV + kvh) * HS, mask=in_chunk[:, None], other=0.0),
                     tl.load(v_cache_ptr + s_rows, mask=in_cache[:, None], other=0.0))
        s = tl.dot(q, tl.trans(k), input_precision="ieee")  # (BM, BN)
        visible = (p[None, :] <= tq[:, None]) & (tq[:, None] - p[None, :] < W)
        s = tl.where(visible, s, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)  # rows with nothing visible yet
        pr = tl.exp(s - m_safe[:, None])
        alpha = tl.exp(m_i - m_safe)
        l_i = l_i * alpha + tl.sum(pr, axis=1)
        acc = acc * alpha[:, None] + tl.dot(pr, v, input_precision="ieee")
        m_i = m_new

    acc = acc / l_i[:, None]
    tl.store(out_ptr + (b.to(tl.int64) * Tn + t[:, None]) * NH * HS + h * HS + d[None, :], acc, mask=t[:, None] < Tn)


def attention_prefill(qkv, k_cache, v_cache, pos, NH, NKV, BM=64, BN=32, num_warps=4):
    B, Tn, _ = qkv.shape
    W, HS = k_cache.shape[2], k_cache.shape[3]
    out = torch.empty(B, Tn, NH * HS, device=qkv.device)
    attention_prefill_kernel[(triton.cdiv(Tn, BM), B * NH)](out, qkv, k_cache, v_cache, pos, Tn, NH, NKV, W, HS ** -0.5,
                                                            HS=HS, BM=BM, BN=BN, num_warps=num_warps)
    return out


def reference(qkv, k_cache, v_cache, pos, NH, NKV):
    # gpt.py kv_cache path: cat cached keys with the chunk's keys, mask on absolute positions
    B, Tn, _ = qkv.shape
    W, HS = k_cache.shape[2], k_cache.shape[3]
    q, k, v = qkv.split([NH * HS, NKV * HS, NKV * HS], dim=-1)
    outs = []
    for b in range(B):
        p0 = int(pos[b])
        lo = max(0, p0 - W + 1)
        slots = torch.arange(lo, p0, device=qkv.device) % W
        kb = torch.cat([k_cache[b][:, slots], k[b].view(Tn, NKV, HS).transpose(0, 1)], dim=1)
        vb = torch.cat([v_cache[b][:, slots], v[b].view(Tn, NKV, HS).transpose(0, 1)], dim=1)
        kb = kb.repeat_interleave(NH // NKV, dim=0)
        vb = vb.repeat_interleave(NH // NKV, dim=0)
        qb = q[b].view(Tn, NH, HS).transpose(0, 1)
        att = qb @ kb.transpose(-2, -1) * HS ** -0.5
        q_pos = (p0 + torch.arange(Tn, device=qkv.device))[:, None]
        k_pos = (lo + torch.arange(kb.shape[1], device=qkv.device))[None, :]
        att = att.masked_fill(~((k_pos <= q_pos) & (q_pos - k_pos < W)), float("-inf"))
        outs.append((F.softmax(att, dim=-1) @ vb).transpose(0, 1).reshape(Tn, NH * HS))
    return torch.stack(outs)


if __name__ == "__main__":
    setup()
    B, Tn, NH, NKV, HS, W = 4, 256, 12, 2, 64, 512
    pos = torch.tensor([0, 300, 700, 1000], device="cuda", dtype=torch.int32)  # no cache, partial, wrapped, wrapped
    qkv = torch.randn(B, Tn, (NH + 2 * NKV) * HS, device="cuda")
    k_cache = torch.randn(B, NKV, W, HS, device="cuda")
    v_cache = torch.randn(B, NKV, W, HS, device="cuda")
    out = attention_prefill(qkv, k_cache, v_cache, pos, NH, NKV)
    ref = reference(qkv, k_cache, v_cache, pos.cpu(), NH, NKV)
    check("out", out, ref, atol=1e-4, rtol=1e-4)
    for BM, BN in [(32, 32), (64, 32), (64, 64)]:
        bench(lambda: attention_prefill(qkv, k_cache, v_cache, pos, NH, NKV, BM, BN), f"triton BM={BM} BN={BN}")
    bench(lambda: reference(qkv, k_cache, v_cache, pos.cpu(), NH, NKV), "torch reference (materialized)")
