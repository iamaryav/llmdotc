"""
Triton RoPE forward, in place on packed GQA qkv (Triton counterpart of dev/cuda/rope_forward.cu)
qkv (B,T,(NH + 2*NKV)*HS) = [q heads | k heads | v heads]; q and k heads rotated, v untouched.
Half-split rotation exactly as gpt.py apply_rotary_emb:
y1 = x1 * cos + x2 * sin, y2 = -x1 * sin + x2 * cos

python dev/triton/rope_forward.py
"""

import os
import sys
import torch
import triton
import triton.language as tl
from common import check, bench, setup

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "llmc"))
import gpt  # reference: the model's own apply_rotary_emb and rotary table


@triton.jit
def rope_forward_kernel(qkv_ptr, cos_ptr, sin_ptr, T, ROW, HEADS, HEADS_P2: tl.constexpr, HALF: tl.constexpr):
    # program per token row: all q and k heads at once as a (HEADS_P2, HALF) tile
    # (one head per program left most lanes idle: only HALF=32 pairs of work)
    bt = tl.program_id(0)
    t = bt % T
    h = tl.arange(0, HEADS_P2)[:, None]
    i = tl.arange(0, HALF)[None, :]
    mask = h < HEADS
    ptr = qkv_ptr + bt * ROW + h * 2 * HALF + i
    x1 = tl.load(ptr, mask=mask)
    x2 = tl.load(ptr + HALF, mask=mask)
    c = tl.load(cos_ptr + t * HALF + i)  # same row for every head, broadcast down the tile
    s = tl.load(sin_ptr + t * HALF + i)
    tl.store(ptr, x1 * c + x2 * s, mask=mask)
    tl.store(ptr + HALF, -x1 * s + x2 * c, mask=mask)


def rope_forward_(qkv, cos, sin, NH, NKV, HS):
    # in place; cos/sin (T, HS/2) contiguous
    B, T, ROW = qkv.shape
    rope_forward_kernel[(B * T,)](qkv, cos, sin, T, ROW, NH + NKV, HEADS_P2=triton.next_power_of_2(NH + NKV), HALF=HS // 2)
    return qkv


if __name__ == "__main__":
    setup()
    B, T, NH, NKV, HS = 8, 1024, 12, 2, 64
    qkv = torch.randn(B, T, (NH + 2 * NKV) * HS, device="cuda")
    cos, sin = gpt.GPT._precompute_rotary_embeddings(None, T, HS, device="cuda")  # (1,1,T,HS/2)
    cos2, sin2 = cos[0, 0].contiguous(), sin[0, 0].contiguous()

    # reference on (B, heads, T, HS) views, like CausalSelfAttention.forward
    q, k, v = qkv.split([NH * HS, NKV * HS, NKV * HS], dim=-1)
    q_ref = gpt.apply_rotary_emb(q.view(B, T, NH, HS).transpose(1, 2), cos, sin).transpose(1, 2).reshape(B, T, -1)
    k_ref = gpt.apply_rotary_emb(k.view(B, T, NKV, HS).transpose(1, 2), cos, sin).transpose(1, 2).reshape(B, T, -1)
    ref = torch.cat([q_ref, k_ref, v], dim=-1)

    out = rope_forward_(qkv.clone(), cos2, sin2, NH, NKV, HS)
    check("qkv", out, ref, atol=1e-6, rtol=1e-6)
    n_bytes = 2 * B * T * (NH + NKV) * HS * 4
    work = qkv.clone()
    bench(lambda: rope_forward_(work, cos2, sin2, NH, NKV, HS), "triton", n_bytes)
