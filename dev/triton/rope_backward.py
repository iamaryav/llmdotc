"""
Triton RoPE backward, in place on packed GQA dqkv (Triton counterpart of dev/cuda/rope_backward.cu)
Rotation transpose: dx1 = dy1 * cos - dy2 * sin, dx2 = dy1 * sin + dy2 * cos

python dev/triton/rope_backward.py
"""

import os
import sys
import torch
import triton
import triton.language as tl
from common import check, bench, setup

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "llmc"))
import gpt


@triton.jit
def rope_backward_kernel(dqkv_ptr, cos_ptr, sin_ptr, T, ROW, HEADS, HEADS_P2: tl.constexpr, HALF: tl.constexpr):
    # program per token row: all q and k heads at once as a (HEADS_P2, HALF) tile
    # (one head per program left most lanes idle: only HALF=32 pairs of work)
    bt = tl.program_id(0)
    t = bt % T
    h = tl.arange(0, HEADS_P2)[:, None]
    i = tl.arange(0, HALF)[None, :]
    mask = h < HEADS
    ptr = dqkv_ptr + bt * ROW + h * 2 * HALF + i
    dy1 = tl.load(ptr, mask=mask)
    dy2 = tl.load(ptr + HALF, mask=mask)
    c = tl.load(cos_ptr + t * HALF + i)  # same row for every head, broadcast down the tile
    s = tl.load(sin_ptr + t * HALF + i)
    tl.store(ptr, dy1 * c - dy2 * s, mask=mask)
    tl.store(ptr + HALF, dy1 * s + dy2 * c, mask=mask)


def rope_backward_(dqkv, cos, sin, NH, NKV, HS):
    B, T, ROW = dqkv.shape
    rope_backward_kernel[(B * T,)](dqkv, cos, sin, T, ROW, NH + NKV, HEADS_P2=triton.next_power_of_2(NH + NKV), HALF=HS // 2)
    return dqkv


if __name__ == "__main__":
    setup()
    B, T, NH, NKV, HS = 8, 1024, 12, 2, 64
    qkv = torch.randn(B, T, (NH + 2 * NKV) * HS, device="cuda", requires_grad=True)
    cos, sin = gpt.GPT._precompute_rotary_embeddings(None, T, HS, device="cuda")
    cos2, sin2 = cos[0, 0].contiguous(), sin[0, 0].contiguous()

    # autograd through the model's own rope gives the reference dqkv
    q, k, v = qkv.split([NH * HS, NKV * HS, NKV * HS], dim=-1)
    q_r = gpt.apply_rotary_emb(q.view(B, T, NH, HS).transpose(1, 2), cos, sin)
    k_r = gpt.apply_rotary_emb(k.view(B, T, NKV, HS).transpose(1, 2), cos, sin)
    dq = torch.randn_like(q_r)
    dk = torch.randn_like(k_r)
    dv = torch.randn(B, T, NKV * HS, device="cuda")
    torch.autograd.backward([q_r, k_r, v], [dq, dk, dv])

    dqkv = torch.cat([dq.transpose(1, 2).reshape(B, T, -1), dk.transpose(1, 2).reshape(B, T, -1), dv], dim=-1)
    check("dqkv", rope_backward_(dqkv.clone(), cos2, sin2, NH, NKV, HS), qkv.grad, atol=1e-6, rtol=1e-6)
    n_bytes = 2 * B * T * (NH + NKV) * HS * 4
    bench(lambda: rope_backward_(dqkv, cos2, sin2, NH, NKV, HS), "triton", n_bytes)
