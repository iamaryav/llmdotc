"""
Triton permute for attention (Triton counterpart of dev/cuda/permute.cu)
qkv (B,T,3,NH,HS) -> q,k,v (B,NH,T,HS), and unpermute (B,NH,T,HS) -> (B,T,NH,HS)

python dev/triton/permute.py
"""

import torch
import triton
import triton.language as tl
from common import check, bench, setup


@triton.jit
def permute_kernel(q_ptr, k_ptr, v_ptr, qkv_ptr, T, NH, NH_P2: tl.constexpr, HS: tl.constexpr):
    # program per token row: all heads as one (NH_P2, HS) tile; one head (64 floats) per program was too little work
    bt = tl.program_id(0)
    b = bt // T
    t = bt % T
    h = tl.arange(0, NH_P2)[:, None]
    d = tl.arange(0, HS)[None, :]
    mask = h < NH
    src = qkv_ptr + bt.to(tl.int64) * 3 * NH * HS + h * HS + d
    dst = ((b * NH + h).to(tl.int64) * T + t) * HS + d
    tl.store(q_ptr + dst, tl.load(src, mask=mask), mask=mask)
    tl.store(k_ptr + dst, tl.load(src + NH * HS, mask=mask), mask=mask)
    tl.store(v_ptr + dst, tl.load(src + 2 * NH * HS, mask=mask), mask=mask)


@triton.jit
def unpermute_kernel(out_ptr, inp_ptr, T, NH, NH_P2: tl.constexpr, HS: tl.constexpr):
    bt = tl.program_id(0)
    b = bt // T
    t = bt % T
    h = tl.arange(0, NH_P2)[:, None]
    d = tl.arange(0, HS)[None, :]
    mask = h < NH
    src = ((b * NH + h).to(tl.int64) * T + t) * HS + d
    tl.store(out_ptr + bt.to(tl.int64) * NH * HS + h * HS + d, tl.load(inp_ptr + src, mask=mask), mask=mask)


def permute(qkv, NH):
    B, T, C3 = qkv.shape
    HS = C3 // 3 // NH
    q = torch.empty(B, NH, T, HS, device=qkv.device)
    k = torch.empty_like(q)
    v = torch.empty_like(q)
    permute_kernel[(B * T,)](q, k, v, qkv, T, NH, NH_P2=triton.next_power_of_2(NH), HS=HS)
    return q, k, v


def unpermute(x):
    B, NH, T, HS = x.shape
    out = torch.empty(B, T, NH * HS, device=x.device)
    unpermute_kernel[(B * T,)](out, x, T, NH, NH_P2=triton.next_power_of_2(NH), HS=HS)
    return out


if __name__ == "__main__":
    setup()
    B, T, NH, HS = 8, 1024, 12, 64
    qkv = torch.randn(B, T, 3 * NH * HS, device="cuda")
    q, k, v = permute(qkv, NH)
    ref = qkv.view(B, T, 3, NH, HS).permute(2, 0, 3, 1, 4)
    check("q", q, ref[0], atol=0, rtol=0)
    check("k", k, ref[1], atol=0, rtol=0)
    check("v", v, ref[2], atol=0, rtol=0)
    check("unpermute", unpermute(q), qkv[..., : NH * HS], atol=0, rtol=0)
    n = B * T * NH * HS
    bench(lambda: permute(qkv, NH), "triton permute", 6 * n * 4)
    bench(lambda: unpermute(q), "triton unpermute", 2 * n * 4)
    bench(lambda: [x.contiguous() for x in qkv.view(B, T, 3, NH, HS).permute(2, 0, 3, 1, 4)], "torch permute", 6 * n * 4)
