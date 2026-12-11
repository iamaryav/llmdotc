"""
Triton softmax forward over the last dim (Triton counterpart of dev/cuda/softmax_forward.cu)
inp (N, C) -> out (N, C)

version 1: program per row, whole row in one block (BLOCK >= C), max/exp/sum in registers
version 2: program per row, online softmax over BLOCK-sized chunks (any C), two passes over the row

python dev/triton/softmax_forward.py
"""

import torch
import triton
import triton.language as tl
from common import check, bench, setup


@triton.jit
def softmax_forward_kernel1(out_ptr, inp_ptr, C, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < C
    x = tl.load(inp_ptr + row * C + cols, mask=mask, other=-float("inf"))
    x = x - tl.max(x, axis=0)
    e = tl.exp(x)
    tl.store(out_ptr + row * C + cols, e / tl.sum(e, axis=0), mask=mask)


@triton.jit
def softmax_forward_kernel2(out_ptr, inp_ptr, C, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    # pass 1: running max and sum, per lane, rescaling the sum when the max grows
    m = tl.full([BLOCK], -float("inf"), tl.float32)
    s = tl.zeros([BLOCK], tl.float32)
    for start in range(0, C, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        x = tl.load(inp_ptr + row * C + cols, mask=cols < C, other=-float("inf"))
        m_new = tl.maximum(m, x)
        s = s * tl.exp(m - m_new) + tl.exp(x - m_new)
        m = tl.where(m_new == -float("inf"), m, m_new)  # keep -inf lanes NaN-free
    # merge lanes
    m_row = tl.max(m, axis=0)
    s_row = tl.sum(s * tl.exp(m - m_row), axis=0)
    # pass 2: normalize
    for start in range(0, C, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        mask = cols < C
        x = tl.load(inp_ptr + row * C + cols, mask=mask)
        tl.store(out_ptr + row * C + cols, tl.exp(x - m_row) / s_row, mask=mask)


def softmax_forward(inp, version=1, BLOCK=None):
    C = inp.shape[-1]
    N = inp.numel() // C
    out = torch.empty_like(inp)
    if version == 1:
        softmax_forward_kernel1[(N,)](out, inp, C, BLOCK=triton.next_power_of_2(C))
    else:
        softmax_forward_kernel2[(N,)](out, inp, C, BLOCK=BLOCK or 1024)
    return out


if __name__ == "__main__":
    setup()
    B, T, V = 8, 1024, 50257
    for N, C in [(B * T, 1024), (B * 64, V)]:  # attention-row size and vocab size
        x = torch.randn(N, C, device="cuda") * 4
        ref = torch.softmax(x, dim=-1)
        n_bytes = 2 * N * C * 4
        print(f"\nN={N} C={C}")
        if C <= 8192:
            check("v1 out", softmax_forward(x, 1), ref, atol=1e-6, rtol=1e-5)
            bench(lambda: softmax_forward(x, 1), "triton v1", n_bytes)
        check("v2 out", softmax_forward(x, 2), ref, atol=1e-6, rtol=1e-5)
        bench(lambda: softmax_forward(x, 2), "triton v2", n_bytes)
        bench(lambda: torch.softmax(x, dim=-1), "torch", n_bytes)
