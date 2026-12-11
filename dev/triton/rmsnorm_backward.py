"""
Triton RMSNorm backward without learnable params (Triton counterpart of dev/cuda/rmsnorm_backward.cu)
dinp += rstd * (dout - x * rstd^2 * mean(dout * x))

python dev/triton/rmsnorm_backward.py
"""

import os
import sys
import torch
import triton
import triton.language as tl
from common import check, bench, setup

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "llmc"))
import gpt

RMS_EPS = torch.finfo(torch.float32).eps


@triton.jit
def rmsnorm_backward_kernel(dinp_ptr, dout_ptr, inp_ptr, rstd_ptr, N, C, ROWS: tl.constexpr, BLOCK: tl.constexpr):
    rows = (tl.program_id(0) * ROWS + tl.arange(0, ROWS)).to(tl.int64)[:, None]
    cols = tl.arange(0, BLOCK)[None, :]
    mask = (rows < N) & (cols < C)
    x = tl.load(inp_ptr + rows * C + cols, mask=mask, other=0.0)
    dy = tl.load(dout_ptr + rows * C + cols, mask=mask, other=0.0)
    r = tl.load(rstd_ptr + rows, mask=rows < N, other=0.0)  # (ROWS, 1)
    dot = tl.sum(dy * x, axis=1)[:, None] / C
    dx = r * (dy - x * r * r * dot)
    old = tl.load(dinp_ptr + rows * C + cols, mask=mask)
    tl.store(dinp_ptr + rows * C + cols, old + dx, mask=mask)


def rmsnorm_backward(dinp, dout, inp, rstd, ROWS=None):
    C = inp.shape[-1]
    N = inp.numel() // C
    BLOCK = triton.next_power_of_2(C)
    if ROWS is None:
        ROWS = max(1, 2048 // BLOCK)
    rmsnorm_backward_kernel[(triton.cdiv(N, ROWS),)](dinp, dout, inp, rstd, N, C, ROWS=ROWS, BLOCK=BLOCK)


if __name__ == "__main__":
    setup()
    B, T, C, NH = 8, 1024, 768, 12
    for label, shape in [("final norm", (B, T, C)), ("qk norm", (B, NH, T, C // NH))]:
        x = torch.randn(*shape, device="cuda", requires_grad=True)
        dout = torch.randn(*shape, device="cuda")
        gpt.norm(x).backward(dout)
        rstd = torch.rsqrt(x.detach().pow(2).mean(-1) + RMS_EPS).reshape(-1)
        print(f"\n{label} {tuple(shape)}")
        dinp = torch.zeros_like(x)
        rmsnorm_backward(dinp, dout, x.detach(), rstd)
        check("dinp", dinp, x.grad, atol=1e-5, rtol=1e-4)
        n_bytes = 4 * x.numel() * 4
        bench(lambda: rmsnorm_backward(dinp, dout, x.detach(), rstd), "triton", n_bytes)
