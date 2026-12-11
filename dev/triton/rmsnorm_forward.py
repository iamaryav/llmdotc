"""
Triton RMSNorm forward without learnable params (Triton counterpart of dev/cuda/rmsnorm_forward.cu)
gpt.py norm(x) = F.rms_norm(x, (x.size(-1),)): out = x * rstd, rstd = 1/sqrt(mean(x^2) + eps), eps = FLT_EPSILON
Used for QK-norm (rows of head_dim) and the final norm (rows of C).

ROWS rows per program as a 2D tile: rows of 64 are too short to keep a whole program busy

python dev/triton/rmsnorm_forward.py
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
def rmsnorm_forward_kernel(out_ptr, rstd_ptr, inp_ptr, N, C, eps, ROWS: tl.constexpr, BLOCK: tl.constexpr):
    row_ids = (tl.program_id(0) * ROWS + tl.arange(0, ROWS)).to(tl.int64)  # (ROWS,)
    rows = row_ids[:, None]
    cols = tl.arange(0, BLOCK)[None, :]
    mask = (rows < N) & (cols < C)
    x = tl.load(inp_ptr + rows * C + cols, mask=mask, other=0.0)
    rstd = 1.0 / tl.sqrt(tl.sum(x * x, axis=1) / C + eps)  # (ROWS,)
    tl.store(out_ptr + rows * C + cols, x * rstd[:, None], mask=mask)
    tl.store(rstd_ptr + row_ids, rstd, mask=row_ids < N)


def rmsnorm_forward(inp, ROWS=None):
    C = inp.shape[-1]
    N = inp.numel() // C
    BLOCK = triton.next_power_of_2(C)
    if ROWS is None:
        ROWS = max(1, 2048 // BLOCK)  # ~2048 elements per program
    out = torch.empty_like(inp)
    rstd = torch.empty(N, device=inp.device)
    rmsnorm_forward_kernel[(triton.cdiv(N, ROWS),)](out, rstd, inp, N, C, RMS_EPS, ROWS=ROWS, BLOCK=BLOCK)
    return out, rstd


if __name__ == "__main__":
    setup()
    B, T, C, NH = 8, 1024, 768, 12
    for label, shape in [("final norm", (B, T, C)), ("qk norm", (B, NH, T, C // NH))]:
        x = torch.randn(*shape, device="cuda")
        print(f"\n{label} {tuple(shape)}")
        out, rstd = rmsnorm_forward(x)
        check("out", out, gpt.norm(x), atol=1e-6, rtol=1e-5)
        check("rstd", rstd, torch.rsqrt(x.pow(2).mean(-1) + RMS_EPS).reshape(-1), atol=1e-6, rtol=1e-5)
        n_bytes = 2 * x.numel() * 4
        bench(lambda: rmsnorm_forward(x), "triton", n_bytes)
        bench(lambda: gpt.norm(x), "torch F.rms_norm", n_bytes)
