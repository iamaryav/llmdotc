"""
Triton matmul backward, bias only (Triton counterpart of dev/cuda/matmul_backward_bias.cu)
dbias[o] += sum over rows of dout[row, o]

Like CUDA version 5: grid (OC blocks, row slices) writes partial column sums, a second kernel adds
them in fixed order (deterministic, enough programs to fill the GPU).

python dev/triton/matmul_backward_bias.py
"""

import torch
import triton
import triton.language as tl
from common import check, bench, setup


@triton.jit
def bias_partial_kernel(partial_ptr, dout_ptr, N, OC, ROWS_PER_SLICE, BLOCK_O: tl.constexpr, BLOCK_R: tl.constexpr):
    cols = tl.program_id(0) * BLOCK_O + tl.arange(0, BLOCK_O)
    slice_id = tl.program_id(1)
    acc = tl.zeros([BLOCK_R, BLOCK_O], tl.float32)
    for r0 in range(0, ROWS_PER_SLICE, BLOCK_R):
        rows = slice_id * ROWS_PER_SLICE + r0 + tl.arange(0, BLOCK_R)
        mask = (rows[:, None] < N) & (cols[None, :] < OC)
        acc += tl.load(dout_ptr + rows[:, None].to(tl.int64) * OC + cols[None, :], mask=mask, other=0.0)
    tl.store(partial_ptr + slice_id * OC + cols, tl.sum(acc, axis=0), mask=cols < OC)


@triton.jit
def bias_reduce_kernel(dbias_ptr, partial_ptr, S, OC, BLOCK: tl.constexpr):
    cols = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < OC
    acc = tl.zeros([BLOCK], tl.float32)
    for s in range(S):
        acc += tl.load(partial_ptr + s * OC + cols, mask=mask)
    tl.store(dbias_ptr + cols, tl.load(dbias_ptr + cols, mask=mask) + acc, mask=mask)


def matmul_backward_bias(dbias, dout, SLICES=32, BLOCK_O=64, BLOCK_R=32):
    OC = dout.shape[-1]
    N = dout.numel() // OC
    rows_per_slice = triton.cdiv(triton.cdiv(N, SLICES), BLOCK_R) * BLOCK_R
    S = triton.cdiv(N, rows_per_slice)
    partial = torch.empty(S, OC, device=dout.device)
    bias_partial_kernel[(triton.cdiv(OC, BLOCK_O), S)](partial, dout, N, OC, rows_per_slice, BLOCK_O=BLOCK_O, BLOCK_R=BLOCK_R)
    bias_reduce_kernel[(triton.cdiv(OC, 256),)](dbias, partial, S, OC, BLOCK=256)


if __name__ == "__main__":
    setup()
    B, T, C = 8, 1024, 768
    OC = 4 * C
    dout = torch.randn(B, T, OC, device="cuda")
    dbias = torch.zeros(OC, device="cuda")
    matmul_backward_bias(dbias, dout)
    check("dbias", dbias, dout.sum(dim=(0, 1)), atol=5e-3, rtol=1e-5)
    n_bytes = B * T * OC * 4
    for SLICES in [8, 32, 128]:
        bench(lambda: matmul_backward_bias(dbias, dout, SLICES), f"triton SLICES={SLICES}", n_bytes)
    bench(lambda: dout.sum(dim=(0, 1)), "torch sum", n_bytes)
