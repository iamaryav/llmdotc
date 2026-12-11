"""
Triton residual forward: out = inp1 + inp2 (Triton counterpart of dev/cuda/residual_forward.cu)

python dev/triton/residual_forward.py
"""

import torch
import triton
import triton.language as tl
from common import check, bench, setup


@triton.jit
def residual_forward_kernel(out_ptr, inp1_ptr, inp2_ptr, n, BLOCK: tl.constexpr):
    # program per BLOCK contiguous elements (CUDA: block of threads, thread per element)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    a = tl.load(inp1_ptr + offs, mask=mask)
    b = tl.load(inp2_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, a + b, mask=mask)


def residual_forward(inp1, inp2, BLOCK=1024):
    out = torch.empty_like(inp1)
    n = inp1.numel()
    residual_forward_kernel[(triton.cdiv(n, BLOCK),)](out, inp1, inp2, n, BLOCK=BLOCK)
    return out


if __name__ == "__main__":
    setup()
    B, T, C = 8, 1024, 768
    inp1 = torch.randn(B, T, C, device="cuda")
    inp2 = torch.randn(B, T, C, device="cuda")
    check("out", residual_forward(inp1, inp2), inp1 + inp2, atol=0, rtol=0)
    n_bytes = 3 * inp1.numel() * 4
    for BLOCK in [256, 512, 1024, 2048, 4096]:
        bench(lambda: residual_forward(inp1, inp2, BLOCK), f"triton BLOCK={BLOCK}", n_bytes)
    bench(lambda: inp1 + inp2, "torch", n_bytes)
