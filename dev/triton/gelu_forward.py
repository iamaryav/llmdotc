"""
Triton GELU forward, tanh approximation (Triton counterpart of dev/cuda/gelu_forward.cu)
out = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))

python dev/triton/gelu_forward.py
"""

import math
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from common import check, bench, setup

GELU_SCALE = math.sqrt(2.0 / math.pi)


@triton.jit
def tanh(x):
    # tanh(x) = 2 * sigmoid(2x) - 1, stable for large |x|
    return 2.0 * tl.sigmoid(2.0 * x) - 1.0


@triton.jit
def gelu_forward_kernel(out_ptr, inp_ptr, n, GELU_SCALE: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(inp_ptr + offs, mask=mask)
    cube = 0.044715 * x * x * x
    tl.store(out_ptr + offs, 0.5 * x * (1.0 + tanh(GELU_SCALE * (x + cube))), mask=mask)


def gelu_forward(inp, BLOCK=1024):
    out = torch.empty_like(inp)
    n = inp.numel()
    gelu_forward_kernel[(triton.cdiv(n, BLOCK),)](out, inp, n, GELU_SCALE=GELU_SCALE, BLOCK=BLOCK)
    return out


if __name__ == "__main__":
    setup()
    B, T, C = 8, 1024, 768
    x = torch.randn(B, T, 4 * C, device="cuda")
    check("out", gelu_forward(x), F.gelu(x, approximate="tanh"), atol=1e-5, rtol=1e-5)
    n_bytes = 2 * x.numel() * 4
    for BLOCK in [256, 1024, 4096]:
        bench(lambda: gelu_forward(x, BLOCK), f"triton BLOCK={BLOCK}", n_bytes)
    bench(lambda: F.gelu(x, approximate="tanh"), "torch", n_bytes)
