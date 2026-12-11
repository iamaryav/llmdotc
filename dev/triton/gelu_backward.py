"""
Triton GELU backward, tanh approximation (Triton counterpart of dev/cuda/gelu_backward.cu)
u = s * (x + 0.044715 x^3), s = sqrt(2/pi)
dgelu/dx = 0.5 * (1 + tanh(u)) + 0.5 * x * (1 - tanh(u)^2) * s * (1 + 3 * 0.044715 x^2)
dinp = dgelu/dx * dout

python dev/triton/gelu_backward.py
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
    return 2.0 * tl.sigmoid(2.0 * x) - 1.0


@triton.jit
def gelu_backward_kernel(dinp_ptr, inp_ptr, dout_ptr, n, GELU_SCALE: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(inp_ptr + offs, mask=mask)
    dout = tl.load(dout_ptr + offs, mask=mask)
    cube = 0.044715 * x * x * x
    th = tanh(GELU_SCALE * (x + cube))
    sech2 = 1.0 - th * th
    grad = 0.5 * (1.0 + th) + 0.5 * x * sech2 * GELU_SCALE * (1.0 + 3.0 * 0.044715 * x * x)
    tl.store(dinp_ptr + offs, grad * dout, mask=mask)


def gelu_backward(inp, dout, BLOCK=1024):
    dinp = torch.empty_like(inp)
    n = inp.numel()
    gelu_backward_kernel[(triton.cdiv(n, BLOCK),)](dinp, inp, dout, n, GELU_SCALE=GELU_SCALE, BLOCK=BLOCK)
    return dinp


if __name__ == "__main__":
    setup()
    B, T, C = 8, 1024, 768
    x = torch.randn(B, T, 4 * C, device="cuda", requires_grad=True)
    dout = torch.randn_like(x)
    F.gelu(x, approximate="tanh").backward(dout)
    check("dinp", gelu_backward(x.detach(), dout), x.grad, atol=1e-5, rtol=1e-5)
    n_bytes = 3 * x.numel() * 4
    for BLOCK in [256, 1024, 4096]:
        bench(lambda: gelu_backward(x.detach(), dout, BLOCK), f"triton BLOCK={BLOCK}", n_bytes)
