"""
Triton gated MLP activation backward (Triton counterpart of dev/cuda/relu_glu_backward.cu)
dg = dout * up * (gate > 0), du = dout * relu(gate), written into dgu (B,T,2I) = [dg | du]

python dev/triton/relu_glu_backward.py
"""

import torch
import triton
import triton.language as tl
from common import check, bench, setup


@triton.jit
def relu_glu_backward_kernel(dgu_ptr, dout_ptr, gu_ptr, I, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < I
    g = tl.load(gu_ptr + row * 2 * I + cols, mask=mask)
    u = tl.load(gu_ptr + row * 2 * I + I + cols, mask=mask)
    dh = tl.load(dout_ptr + row * I + cols, mask=mask)
    tl.store(dgu_ptr + row * 2 * I + cols, tl.where(g > 0.0, dh * u, 0.0), mask=mask)
    tl.store(dgu_ptr + row * 2 * I + I + cols, dh * tl.maximum(g, 0.0), mask=mask)


def relu_glu_backward(dout, gu, BLOCK=1024):
    I = gu.shape[-1] // 2
    rows = gu.numel() // (2 * I)
    dgu = torch.empty_like(gu)
    relu_glu_backward_kernel[(rows, triton.cdiv(I, BLOCK))](dgu, dout, gu, I, BLOCK=BLOCK)
    return dgu


if __name__ == "__main__":
    setup()
    B, T, C = 8, 1024, 768
    I = 4 * C
    gu = torch.randn(B, T, 2 * I, device="cuda", requires_grad=True)
    g, u = gu.split(I, dim=-1)
    dout = torch.randn(B, T, I, device="cuda")
    (torch.relu(g) * u).backward(dout)
    check("dgu", relu_glu_backward(dout, gu.detach()), gu.grad, atol=0, rtol=0)
    n_bytes = 5 * B * T * I * 4
    for BLOCK in [256, 1024, 2048]:
        bench(lambda: relu_glu_backward(dout, gu.detach(), BLOCK), f"triton BLOCK={BLOCK}", n_bytes)
