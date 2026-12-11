"""
Triton gated MLP activation forward (Triton counterpart of dev/cuda/relu_glu_forward.cu)
gu (B,T,2I) = [gate | up] from one fused matmul, out (B,T,I) = relu(gate) * up  (gpt.py MLP)

python dev/triton/relu_glu_forward.py
"""

import torch
import triton
import triton.language as tl
from common import check, bench, setup


@triton.jit
def relu_glu_forward_kernel(out_ptr, gu_ptr, I, BLOCK: tl.constexpr):
    # grid (rows, ceil(I / BLOCK)): 2D grid avoids a div/mod per element
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < I
    g = tl.load(gu_ptr + row * 2 * I + cols, mask=mask)
    u = tl.load(gu_ptr + row * 2 * I + I + cols, mask=mask)
    tl.store(out_ptr + row * I + cols, tl.maximum(g, 0.0) * u, mask=mask)


def relu_glu_forward(gu, BLOCK=1024):
    *lead, I2 = gu.shape
    I = I2 // 2
    rows = gu.numel() // I2
    out = torch.empty(*lead, I, device=gu.device, dtype=gu.dtype)
    relu_glu_forward_kernel[(rows, triton.cdiv(I, BLOCK))](out, gu, I, BLOCK=BLOCK)
    return out


if __name__ == "__main__":
    setup()
    B, T, C = 8, 1024, 768
    I = 4 * C
    gu = torch.randn(B, T, 2 * I, device="cuda")
    g, u = gu.split(I, dim=-1)
    check("out", relu_glu_forward(gu), torch.relu(g) * u, atol=0, rtol=0)
    n_bytes = 3 * B * T * I * 4
    for BLOCK in [256, 1024, 2048]:
        bench(lambda: relu_glu_forward(gu, BLOCK), f"triton BLOCK={BLOCK}", n_bytes)
    bench(lambda: torch.relu(g) * u, "torch (2 kernels)", n_bytes)
