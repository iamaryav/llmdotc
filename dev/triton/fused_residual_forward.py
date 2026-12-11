"""
Triton fused residual + layernorm forward (Triton counterpart of dev/cuda/fused_residual_forward.cu)
residual = inp1 + inp2, normed = layernorm(residual) * weight + bias, plus mean/rstd for backward

python dev/triton/fused_residual_forward.py
"""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from common import check, bench, setup


@triton.jit
def fused_residual_forward_kernel(res_ptr, normed_ptr, mean_ptr, rstd_ptr, inp1_ptr, inp2_ptr, w_ptr, b_ptr,
                                  C, eps, BLOCK: tl.constexpr):
    # program per row; residual stays in registers between the add and the norm (no re-read)
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < C
    r = tl.load(inp1_ptr + row * C + cols, mask=mask, other=0.0) + tl.load(inp2_ptr + row * C + cols, mask=mask, other=0.0)
    tl.store(res_ptr + row * C + cols, r, mask=mask)
    mean = tl.sum(r, axis=0) / C
    rc = tl.where(mask, r - mean, 0.0)
    rstd = 1.0 / tl.sqrt(tl.sum(rc * rc, axis=0) / C + eps)
    w = tl.load(w_ptr + cols, mask=mask)
    b = tl.load(b_ptr + cols, mask=mask)
    tl.store(normed_ptr + row * C + cols, rc * rstd * w + b, mask=mask)
    tl.store(mean_ptr + row, mean)
    tl.store(rstd_ptr + row, rstd)


def fused_residual_forward(inp1, inp2, weight, bias, eps=1e-5):
    C = inp1.shape[-1]
    N = inp1.numel() // C
    residual = torch.empty_like(inp1)
    normed = torch.empty_like(inp1)
    mean = torch.empty(N, device=inp1.device)
    rstd = torch.empty(N, device=inp1.device)
    fused_residual_forward_kernel[(N,)](residual, normed, mean, rstd, inp1, inp2, weight, bias, C, eps,
                                        BLOCK=triton.next_power_of_2(C))
    return residual, normed, mean, rstd


if __name__ == "__main__":
    setup()
    B, T, C = 8, 1024, 768
    a = torch.randn(B, T, C, device="cuda")
    b_ = torch.randn(B, T, C, device="cuda")
    w = torch.randn(C, device="cuda")
    bias = torch.randn(C, device="cuda")
    residual, normed, mean, rstd = fused_residual_forward(a, b_, w, bias)
    ref_res = a + b_
    check("residual", residual, ref_res, atol=0, rtol=0)
    check("normed", normed, F.layer_norm(ref_res, (C,), w, bias, 1e-5), atol=1e-5, rtol=1e-5)
    check("mean", mean, ref_res.mean(-1).reshape(-1), atol=1e-6, rtol=1e-5)
    n_bytes = 4 * B * T * C * 4
    bench(lambda: fused_residual_forward(a, b_, w, bias), "triton fused", n_bytes)
    bench(lambda: F.layer_norm(a + b_, (C,), w, bias, 1e-5), "torch (add + layer_norm)", n_bytes)
