"""
Triton layernorm forward (Triton counterpart of dev/cuda/layernorm_forward.cu)
out = (x - mean) * rstd * weight + bias, rstd = 1/sqrt(var + 1e-5), also returns mean and rstd

program per row, whole row in registers (BLOCK = next pow2 >= C), exact two-pass variance

python dev/triton/layernorm_forward.py
"""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from common import check, bench, setup


@triton.jit
def layernorm_forward_kernel(out_ptr, mean_ptr, rstd_ptr, inp_ptr, w_ptr, b_ptr, C, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < C
    x = tl.load(inp_ptr + row * C + cols, mask=mask, other=0.0)
    mean = tl.sum(x, axis=0) / C
    xc = tl.where(mask, x - mean, 0.0)  # padded lanes must not count in the variance
    var = tl.sum(xc * xc, axis=0) / C
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(w_ptr + cols, mask=mask)
    b = tl.load(b_ptr + cols, mask=mask)
    tl.store(out_ptr + row * C + cols, xc * rstd * w + b, mask=mask)
    tl.store(mean_ptr + row, mean)
    tl.store(rstd_ptr + row, rstd)


def layernorm_forward(inp, weight, bias, eps=1e-5, num_warps=4):
    C = inp.shape[-1]
    N = inp.numel() // C
    out = torch.empty_like(inp)
    mean = torch.empty(N, device=inp.device)
    rstd = torch.empty(N, device=inp.device)
    layernorm_forward_kernel[(N,)](out, mean, rstd, inp, weight, bias, C, eps,
                                   BLOCK=triton.next_power_of_2(C), num_warps=num_warps)
    return out, mean, rstd


if __name__ == "__main__":
    setup()
    B, T, C = 8, 1024, 768
    x = torch.randn(B, T, C, device="cuda")
    w = torch.randn(C, device="cuda")
    b = torch.randn(C, device="cuda")
    out, mean, rstd = layernorm_forward(x, w, b)
    check("out", out, F.layer_norm(x, (C,), w, b, 1e-5), atol=1e-5, rtol=1e-5)
    check("mean", mean, x.mean(-1).reshape(-1), atol=1e-6, rtol=1e-5)
    check("rstd", rstd, torch.rsqrt(x.var(-1, unbiased=False) + 1e-5).reshape(-1), atol=1e-5, rtol=1e-5)
    n_bytes = 2 * B * T * C * 4
    for nw in [1, 2, 4, 8]:
        bench(lambda: layernorm_forward(x, w, b, num_warps=nw), f"triton num_warps={nw}", n_bytes)
    bench(lambda: F.layer_norm(x, (C,), w, b, 1e-5), "torch", n_bytes)
