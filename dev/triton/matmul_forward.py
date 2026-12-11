"""
Triton matmul forward (Triton counterpart of dev/cuda/matmul_forward.cu)
out (B,T,OC) = inp (B,T,C) @ weight^T (C,OC) + bias

One generic tiled kernel C (+)= A @ B (+ bias) with arbitrary strides, so transposes are free
(just swapped strides). matmul_backward.py reuses it for dinp and dweight.
fp32 tl.dot with input_precision="ieee": exact fp32 FMA, no TF32 (sm_75 has none anyway).

python dev/triton/matmul_forward.py
"""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from common import check, bench, setup

CONFIGS = [
    triton.Config({"BM": 64, "BN": 64, "BK": 32, "GROUP_M": 8}, num_warps=4, num_stages=2),
    triton.Config({"BM": 128, "BN": 64, "BK": 32, "GROUP_M": 8}, num_warps=4, num_stages=2),
    triton.Config({"BM": 64, "BN": 128, "BK": 32, "GROUP_M": 8}, num_warps=4, num_stages=2),
    triton.Config({"BM": 128, "BN": 128, "BK": 16, "GROUP_M": 8}, num_warps=8, num_stages=2),
]


# restore_value: autotuning launches the kernel several times; with ACCUMULATE it must not keep adding
@triton.autotune(configs=CONFIGS, key=["M", "N", "K", "ACCUMULATE"], restore_value=["c_ptr"])
@triton.jit
def matmul_kernel(a_ptr, b_ptr, c_ptr, bias_ptr, M, N, K,
                  sam, sak, sbk, sbn, scm, scn,
                  HAS_BIAS: tl.constexpr, ACCUMULATE: tl.constexpr,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP_M: tl.constexpr):
    # grouped launch order: GROUP_M row-tiles walk the same B columns together -> better L2 reuse
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BM)
    num_n = tl.cdiv(N, BN)
    group = pid // (GROUP_M * num_n)
    first_m = group * GROUP_M
    group_size = min(num_m - first_m, GROUP_M)
    pid_m = first_m + (pid % group_size)
    pid_n = (pid % (GROUP_M * num_n)) // group_size

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a_ptrs = a_ptr + rm[:, None].to(tl.int64) * sam + rk[None, :] * sak
    b_ptrs = b_ptr + rk[:, None] * sbk + rn[None, :].to(tl.int64) * sbn
    acc = tl.zeros([BM, BN], dtype=tl.float32)
    for k0 in range(0, K, BK):
        a = tl.load(a_ptrs, mask=(rm[:, None] < M) & (rk[None, :] + k0 < K), other=0.0)
        b = tl.load(b_ptrs, mask=(rk[:, None] + k0 < K) & (rn[None, :] < N), other=0.0)
        acc += tl.dot(a, b, input_precision="ieee")
        a_ptrs += BK * sak
        b_ptrs += BK * sbk
    if HAS_BIAS:
        acc += tl.load(bias_ptr + rn, mask=rn < N, other=0.0)[None, :]
    c_ptrs = c_ptr + rm[:, None].to(tl.int64) * scm + rn[None, :] * scn
    mask = (rm[:, None] < M) & (rn[None, :] < N)
    if ACCUMULATE:
        acc += tl.load(c_ptrs, mask=mask)
    tl.store(c_ptrs, acc, mask=mask)


def matmul(a, b, c, bias=None, accumulate=False):
    # c (M,N) (+)= a (M,K) @ b (K,N) (+ bias); a, b may be transposed views
    M, K = a.shape
    K2, N = b.shape
    assert K == K2 and c.shape == (M, N)
    grid = lambda meta: (triton.cdiv(M, meta["BM"]) * triton.cdiv(N, meta["BN"]),)
    matmul_kernel[grid](a, b, c, bias if bias is not None else c, M, N, K,
                        a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1),
                        HAS_BIAS=bias is not None, ACCUMULATE=accumulate)
    return c


def matmul_forward(inp, weight, bias=None):
    B, T, C = inp.shape
    OC = weight.shape[0]
    out = torch.empty(B, T, OC, device=inp.device)
    matmul(inp.view(B * T, C), weight.t(), out.view(B * T, OC), bias)  # weight^T is just swapped strides
    return out


if __name__ == "__main__":
    setup()
    B, T, C = 8, 1024, 768
    OC = 4 * C
    inp = torch.randn(B, T, C, device="cuda")
    weight = torch.randn(OC, C, device="cuda")
    bias = torch.randn(OC, device="cuda")
    check("out (bias)", matmul_forward(inp, weight, bias), F.linear(inp, weight, bias), atol=1e-3, rtol=1e-4)
    check("out (no bias, gpt.py)", matmul_forward(inp, weight), F.linear(inp, weight), atol=1e-3, rtol=1e-4)
    flops = 2 * B * T * C * OC
    bench(lambda: matmul_forward(inp, weight, bias), "triton", flops=flops)
    bench(lambda: F.linear(inp, weight, bias), "torch (cuBLAS)", flops=flops)
    print("best config:", matmul_kernel.best_config)
