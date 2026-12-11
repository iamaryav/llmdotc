"""
Triton triangular q @ k^T for causal attention scores (Triton counterpart of dev/cuda/trimat_forward.cu)
preatt (B,NH,T,T)[t1,t2] = q[t1] . k[t2] * scale for t2 <= t1; q, k permuted (B,NH,T,HS)
Tiles entirely above the diagonal exit immediately (~half the work skipped).

python dev/triton/trimat_forward.py
"""

import torch
import triton
import triton.language as tl
from common import check, bench, setup


@triton.jit
def trimat_kernel(out_ptr, q_ptr, k_ptr, T, scale, HS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    bh = tl.program_id(2).to(tl.int64)
    if pid_n * BN > pid_m * BM + BM - 1:
        return  # fully masked tile
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    d = tl.arange(0, HS)
    q = tl.load(q_ptr + bh * T * HS + rm[:, None] * HS + d[None, :])
    k = tl.load(k_ptr + bh * T * HS + rn[:, None] * HS + d[None, :])
    s = tl.dot(q, tl.trans(k), input_precision="ieee") * scale
    mask = rn[None, :] <= rm[:, None]
    tl.store(out_ptr + bh * T * T + rm[:, None] * T + rn[None, :], s, mask=mask)


def trimat_forward(q, k, BM=64, BN=64):
    B, NH, T, HS = q.shape
    out = torch.full((B, NH, T, T), float("-inf"), device=q.device)  # -inf above diagonal for the check
    trimat_kernel[(T // BM, T // BN, B * NH)](out, q, k, T, HS ** -0.5, HS=HS, BM=BM, BN=BN)
    return out


if __name__ == "__main__":
    setup()
    B, NH, T, HS = 8, 12, 1024, 64
    q = torch.randn(B, NH, T, HS, device="cuda")
    k = torch.randn(B, NH, T, HS, device="cuda")
    ref = (q @ k.transpose(-2, -1)) * HS ** -0.5
    ref = ref.masked_fill(torch.ones(T, T, device="cuda", dtype=torch.bool).triu(1), float("-inf"))
    check("preatt", trimat_forward(q, k), ref, atol=1e-4, rtol=1e-5)
    out = torch.empty(B, NH, T, T, device="cuda")
    flops = B * NH * T * T // 2 * HS * 2
    for BM, BN in [(32, 32), (64, 64), (128, 64)]:
        bench(lambda: trimat_kernel[(T // BM, T // BN, B * NH)](out, q, k, T, HS ** -0.5, HS=HS, BM=BM, BN=BN),
              f"triton BM={BM} BN={BN}", flops=flops)
    bench(lambda: q @ k.transpose(-2, -1), "torch full square", flops=flops)
