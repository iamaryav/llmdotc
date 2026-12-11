"""
Triton global gradient norm squared (Triton counterpart of dev/cuda/global_norm.cu)
sum_i g[i]^2 over all parameters; sqrt and the clip scale come after.

version 1: per-program partial sums + atomic add into one float (order nondeterministic)
version 2: deterministic: per-program partials to scratch, second program sums them in fixed order

python dev/triton/global_norm.py
"""

import torch
import triton
import triton.language as tl
from common import check, bench, setup


@triton.jit
def norm_kernel1(out_ptr, g_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    g = tl.load(g_ptr + offs, mask=offs < n, other=0.0)
    tl.atomic_add(out_ptr, tl.sum(g * g, axis=0))


@triton.jit
def norm_partial_kernel(partial_ptr, g_ptr, n, CHUNK, BLOCK: tl.constexpr):
    # program per CHUNK elements, looped in BLOCK steps (fewer, fatter programs -> few partials)
    pid = tl.program_id(0).to(tl.int64)
    acc = tl.zeros([BLOCK], tl.float32)
    for start in range(0, CHUNK, BLOCK):
        offs = pid * CHUNK + start + tl.arange(0, BLOCK)
        g = tl.load(g_ptr + offs, mask=offs < n, other=0.0)
        acc += g * g
    tl.store(partial_ptr + pid, tl.sum(acc, axis=0))


@triton.jit
def sum_partials_kernel(out_ptr, partial_ptr, P, BLOCK: tl.constexpr):
    acc = tl.zeros([BLOCK], tl.float32)
    for start in range(0, P, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        acc += tl.load(partial_ptr + offs, mask=offs < P, other=0.0)
    tl.store(out_ptr, tl.sum(acc, axis=0))


def global_norm_squared(g, version=2, BLOCK=4096, CHUNK=1 << 18):
    n = g.numel()
    out = torch.zeros(1, device=g.device)
    if version == 1:
        norm_kernel1[(triton.cdiv(n, BLOCK),)](out, g, n, BLOCK=BLOCK)
    else:
        P = triton.cdiv(n, CHUNK)
        partial = torch.empty(P, device=g.device)
        norm_partial_kernel[(P,)](partial, g, n, CHUNK, BLOCK=BLOCK)
        sum_partials_kernel[(1,)](out, partial, P, BLOCK=1024)
    return out


if __name__ == "__main__":
    setup()
    n = 124475904 + 3  # ~GPT-2 124M params, odd size to test masking
    g = torch.rand(n, device="cuda") * 2 - 1
    ref = (g.double() ** 2).sum().float()
    for v in [1, 2]:
        check(f"norm^2 version {v}", global_norm_squared(g, v), ref.view(1), atol=0, rtol=1e-5)
    n_bytes = n * 4
    bench(lambda: global_norm_squared(g, 1), "triton v1 atomics", n_bytes)
    bench(lambda: global_norm_squared(g, 2), "triton v2 deterministic", n_bytes)
    bench(lambda: torch.linalg.vector_norm(g), "torch vector_norm", n_bytes)
