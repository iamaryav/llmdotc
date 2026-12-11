"""
Triton layernorm backward (Triton counterpart of dev/cuda/layernorm_backward.cu)
dinp += rstd * (dnorm - mean(dnorm) - norm * mean(dnorm * norm)), dnorm = weight * dout
dweight += sum over rows of norm * dout, dbias += sum over rows of dout

Deterministic, like CUDA version 4: each program handles ROWS consecutive rows, keeps dweight/dbias
partials in registers, writes them to scratch; a second kernel sums the partials column-wise.

python dev/triton/layernorm_backward.py
"""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from common import check, bench, setup


@triton.jit
def layernorm_backward_kernel(dinp_ptr, partial_ptr, dout_ptr, inp_ptr, w_ptr, mean_ptr, rstd_ptr,
                              N, C, ROWS: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < C
    w = tl.load(w_ptr + cols, mask=mask, other=0.0)
    dw_acc = tl.zeros([BLOCK], tl.float32)
    db_acc = tl.zeros([BLOCK], tl.float32)
    for r in range(ROWS):
        row = (pid * ROWS + r).to(tl.int64)
        if row < N:
            x = tl.load(inp_ptr + row * C + cols, mask=mask, other=0.0)
            dy = tl.load(dout_ptr + row * C + cols, mask=mask, other=0.0)
            mean = tl.load(mean_ptr + row)
            rstd = tl.load(rstd_ptr + row)
            norm = (x - mean) * rstd
            dnorm = w * dy
            dnorm_mean = tl.sum(dnorm, axis=0) / C
            dnorm_norm_mean = tl.sum(dnorm * norm, axis=0) / C
            dx = (dnorm - dnorm_mean - norm * dnorm_norm_mean) * rstd
            old = tl.load(dinp_ptr + row * C + cols, mask=mask)
            tl.store(dinp_ptr + row * C + cols, old + dx, mask=mask)
            dw_acc += norm * dy
            db_acc += dy
    # partial layout [program][2][C]: dweight then dbias
    tl.store(partial_ptr + pid * 2 * C + cols, dw_acc, mask=mask)
    tl.store(partial_ptr + pid * 2 * C + C + cols, db_acc, mask=mask)


@triton.jit
def reduce_partials_kernel(dw_ptr, db_ptr, partial_ptr, P, C, BLOCK: tl.constexpr):
    # program per BLOCK channels, fixed summation order over P partials
    cols = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < C
    dw = tl.zeros([BLOCK], tl.float32)
    db = tl.zeros([BLOCK], tl.float32)
    for p in range(P):
        dw += tl.load(partial_ptr + p * 2 * C + cols, mask=mask)
        db += tl.load(partial_ptr + p * 2 * C + C + cols, mask=mask)
    tl.store(dw_ptr + cols, tl.load(dw_ptr + cols, mask=mask) + dw, mask=mask)
    tl.store(db_ptr + cols, tl.load(db_ptr + cols, mask=mask) + db, mask=mask)


def layernorm_backward(dinp, dweight, dbias, dout, inp, weight, mean, rstd, ROWS=32):
    C = inp.shape[-1]
    N = inp.numel() // C
    P = triton.cdiv(N, ROWS)
    partial = torch.empty(P, 2, C, device=inp.device)
    layernorm_backward_kernel[(P,)](dinp, partial, dout, inp, weight, mean, rstd, N, C,
                                    ROWS=ROWS, BLOCK=triton.next_power_of_2(C))
    reduce_partials_kernel[(triton.cdiv(C, 128),)](dweight, dbias, partial, P, C, BLOCK=128)


if __name__ == "__main__":
    setup()
    B, T, C = 8, 1024, 768
    x = torch.randn(B, T, C, device="cuda", requires_grad=True)
    w = torch.randn(C, device="cuda", requires_grad=True)
    b = torch.randn(C, device="cuda", requires_grad=True)
    dout = torch.randn(B, T, C, device="cuda")
    F.layer_norm(x, (C,), w, b, 1e-5).backward(dout)
    mean = x.detach().mean(-1).reshape(-1)
    rstd = torch.rsqrt(x.detach().var(-1, unbiased=False) + 1e-5).reshape(-1)

    dinp = torch.zeros_like(x)
    dweight = torch.zeros(C, device="cuda")
    dbias = torch.zeros(C, device="cuda")
    layernorm_backward(dinp, dweight, dbias, dout, x.detach(), w.detach(), mean, rstd)
    check("dinp", dinp, x.grad, atol=1e-4, rtol=1e-4)
    check("dweight", dweight, w.grad, atol=5e-3, rtol=1e-4)  # sums over 8192 rows
    check("dbias", dbias, b.grad, atol=5e-3, rtol=1e-4)
    n_bytes = 4 * B * T * C * 4
    for ROWS in [8, 32, 128]:
        bench(lambda: layernorm_backward(dinp, dweight, dbias, dout, x.detach(), w.detach(), mean, rstd, ROWS),
              f"triton ROWS={ROWS}", n_bytes)
