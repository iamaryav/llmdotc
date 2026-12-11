"""
Triton AdamW step (Triton counterpart of dev/cuda/adamw.cu), matches torch.optim.AdamW:
m = b1 m + (1-b1) g, v = b2 v + (1-b2) g^2
p -= lr * (m_hat / (sqrt(v_hat) + eps) + wd * p), m_hat = m / (1-b1^t), v_hat = v / (1-b2^t)

python dev/triton/adamw.py
"""

import torch
import triton
import triton.language as tl
from common import check, bench, setup


@triton.jit
def adamw_kernel(p_ptr, g_ptr, m_ptr, v_ptr, n, lr, beta1, beta2, bc1, bc2, eps, wd, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    p = tl.load(p_ptr + offs, mask=mask)
    g = tl.load(g_ptr + offs, mask=mask)
    m = tl.load(m_ptr + offs, mask=mask)
    v = tl.load(v_ptr + offs, mask=mask)
    m = beta1 * m + (1.0 - beta1) * g
    v = beta2 * v + (1.0 - beta2) * g * g
    m_hat = m / bc1
    v_hat = v / bc2
    p = p - lr * (m_hat / (tl.sqrt(v_hat) + eps) + wd * p)
    tl.store(p_ptr + offs, p, mask=mask)
    tl.store(m_ptr + offs, m, mask=mask)
    tl.store(v_ptr + offs, v, mask=mask)


def adamw_step_(p, g, m, v, t, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, wd=0.0, BLOCK=1024):
    # t is the 1-based step; bias corrections computed on host, same as llm.c
    n = p.numel()
    adamw_kernel[(triton.cdiv(n, BLOCK),)](p, g, m, v, n, lr, beta1, beta2,
                                           1.0 - beta1 ** t, 1.0 - beta2 ** t, eps, wd, BLOCK=BLOCK)


if __name__ == "__main__":
    setup()
    n = 1 << 24
    lr, betas, eps, wd = 1e-3, (0.9, 0.95), 1e-8, 0.1
    p_ref = torch.randn(n, device="cuda", requires_grad=True)
    opt = torch.optim.AdamW([p_ref], lr=lr, betas=betas, eps=eps, weight_decay=wd)
    p = p_ref.detach().clone()
    m = torch.zeros(n, device="cuda")
    v = torch.zeros(n, device="cuda")
    for t in range(1, 4):  # a few steps so the bias corrections change
        g = torch.randn(n, device="cuda")
        p_ref.grad = g.clone()
        opt.step()
        adamw_step_(p, g, m, v, t, lr, betas[0], betas[1], eps, wd)
    check("params", p, p_ref.detach(), atol=1e-6, rtol=1e-5)
    check("m", m, opt.state[p_ref]["exp_avg"], atol=1e-7, rtol=1e-5)
    check("v", v, opt.state[p_ref]["exp_avg_sq"], atol=1e-7, rtol=1e-5)
    n_bytes = 7 * n * 4  # read p, g, m, v; write p, m, v
    bench(lambda: adamw_step_(p, g, m, v, 4, lr, betas[0], betas[1], eps, wd), "triton", n_bytes)
