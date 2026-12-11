"""
Triton fused softmax + cross-entropy backward (Triton counterpart of dev/cuda/crossentropy_softmax_backward.cu)
dlogits[b,t,v] += (probs[b,t,v] - (v == target)) * dlosses[b,t]

python dev/triton/crossentropy_softmax_backward.py
"""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from common import check, bench, setup


@triton.jit
def crossentropy_softmax_backward_kernel(dlogits_ptr, dlosses_ptr, probs_ptr, targets_ptr, V, BLOCK: tl.constexpr):
    # grid (row, V blocks): every program re-reads the row's target and dloss (2 scalars, cached)
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < V
    tgt = tl.load(targets_ptr + row)
    dl = tl.load(dlosses_ptr + row)
    p = tl.load(probs_ptr + row * V + cols, mask=mask)
    ind = tl.where(cols == tgt, 1.0, 0.0)
    old = tl.load(dlogits_ptr + row * V + cols, mask=mask)
    tl.store(dlogits_ptr + row * V + cols, old + (p - ind) * dl, mask=mask)


def crossentropy_softmax_backward(dlogits, dlosses, probs, targets, BLOCK=1024):
    V = probs.shape[-1]
    N = probs.numel() // V
    crossentropy_softmax_backward_kernel[(N, triton.cdiv(V, BLOCK))](dlogits, dlosses, probs, targets, V, BLOCK=BLOCK)


if __name__ == "__main__":
    setup()
    B, T, V = 4, 1024, 50257
    logits = torch.randn(B, T, V, device="cuda", requires_grad=True)
    targets = torch.randint(0, V, (B, T), device="cuda", dtype=torch.int32)
    loss = F.cross_entropy(logits.view(-1, V), targets.long().view(-1))  # mean -> dlosses = 1/(B*T)
    loss.backward()
    probs = torch.softmax(logits.detach(), dim=-1)
    dlosses = torch.full((B, T), 1.0 / (B * T), device="cuda")
    dlogits = torch.zeros_like(probs)
    crossentropy_softmax_backward(dlogits, dlosses, probs, targets)
    check("dlogits", dlogits, logits.grad, atol=1e-9, rtol=1e-5)
    n_bytes = 3 * B * T * V * 4
    bench(lambda: crossentropy_softmax_backward(dlogits, dlosses, probs, targets), "triton", n_bytes)
