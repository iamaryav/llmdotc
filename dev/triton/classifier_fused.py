"""
Triton fused classifier (Triton counterpart of dev/cuda/classifier_fused.cu)
One kernel: softmax + cross-entropy loss + backward, in place: logits (N,Vp) become dlogits.
losses = logsumexp(logits[:V]) - logits[target], dlogits = (softmax - onehot) * dloss, padded [V,Vp) -> 0
The (N,V) probs tensor is never materialized.

python dev/triton/classifier_fused.py
"""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from common import check, bench, setup


@triton.jit
def classifier_fused_kernel(logits_ptr, losses_ptr, targets_ptr, dloss, V, Vp, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    base = logits_ptr + row * Vp
    # pass 1: online max/sum per lane over the real vocab
    m = tl.full([BLOCK], -float("inf"), tl.float32)
    s = tl.zeros([BLOCK], tl.float32)
    for start in range(0, V, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        x = tl.load(base + cols, mask=cols < V, other=-float("inf"))
        m_new = tl.maximum(m, x)
        s = s * tl.exp(m - m_new) + tl.exp(x - m_new)
        m = tl.where(m_new == -float("inf"), m, m_new)
    m_row = tl.max(m, axis=0)
    s_row = tl.sum(s * tl.exp(m - m_row), axis=0)
    tgt = tl.load(targets_ptr + row)
    # loss before the target logit is overwritten
    tl.store(losses_ptr + row, tl.log(s_row) + m_row - tl.load(base + tgt))
    # pass 2: overwrite with gradients, padded columns zeroed
    for start in range(0, Vp, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        x = tl.load(base + cols, mask=cols < Vp, other=0.0)
        p = tl.exp(x - m_row) / s_row
        d = (p - tl.where(cols == tgt, 1.0, 0.0)) * dloss
        tl.store(base + cols, tl.where(cols < V, d, 0.0), mask=cols < Vp)


def classifier_fused_(logits, targets, V, BLOCK=1024):
    # in place on logits (B,T,Vp); returns per-token losses, mean-loss gradient
    Vp = logits.shape[-1]
    N = logits.numel() // Vp
    losses = torch.empty(targets.shape, device=logits.device)
    classifier_fused_kernel[(N,)](logits, losses, targets, 1.0 / N, V, Vp, BLOCK=BLOCK)
    return losses


if __name__ == "__main__":
    setup()
    B, T, V, Vp = 4, 512, 50257, 50304
    logits = torch.randn(B, T, Vp, device="cuda") * 4
    targets = torch.randint(0, V, (B, T), device="cuda", dtype=torch.int32)
    ref_logits = logits[..., :V].clone().requires_grad_(True)
    ref_losses = F.cross_entropy(ref_logits.reshape(-1, V), targets.long().view(-1), reduction="none").view(B, T)
    ref_losses.mean().backward()
    ref_dlogits = torch.zeros_like(logits)
    ref_dlogits[..., :V] = ref_logits.grad

    work = logits.clone()
    losses = classifier_fused_(work, targets, V)
    check("losses", losses, ref_losses, atol=1e-4, rtol=1e-5)
    check("dlogits", work, ref_dlogits, atol=1e-9, rtol=1e-4)
    n_bytes = 2 * B * T * Vp * 4  # ideal: read logits once, write grads once
    for BLOCK in [512, 1024, 2048, 4096]:
        bench(lambda: classifier_fused_(work, targets, V, BLOCK), f"triton BLOCK={BLOCK}", n_bytes)
