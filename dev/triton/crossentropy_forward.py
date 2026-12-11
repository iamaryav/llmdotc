"""
Triton cross-entropy forward from probabilities (Triton counterpart of dev/cuda/crossentropy_forward.cu)
losses[b,t] = -log(probs[b,t,targets[b,t]])

python dev/triton/crossentropy_forward.py
"""

import torch
import triton
import triton.language as tl
from common import check, bench, setup


@triton.jit
def crossentropy_forward_kernel(losses_ptr, probs_ptr, targets_ptr, N, V, BLOCK: tl.constexpr):
    # BLOCK rows per program, one gathered load per row
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = rows < N
    tgt = tl.load(targets_ptr + rows, mask=mask, other=0).to(tl.int64)
    p = tl.load(probs_ptr + rows.to(tl.int64) * V + tgt, mask=mask, other=1.0)
    tl.store(losses_ptr + rows, -tl.log(p), mask=mask)


def crossentropy_forward(probs, targets, BLOCK=256):
    V = probs.shape[-1]
    N = probs.numel() // V
    losses = torch.empty(targets.shape, device=probs.device)
    crossentropy_forward_kernel[(triton.cdiv(N, BLOCK),)](losses, probs, targets, N, V, BLOCK=BLOCK)
    return losses


if __name__ == "__main__":
    setup()
    B, T, V = 8, 1024, 50257
    probs = torch.softmax(torch.randn(B, T, V, device="cuda"), dim=-1)
    targets = torch.randint(0, V, (B, T), device="cuda", dtype=torch.int32)
    ref = -torch.log(probs.gather(-1, targets.long().unsqueeze(-1)).squeeze(-1))
    check("losses", crossentropy_forward(probs, targets), ref, atol=1e-6, rtol=1e-6)
    bench(lambda: crossentropy_forward(probs, targets), "triton")
