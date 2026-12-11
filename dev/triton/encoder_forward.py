"""
Triton token embedding forward (Triton counterpart of dev/cuda/encoder_forward.cu)
out[b,t,:] = wte[idx[b,t], :] (+ wpe[t, :] if given). gpt.py has no position table (RoPE instead),
so the model path passes wpe=None; llm.c's GPT-2 path passes wpe.

python dev/triton/encoder_forward.py
"""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from common import check, bench, setup


@triton.jit
def encoder_forward_kernel(out_ptr, idx_ptr, wte_ptr, wpe_ptr, T, C, HAS_WPE: tl.constexpr, BLOCK: tl.constexpr):
    # program per (b*t, C block); gather one embedding row
    bt = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < C
    tok = tl.load(idx_ptr + bt).to(tl.int64)  # int64: V*C can exceed 2^31
    x = tl.load(wte_ptr + tok * C + cols, mask=mask)
    if HAS_WPE:
        x += tl.load(wpe_ptr + (bt % T) * C + cols, mask=mask)
    tl.store(out_ptr + bt * C + cols, x, mask=mask)


def encoder_forward(idx, wte, wpe=None, BLOCK=1024):
    B, T = idx.shape
    C = wte.shape[1]
    out = torch.empty(B, T, C, device=wte.device, dtype=wte.dtype)
    has_wpe = wpe is not None
    encoder_forward_kernel[(B * T, triton.cdiv(C, BLOCK))](out, idx, wte, wpe if has_wpe else wte, T, C,
                                                          HAS_WPE=has_wpe, BLOCK=BLOCK)
    return out


if __name__ == "__main__":
    setup()
    B, T, C, V = 8, 1024, 768, 50304
    idx = torch.randint(0, V, (B, T), device="cuda", dtype=torch.int32)
    wte = torch.randn(V, C, device="cuda")
    wpe = torch.randn(T, C, device="cuda")
    check("out (wte only)", encoder_forward(idx, wte), F.embedding(idx.long(), wte), atol=0, rtol=0)
    check("out (wte + wpe)", encoder_forward(idx, wte, wpe), F.embedding(idx.long(), wte) + wpe, atol=0, rtol=0)
    n_bytes = 2 * B * T * C * 4
    bench(lambda: encoder_forward(idx, wte), "triton wte", n_bytes)
    bench(lambda: encoder_forward(idx, wte, wpe), "triton wte + wpe", 3 * B * T * C * 4)
    bench(lambda: F.embedding(idx.long(), wte), "torch wte", n_bytes)
