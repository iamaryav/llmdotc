"""
Triton next-token sampler (Triton counterpart of dev/cuda/sampler.cu version 2).

logits (B,Vp), first V columns real; coins (B) uniform [0,1) from the host RNG
token (B): smallest i with coin < cdf(i), cdf = running sum of softmax(logits[:V] / temperature)
(gpt.py generate uses torch.multinomial; a host coin makes the result reproducible and checkable)

program per row:
1. online max + sum over V in chunks of BLOCK
2. walk the chunks again with tl.cumsum, stop at the first chunk where the cdf passes coin * sum

python dev/triton/sampler.py
"""

import torch
import triton
import triton.language as tl
from common import bench, setup


@triton.jit
def sampler_kernel(tokens_ptr, logits_ptr, coins_ptr, V, Vp, inv_t, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    row = logits_ptr + b.to(tl.int64) * Vp
    offs = tl.arange(0, BLOCK)

    # pass 1: running max and sum of exp, rescaled when the max grows
    m = -float("inf")
    s = 0.0
    for c0 in range(0, V, BLOCK):
        x = tl.load(row + c0 + offs, mask=c0 + offs < V, other=-float("inf")) * inv_t
        m_new = tl.maximum(m, tl.max(x, axis=0))
        s = s * tl.exp(m - m_new) + tl.sum(tl.exp(x - m_new), axis=0)
        m = m_new
    target = tl.load(coins_ptr + b) * s

    # pass 2: chunked cdf walk, stops early (on average half the row)
    found = V
    running = 0.0
    c0 = 0
    while (c0 < V) & (found == V):
        idx = c0 + offs
        e = tl.where(idx < V, tl.exp(tl.load(row + idx, mask=idx < V, other=0.0) * inv_t - m), 0.0)
        cdf = running + tl.cumsum(e, axis=0)
        found = tl.min(tl.where((target < cdf) & (idx < V), idx, V), axis=0)  # smallest i past the target
        running += tl.sum(e, axis=0)
        c0 += BLOCK
    tl.store(tokens_ptr + b, tl.where(found == V, V - 1, found))  # rounding left target >= total


def sampler(logits, coins, V, temperature=1.0, BLOCK=2048, num_warps=8):
    B, Vp = logits.shape
    tokens = torch.empty(B, dtype=torch.int32, device=logits.device)
    sampler_kernel[(B,)](tokens, logits, coins, V, Vp, 1.0 / temperature, BLOCK=BLOCK, num_warps=num_warps)
    return tokens


def check_tokens(tokens, logits, coins, V, temperature, tol=1e-5):
    # float64 cdf: the token is right if the coin lands in [cdf(i-1), cdf(i)) within tol
    # (CPU and GPU sum in different orders, so a coin on a boundary may pick either neighbour)
    p = torch.softmax(logits[:, :V].double() / temperature, dim=-1)
    cdf = p.cumsum(dim=-1)
    ref = torch.searchsorted(cdf, coins.double()[:, None], right=True).squeeze(1).clamp(max=V - 1)
    t = tokens.long()
    hi = cdf.gather(1, t[:, None]).squeeze(1)
    lo = hi - p.gather(1, t[:, None]).squeeze(1)
    c = coins.double()
    ok = (lo <= c + tol) & (c < hi + tol)
    if not ok.all():
        i = (~ok).nonzero()[0].item()
        print(f"Mismatch of token at row {i}: ref {ref[i].item()} vs triton {t[i].item()} (coin {c[i].item():.6f})")
        raise SystemExit(1)
    print(f"tokens: ok ({(ref == t).sum().item()}/{len(t)} identical to the float64 reference, all inside their cdf interval)")


if __name__ == "__main__":
    setup()
    B, V, Vp = 64, 50257, 50304
    logits = (torch.rand(B, Vp, device="cuda") * 2 - 1) * 8  # peaky distribution, like real logits
    coins = torch.rand(B, device="cuda").clamp(max=0.999999)
    for temperature in [1.0, 0.7]:
        print(f"\ntemperature {temperature}")
        check_tokens(sampler(logits, coins, V, temperature), logits, coins, V, temperature)
    nbytes = 3 * B * V * 4  # max/sum pass + about half a row in the cdf walk, x2 rounded up
    for BLOCK, nw in [(1024, 4), (2048, 8), (4096, 8)]:
        bench(lambda: sampler(logits, coins, V, 1.0, BLOCK, nw), f"triton BLOCK={BLOCK}", bytes_moved=nbytes)
    bench(lambda: torch.multinomial(torch.softmax(logits[:, :V], dim=-1), 1), "torch softmax + multinomial", bytes_moved=nbytes)
