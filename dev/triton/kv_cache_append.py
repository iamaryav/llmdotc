"""
Triton KV cache append (Triton counterpart of dev/cuda/kv_cache_append.cu).

qkv (B,Tn,(NH + 2*NKV)*HS) packed [q | k | v] for Tn new tokens, RoPE + QK-norm already applied
k_cache, v_cache (B,NKV,W,HS) ring buffers: position p lives in slot p % W
pos (B) absolute position of each sequence's first new token
only the last W new tokens are written when Tn > W

program per (block of BT tokens, b*NKV): (BT, HS) tiles of k and v scattered to their slots

python dev/triton/kv_cache_append.py
"""

import torch
import triton
import triton.language as tl
from common import check, bench, setup


@triton.jit
def kv_cache_append_kernel(k_cache_ptr, v_cache_ptr, qkv_ptr, pos_ptr, Tn, NH, NKV, W,
                           HS: tl.constexpr, BT: tl.constexpr):
    pid_t = tl.program_id(0)
    bkv = tl.program_id(1)
    b = bkv // NKV
    kvh = bkv % NKV
    ROW = (NH + 2 * NKV) * HS
    t = pid_t * BT + tl.arange(0, BT)
    d = tl.arange(0, HS)
    mask = ((t < Tn) & (t >= Tn - W))[:, None]  # tokens overwritten later in this chunk are skipped
    src = qkv_ptr + (b.to(tl.int64) * Tn + t[:, None]) * ROW + d[None, :]
    k = tl.load(src + (NH + kvh) * HS, mask=mask)
    v = tl.load(src + (NH + NKV + kvh) * HS, mask=mask)
    slot = (tl.load(pos_ptr + b) + t) % W
    dst = (bkv.to(tl.int64) * W + slot[:, None]) * HS + d[None, :]
    tl.store(k_cache_ptr + dst, k, mask=mask)
    tl.store(v_cache_ptr + dst, v, mask=mask)


def kv_cache_append(k_cache, v_cache, qkv, pos, NH, NKV, BT=16, num_warps=4):
    B, Tn, _ = qkv.shape
    W, HS = k_cache.shape[2], k_cache.shape[3]
    kv_cache_append_kernel[(triton.cdiv(Tn, BT), B * NKV)](k_cache, v_cache, qkv, pos, Tn, NH, NKV, W,
                                                           HS=HS, BT=BT, num_warps=num_warps)


def reference(k_cache, v_cache, qkv, pos, NH, NKV):
    # same as gpt.py's cat + keep-last-W, written into the ring buffer
    B, Tn, _ = qkv.shape
    W, HS = k_cache.shape[2], k_cache.shape[3]
    _, k, v = qkv.split([NH * HS, NKV * HS, NKV * HS], dim=-1)
    k = k.view(B, Tn, NKV, HS).transpose(1, 2)
    v = v.view(B, Tn, NKV, HS).transpose(1, 2)
    keep = min(Tn, W)
    for b in range(B):
        slots = (int(pos[b]) + torch.arange(Tn - keep, Tn, device=qkv.device)) % W
        k_cache[b, :, slots] = k[b, :, -keep:]
        v_cache[b, :, slots] = v[b, :, -keep:]


if __name__ == "__main__":
    setup()
    B, NH, NKV, HS, W = 4, 12, 2, 64, 512
    pos = torch.tensor([0, 300, 700, 1000], device="cuda", dtype=torch.int32)
    k_old = torch.randn(B, NKV, W, HS, device="cuda")
    v_old = torch.randn(B, NKV, W, HS, device="cuda")
    for Tn in [1, 256, 1024]:  # decode, prefill chunk, chunk longer than the window
        print(f"\nTn={Tn}")
        qkv = torch.randn(B, Tn, (NH + 2 * NKV) * HS, device="cuda")
        k_ref, v_ref = k_old.clone(), v_old.clone()
        reference(k_ref, v_ref, qkv, pos.cpu(), NH, NKV)
        k_cache, v_cache = k_old.clone(), v_old.clone()
        kv_cache_append(k_cache, v_cache, qkv, pos, NH, NKV)
        check("k_cache", k_cache, k_ref, atol=0, rtol=0)  # pure copy, must be exact
        check("v_cache", v_cache, v_ref, atol=0, rtol=0)
        nbytes = 2 * 2 * B * min(Tn, W) * NKV * HS * 4
        for BT in [1, 16, 64]:
            bench(lambda: kv_cache_append(k_cache, v_cache, qkv, pos, NH, NKV, BT), f"triton BT={BT}", bytes_moved=nbytes)
