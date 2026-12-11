"""
Shared helpers for the Triton kernels: correctness check against PyTorch and timing.
Triton counterpart of dev/cuda/common.h (validate_result, benchmark_kernel).
"""

import torch
import triton


def check(name, got, ref, atol=1e-5, rtol=1e-5):
    # same idea as validate_result: |got - ref| <= atol + rtol * |ref|, masked (-inf) entries skipped
    ref = ref.float()
    got = got.float()
    finite = torch.isfinite(ref)
    diff = (got - ref).abs()
    tol = atol + rtol * ref.abs()
    bad = finite & (diff > tol)
    if bad.any():
        idx = bad.nonzero()[0].tolist()
        print(f"Mismatch of {name} at {idx}: ref {ref[tuple(idx)].item():.6f} vs triton {got[tuple(idx)].item():.6f} "
              f"({bad.sum().item()} bad, max diff {diff[finite].max().item():.3e})")
        raise SystemExit(1)
    print(f"{name}: ok (max diff {diff[finite].max().item():.3e})")


def bench(fn, label, bytes_moved=None, flops=None):
    # median ms over repeats, L2 flushed between runs by do_bench
    ms = triton.testing.do_bench(fn)
    line = f"{label:<28} | time {ms:.4f} ms"
    if bytes_moved is not None:
        line += f" | bandwidth {bytes_moved / ms / 1e6:.2f} GB/s"
    if flops is not None:
        line += f" | tflops {flops / ms / 1e9:.2f}"
    print(line)
    return ms


def setup():
    torch.manual_seed(0)
    assert torch.cuda.is_available(), "needs a CUDA GPU"
    # fp32 everywhere, no TF32 shortcuts in the torch reference
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    print(f"device: {torch.cuda.get_device_name()} | torch {torch.__version__} | triton {triton.__version__}")
