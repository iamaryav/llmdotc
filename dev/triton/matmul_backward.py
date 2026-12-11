"""
Triton matmul backward (Triton counterpart of dev/cuda/matmul_backward.cu)
dinp    (BT,C)  += dout (BT,OC) @ weight (OC,C)
dweight (OC,C)  += dout^T (OC,BT) @ inp (BT,C)
dbias   (OC)    += column sums of dout
Uses the generic strided matmul from matmul_forward.py (ACCUMULATE epilogue) and the bias reduction
from matmul_backward_bias.py.

python dev/triton/matmul_backward.py
"""

import torch
import torch.nn.functional as F
from common import check, bench, setup
from matmul_forward import matmul
from matmul_backward_bias import matmul_backward_bias


def matmul_backward(dinp, dweight, dbias, dout, inp, weight):
    B, T, C = inp.shape
    OC = weight.shape[0]
    d2 = dout.view(B * T, OC)
    matmul(d2, weight, dinp.view(B * T, C), accumulate=True)
    matmul(d2.t(), inp.view(B * T, C), dweight, accumulate=True)  # transpose = swapped strides
    if dbias is not None:
        matmul_backward_bias(dbias, dout)


if __name__ == "__main__":
    setup()
    B, T, C = 8, 1024, 768
    OC = 4 * C
    inp = torch.randn(B, T, C, device="cuda", requires_grad=True)
    weight = torch.randn(OC, C, device="cuda", requires_grad=True)
    bias = torch.randn(OC, device="cuda", requires_grad=True)
    dout = torch.randn(B, T, OC, device="cuda")
    F.linear(inp, weight, bias).backward(dout)

    dinp = torch.zeros_like(inp)
    dweight = torch.zeros_like(weight)
    dbias = torch.zeros_like(bias)
    matmul_backward(dinp, dweight, dbias, dout, inp.detach(), weight.detach())
    check("dinp", dinp, inp.grad, atol=1e-3, rtol=1e-4)
    check("dweight", dweight, weight.grad, atol=5e-3, rtol=1e-4)
    check("dbias", dbias, bias.grad, atol=5e-3, rtol=1e-4)
    flops = 2 * 2 * B * T * C * OC
    bench(lambda: matmul_backward(dinp, dweight, dbias, dout, inp.detach(), weight.detach()), "triton", flops=flops)
    a, w = inp.detach(), weight.detach()
    bench(lambda: (dout.view(-1, OC) @ w, dout.view(-1, OC).t() @ a.view(-1, C), dout.sum((0, 1))), "torch (cuBLAS)", flops=flops)
