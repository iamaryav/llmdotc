"""
GPT training with Triton kernels: same structure as llmc/gpt.cu, architecture from llmc/gpt.py.
No autograd: forward and backward are explicit calls into the kernels in dev/triton/ (layernorm, matmul,
RoPE, QK-norm, GQA sliding-window flash attention, ReLU-GLU, fused classifier, global norm, AdamW).
Params / grads / AdamW state are single flat buffers in the gpt.cu layout, so checkpoints are interchangeable.
torch is only used to allocate tensors, load data and do tiny host-side glue.

python llmc/train_gpt_triton.py --model d6 --batch_size 4 --sequence_length 512 --num_iterations 100
python llmc/train_gpt_triton.py --test      # compare logits / loss / grads / AdamW steps with gpt.py
"""

import argparse
import glob
import math
import os
import sys
import time

import numpy as np
import torch
import triton
import triton.language as tl

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "dev", "triton"))

from gpt import GPT, GPTConfig, DistributedDataLoader  # noqa: E402
from encoder_forward import encoder_forward  # noqa: E402
from encoder_backward import encoder_backward2  # noqa: E402
from layernorm_forward import layernorm_forward  # noqa: E402
from layernorm_backward import layernorm_backward  # noqa: E402
from fused_residual_forward import fused_residual_forward  # noqa: E402
from residual_forward import residual_forward  # noqa: E402
from matmul_forward import matmul, matmul_forward  # noqa: E402
from rope_forward import rope_forward_  # noqa: E402
from rope_backward import rope_backward_  # noqa: E402
from rmsnorm_forward import rmsnorm_forward, RMS_EPS  # noqa: E402
from rmsnorm_backward import rmsnorm_backward  # noqa: E402
from gqa_attention_forward import gqa_attention_forward  # noqa: E402
from gqa_attention_backward import gqa_attention_backward  # noqa: E402
from relu_glu_forward import relu_glu_forward  # noqa: E402
from relu_glu_backward import relu_glu_backward  # noqa: E402
from classifier_fused import classifier_fused_kernel  # noqa: E402
from global_norm import global_norm_squared  # noqa: E402
from adamw import adamw_step_  # noqa: E402

MODEL_MAGIC = 20261212  # same checkpoint format as gpt.cu
STATE_MAGIC = MODEL_MAGIC + 1
PARAM_NAMES = ["wte", "ln1w", "ln1b", "qkvw", "attprojw", "ln2w", "ln2b", "fcw", "fcprojw", "lm_head"]


# ----------------------------------------------------------------------------
# QK-norm: param-free RMSNorm per q/k head of packed qkv (B,T,(NH+2NKV)*HS), v heads untouched

@triton.jit
def qknorm_forward_kernel(out_ptr, rstd_ptr, inp_ptr, HEADS, NORM_HEADS, eps,
                          HEADS_P2: tl.constexpr, HS: tl.constexpr):
    # program per token row: all heads as one (HEADS_P2, HS) tile
    bt = tl.program_id(0).to(tl.int64)
    h = tl.arange(0, HEADS_P2)
    d = tl.arange(0, HS)
    offs = bt * HEADS * HS + h[:, None] * HS + d[None, :]
    mask = h[:, None] < HEADS
    x = tl.load(inp_ptr + offs, mask=mask, other=0.0)
    rstd = 1.0 / tl.sqrt(tl.sum(x * x, axis=1) / HS + eps)
    is_norm = h < NORM_HEADS
    y = tl.where(is_norm[:, None], x * rstd[:, None], x)  # v heads copied through
    tl.store(out_ptr + offs, y, mask=mask)
    tl.store(rstd_ptr + bt * NORM_HEADS + h, rstd, mask=is_norm)


@triton.jit
def qknorm_backward_kernel(dqkv_ptr, inp_ptr, rstd_ptr, HEADS, NORM_HEADS,
                           HEADS_P2: tl.constexpr, HS: tl.constexpr):
    # in place on the q/k heads: dx = r * (dy - x * r^2 * mean(dy * x))
    bt = tl.program_id(0).to(tl.int64)
    h = tl.arange(0, HEADS_P2)
    d = tl.arange(0, HS)
    offs = bt * HEADS * HS + h[:, None] * HS + d[None, :]
    mask = h[:, None] < NORM_HEADS
    x = tl.load(inp_ptr + offs, mask=mask, other=0.0)
    dy = tl.load(dqkv_ptr + offs, mask=mask, other=0.0)
    r = tl.load(rstd_ptr + bt * NORM_HEADS + h, mask=h < NORM_HEADS, other=0.0)
    k = r * r * tl.sum(dy * x, axis=1) / HS
    tl.store(dqkv_ptr + offs, r[:, None] * (dy - x * k[:, None]), mask=mask)


def qknorm_forward(qkv, NH, NKV, HS):
    B, T, _ = qkv.shape
    H = NH + 2 * NKV
    out = torch.empty_like(qkv)
    rstd = torch.empty(B * T, NH + NKV, device=qkv.device)
    qknorm_forward_kernel[(B * T,)](out, rstd, qkv, H, NH + NKV, RMS_EPS, HEADS_P2=triton.next_power_of_2(H), HS=HS)
    return out, rstd


def qknorm_backward_(dqkv, inp, rstd, NH, NKV, HS):
    B, T, _ = dqkv.shape
    H = NH + 2 * NKV
    qknorm_backward_kernel[(B * T,)](dqkv, inp, rstd, H, NH + NKV, HEADS_P2=triton.next_power_of_2(NH + NKV), HS=HS)


# ----------------------------------------------------------------------------
# model

class TritonGPT:
    def __init__(self, config, device="cuda"):
        c = config
        assert c.hidden_size % c.num_attention_heads == 0 and c.num_attention_heads % c.num_kv_heads == 0
        self.config = c
        self.device = device
        self.L, self.C, self.NH, self.NKV = c.num_hidden_layers, c.hidden_size, c.num_attention_heads, c.num_kv_heads
        self.HS = self.C // self.NH
        self.I = c.intermediate_size
        self.W = c.sliding_window
        self.V = c.vocab_size
        self.Vp = ((c.vocab_size + 127) // 128) * 128  # padded like llm.c; pad rows stay zero
        self.QKV = (self.NH + 2 * self.NKV) * self.HS
        L, C, I, Vp, QKV = self.L, self.C, self.I, self.Vp, self.QKV
        self.shapes = [(Vp, C), (L, C), (L, C), (L, QKV, C), (L, C, self.NH * self.HS),
                       (L, C), (L, C), (L, 2 * I, C), (L, C, I), (Vp, C)]
        self.decay = [True, False, False, True, True, False, False, True, True, True]  # gpt.py: dim >= 2
        self.sizes = [math.prod(s) for s in self.shapes]
        self.num_parameters = sum(self.sizes)
        self.params_memory = torch.zeros(self.num_parameters, device=device)
        self.grads_memory = torch.zeros(self.num_parameters, device=device)
        self.m_memory = None
        self.v_memory = None
        self.params = self._views(self.params_memory)
        self.grads = self._views(self.grads_memory)
        # RoPE tables (max_seq_len, HS/2), same fp32 math as gpt.py
        cos, sin = GPT._precompute_rotary_embeddings(None, c.max_seq_len, self.HS, device=device)
        self.rope_cos = cos[0, 0].contiguous()
        self.rope_sin = sin[0, 0].contiguous()
        self.acts = None

    def _views(self, flat):
        out, off = {}, 0
        for name, shape, n in zip(PARAM_NAMES, self.shapes, self.sizes):
            out[name] = flat[off:off + n].view(shape)
            off += n
        return out

    # --- init / io

    def init_random(self, seed=42):
        # gpt.py init: N(0, 0.02), down_proj N(0, 0.02/sqrt(2L)), LayerNorm w=1 b=0
        g = torch.Generator(device=self.device).manual_seed(seed)
        p = self.params
        for name in ["wte", "qkvw", "attprojw", "fcw", "lm_head"]:
            p[name].normal_(0.0, 0.02, generator=g)
        p["fcprojw"].normal_(0.0, 0.02 / math.sqrt(2 * self.L), generator=g)
        p["ln1w"].fill_(1.0); p["ln2w"].fill_(1.0)
        p["ln1b"].zero_(); p["ln2b"].zero_()
        p["wte"][self.V:].zero_(); p["lm_head"][self.V:].zero_()

    @torch.no_grad()
    def load_from_torch(self, model):
        # copy a gpt.py GPT: fuse q/k/v and gate/up along the output dim (gpt.cu layout)
        p, Ls, V = self.params, model.layers, self.V
        p["wte"][:V].copy_(model.embed_tokens.weight)
        p["lm_head"][:V].copy_(model.lm_head.weight)
        for l, layer in enumerate(Ls):
            a, f = layer.self_attn, layer.ffn
            p["ln1w"][l].copy_(layer.input_layernorm.weight); p["ln1b"][l].copy_(layer.input_layernorm.bias)
            p["qkvw"][l].copy_(torch.cat([a.q_proj.weight, a.k_proj.weight, a.v_proj.weight]))
            p["attprojw"][l].copy_(a.out_proj.weight)
            p["ln2w"][l].copy_(layer.post_attention_norm.weight); p["ln2b"][l].copy_(layer.post_attention_norm.bias)
            p["fcw"][l].copy_(torch.cat([f.gate_proj.weight, f.up_proj.weight]))
            p["fcprojw"][l].copy_(f.down_proj.weight)

    def save(self, path):
        c = self.config
        header = np.zeros(256, dtype=np.int32)
        header[:11] = [MODEL_MAGIC, 1, c.max_seq_len, self.V, self.L, self.NH, self.NKV, self.C, self.I, self.W, self.Vp]
        with open(path, "wb") as f:
            f.write(header.tobytes())
            f.write(self.params_memory.cpu().numpy().tobytes())

    @staticmethod
    def from_checkpoint(path, device="cuda"):
        with open(path, "rb") as f:
            header = np.frombuffer(f.read(256 * 4), dtype=np.int32)
            assert header[0] == MODEL_MAGIC and header[1] == 1, f"bad model file {path}"
            cfg = GPTConfig(max_seq_len=int(header[2]), vocab_size=int(header[3]), num_hidden_layers=int(header[4]),
                            num_attention_heads=int(header[5]), num_kv_heads=int(header[6]), hidden_size=int(header[7]),
                            intermediate_size=int(header[8]), sliding_window=int(header[9]), dropout=0.0)
            model = TritonGPT(cfg, device)
            assert int(header[10]) == model.Vp
            data = np.frombuffer(f.read(), dtype=np.float32)
        model.params_memory.copy_(torch.from_numpy(data.copy()))
        return model

    def save_state(self, path, step, loader):
        header = np.zeros(256, dtype=np.int32)
        header[:3] = [STATE_MAGIC, step, loader.current_shard]
        with open(path, "wb") as f:
            f.write(header.tobytes())
            f.write(np.array([loader.current_position], dtype=np.uint64).tobytes())
            f.write(self.m_memory.cpu().numpy().tobytes())
            f.write(self.v_memory.cpu().numpy().tobytes())

    def load_state(self, path, loader):
        n = self.num_parameters
        with open(path, "rb") as f:
            header = np.frombuffer(f.read(256 * 4), dtype=np.int32)
            assert header[0] == STATE_MAGIC, f"bad state file {path}"
            pos = int(np.frombuffer(f.read(8), dtype=np.uint64)[0])
            mv = np.frombuffer(f.read(), dtype=np.float32)
        self.m_memory = torch.from_numpy(mv[:n].copy()).to(self.device)
        self.v_memory = torch.from_numpy(mv[n:].copy()).to(self.device)
        if loader.current_shard != int(header[2]):
            loader.current_shard = int(header[2])
            loader.tokens = __import__("gpt")._load_data_shard(loader.files[loader.current_shard])
        loader.current_position = pos
        return int(header[1])

    # --- forward / backward

    def forward(self, idx, targets=None, grad_scale=1.0):
        """logits (B,T,Vp) without targets; with targets returns the mean loss and leaves dlogits in place"""
        p = self.params
        B, T = idx.shape
        assert T <= self.config.max_seq_len
        C, NH, NKV, HS, W, L = self.C, self.NH, self.NKV, self.HS, self.W, self.L
        cos, sin = self.rope_cos[:T], self.rope_sin[:T]
        idx = idx.to(self.device)
        acts = {"idx": idx, "B": B, "T": T, "layers": []}

        x = encoder_forward(idx, p["wte"])
        ln1, ln1_mean, ln1_rstd = layernorm_forward(x, p["ln1w"][0], p["ln1b"][0])
        for l in range(L):
            a = {"x": x, "ln1": ln1, "ln1_mean": ln1_mean, "ln1_rstd": ln1_rstd}
            # attention: x + out_proj(attn(qknorm(rope(ln1(x) Wqkv))))
            qkv_rope = rope_forward_(matmul_forward(ln1, p["qkvw"][l]), cos, sin, NH, NKV, HS)
            qkv, qk_rstd = qknorm_forward(qkv_rope, NH, NKV, HS)
            atty, lse = gqa_attention_forward(qkv, NH, NKV, HS, W)
            attproj = matmul_forward(atty, p["attprojw"][l])
            res2, ln2, ln2_mean, ln2_rstd = fused_residual_forward(x, attproj, p["ln2w"][l], p["ln2b"][l])
            # MLP: x + down(relu(gate) * up)
            fch = matmul_forward(ln2, p["fcw"][l])
            fch_act = relu_glu_forward(fch)
            mlp = matmul_forward(fch_act, p["fcprojw"][l])
            if l < L - 1:  # residual add fused with the next layer's ln1
                x, ln1, ln1_mean, ln1_rstd = fused_residual_forward(res2, mlp, p["ln1w"][l + 1], p["ln1b"][l + 1])
            else:
                x = residual_forward(res2, mlp)
            a.update(qkv_rope=qkv_rope, qkv=qkv, qk_rstd=qk_rstd, atty=atty, lse=lse, res2=res2, ln2=ln2,
                     ln2_mean=ln2_mean, ln2_rstd=ln2_rstd, fch=fch, fch_act=fch_act)
            acts["layers"].append(a)

        lnf, lnf_rstd = rmsnorm_forward(x)
        logits = matmul_forward(lnf, p["lm_head"])
        acts.update(xf=x, lnf=lnf, lnf_rstd=lnf_rstd, logits=logits)
        self.acts = acts
        if targets is None:
            return logits
        # fused softmax + cross entropy; logits overwritten in place by dlogits * grad_scale
        targets = targets.to(self.device).contiguous()
        losses = torch.empty(B, T, device=self.device)
        classifier_fused_kernel[(B * T,)](logits, losses, targets, grad_scale / (B * T), self.V, self.Vp, BLOCK=1024)
        acts["has_dlogits"] = True
        return losses.mean().item()

    def zero_grad(self):
        self.grads_memory.zero_()

    def backward(self):
        a, p, g = self.acts, self.params, self.grads
        assert a is not None and a.get("has_dlogits"), "forward with targets before backward"
        B, T = a["B"], a["T"]
        BT, C, NH, NKV, HS, W = B * T, self.C, self.NH, self.NKV, self.HS, self.W
        cos, sin = self.rope_cos[:T], self.rope_sin[:T]

        def linear_backward(dout, inp, l_weight, l_dweight):
            # dinp = dout @ W (overwrite), dW += dout^T @ inp (accumulates over micro-steps)
            OC, IC = l_weight.shape
            d2 = dout.reshape(BT, OC)
            dinp = torch.empty(B, T, IC, device=self.device)
            matmul(d2, l_weight, dinp.view(BT, IC))
            matmul(d2.t(), inp.reshape(BT, IC), l_dweight, accumulate=True)
            return dinp

        dlnf = linear_backward(a["logits"], a["lnf"], p["lm_head"], g["lm_head"])
        dres = torch.zeros(B, T, C, device=self.device)
        rmsnorm_backward(dres, dlnf, a["xf"], a["lnf_rstd"])
        for l in reversed(range(self.L)):
            s = a["layers"][l]
            dfch_act = linear_backward(dres, s["fch_act"], p["fcprojw"][l], g["fcprojw"][l])
            dfch = relu_glu_backward(dfch_act, s["fch"])
            dln2 = linear_backward(dfch, s["ln2"], p["fcw"][l], g["fcw"][l])
            layernorm_backward(dres, g["ln2w"][l], g["ln2b"][l], dln2, s["res2"], p["ln2w"][l], s["ln2_mean"], s["ln2_rstd"])
            datty = linear_backward(dres, s["atty"], p["attprojw"][l], g["attprojw"][l])
            dqkv = gqa_attention_backward(datty, s["qkv"], s["atty"], s["lse"], NH, NKV, HS, W)
            qknorm_backward_(dqkv, s["qkv_rope"], s["qk_rstd"], NH, NKV, HS)
            rope_backward_(dqkv, cos, sin, NH, NKV, HS)
            dln1 = linear_backward(dqkv, s["ln1"], p["qkvw"][l], g["qkvw"][l])
            layernorm_backward(dres, g["ln1w"][l], g["ln1b"][l], dln1, s["x"], p["ln1w"][l], s["ln1_mean"], s["ln1_rstd"])
        encoder_backward2(g["wte"], dres, a["idx"])
        self.acts = None  # free activations

    def grad_norm(self):
        return math.sqrt(global_norm_squared(self.grads_memory).item())

    def update(self, lr, beta1, beta2, eps, weight_decay, step, grad_scale=1.0):
        # AdamW per param tensor (decay only on 2D weights); grad_scale implements clip_grad_norm_
        if self.m_memory is None:
            self.m_memory = torch.zeros_like(self.params_memory)
            self.v_memory = torch.zeros_like(self.params_memory)
        if grad_scale != 1.0:
            self.grads_memory.mul_(grad_scale)
        off = 0
        for n, decay in zip(self.sizes, self.decay):
            sl = slice(off, off + n)
            adamw_step_(self.params_memory[sl], self.grads_memory[sl], self.m_memory[sl], self.v_memory[sl], step,
                        lr=lr, beta1=beta1, beta2=beta2, eps=eps, wd=weight_decay if decay else 0.0)
            off += n


# ----------------------------------------------------------------------------
# test against gpt.py (same checks as llmc/test_gpt.cu)

def test():
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = GPTConfig(vocab_size=50304, hidden_size=384, max_seq_len=256, num_hidden_layers=4,
                    num_attention_heads=6, num_kv_heads=2, dropout=0.0, sliding_window=48)
    B, T, steps, lr, wd = 4, 128, 10, 1e-4, 0.1
    ref = GPT(cfg).cuda()
    model = TritonGPT(cfg)
    model.load_from_torch(ref)
    x = torch.randint(0, 50257, (B, T), device="cuda")
    y = torch.randint(0, 50257, (B, T), device="cuda")
    ok = True

    def report(name, got, want, tol):
        nonlocal ok
        d = ((got - want).abs() / (1.0 + want.abs())).max().item()
        ok &= d <= tol
        print(f"{name:<10} {'OK    ' if d <= tol else 'NOT OK'} max rel diff {d:.3e}")

    ref_logits, ref_loss = ref(x, y, device="cuda")
    ref.zero_grad()
    ref_loss.backward()
    got = model.forward(x)
    report("logits", got, ref_logits.detach().view_as(got), 1e-3)
    loss = model.forward(x, y)
    print(f"loss: {loss:.6f} (torch {ref_loss.item():.6f})")
    ok &= abs(loss - ref_loss.item()) < 1e-3
    model.zero_grad()
    model.backward()
    # gather torch grads into the same fused layout by loading them as the params of a second TritonGPT
    ref_model = TritonGPT(cfg)
    grads_as_model = GPT(cfg).cuda()
    with torch.no_grad():
        for (_, pg), (_, pr) in zip(grads_as_model.named_parameters(), ref.named_parameters()):
            pg.copy_(pr.grad)
    ref_model.load_from_torch(grads_as_model)
    for name in PARAM_NAMES:
        report(name, model.grads[name], ref_model.params[name], 2e-3)

    opt = ref.setup_optimizers(wd, lr, (0.9, 0.95), "cuda")
    for step in range(steps):
        _, rl = ref(x, y, device="cuda")
        opt.zero_grad()
        rl.backward()
        opt.step()
        loss = model.forward(x, y)
        model.zero_grad()
        model.backward()
        model.update(lr, 0.9, 0.95, 1e-8, wd, step + 1)
        good = abs(loss - rl.item()) < 1e-2
        ok &= good
        print(f"step {step:2d}: loss {loss:.6f} (torch {rl.item():.6f}) {'OK' if good else 'NOT OK'}")
    print(f"overall okay: {int(ok)}")
    sys.exit(0 if ok else 1)


# ----------------------------------------------------------------------------
# training loop (same flow as gpt.cu main)

def get_lr(step, max_lr, min_lr, warmup_iters, lr_decay_iters):
    if step < warmup_iters:
        return max_lr * (step + 1) / (warmup_iters + 1)
    if step > lr_decay_iters:
        return min_lr
    ratio = (step - warmup_iters) / (lr_decay_iters - warmup_iters)
    return min_lr + 0.5 * (1.0 + math.cos(math.pi * ratio)) * (max_lr - min_lr)


MODELS = {  # gpt.py model_config, plus small d4/d6 that fit a 4GB GPU
    "d4": dict(num_hidden_layers=4, num_attention_heads=6, hidden_size=384),
    "d6": dict(num_hidden_layers=6, num_attention_heads=6, hidden_size=384),
    "d12": dict(num_hidden_layers=12, num_attention_heads=12, hidden_size=768),
    "d24": dict(num_hidden_layers=24, num_attention_heads=16, hidden_size=1024),
    "d36": dict(num_hidden_layers=36, num_attention_heads=20, hidden_size=1280),
    "d48": dict(num_hidden_layers=48, num_attention_heads=25, num_kv_heads=5, hidden_size=1600),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_bin", default="dev/data/tinyshakespeare/tiny_shakespeare_train.bin")
    ap.add_argument("--input_val_bin", default="dev/data/tinyshakespeare/tiny_shakespeare_val.bin")
    ap.add_argument("--model", default="d6", help="d4|d6|d12|d24|d36|d48 or a .bin checkpoint (gpt.cu format)")
    ap.add_argument("--output_dir", default="")
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--sequence_length", type=int, default=512)
    ap.add_argument("--total_batch_size", type=int, default=-1, help="tokens per step, multiple of B*T")
    ap.add_argument("--num_iterations", type=int, default=100)
    ap.add_argument("--learning_rate", type=float, default=6e-4)
    ap.add_argument("--min_lr", type=float, default=6e-5)
    ap.add_argument("--warmup_iters", type=int, default=0)
    ap.add_argument("--weight_decay", type=float, default=0.1)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--val_loss_every", type=int, default=20)
    ap.add_argument("--val_max_steps", type=int, default=20)
    ap.add_argument("--sample_every", type=int, default=50)
    ap.add_argument("--genT", type=int, default=64)
    ap.add_argument("--checkpoint_every", type=int, default=0)
    ap.add_argument("--resume", type=int, default=0)
    ap.add_argument("--overfit_single_batch", type=int, default=0)
    ap.add_argument("--test", action="store_true", help="check against gpt.py and exit")
    args = ap.parse_args()
    if args.test:
        test()

    torch.manual_seed(42)
    B, T = args.batch_size, args.sequence_length
    total = args.total_batch_size if args.total_batch_size > 0 else B * T
    assert total % (B * T) == 0
    grad_accum = total // (B * T)

    if args.resume:
        assert args.output_dir, "--resume needs --output_dir"
        model = TritonGPT.from_checkpoint(os.path.join(args.output_dir, "model_latest.bin"))
    elif args.model in MODELS:
        model = TritonGPT(GPTConfig(max_seq_len=1024, vocab_size=50257, dropout=0.0, **MODELS[args.model]))
        model.init_random()
    else:
        model = TritonGPT.from_checkpoint(args.model)
    c = model.config
    print(f"model {args.model} | L={model.L} NH={model.NH} NKV={model.NKV} C={model.C} I={model.I} W={model.W} "
          f"| {model.num_parameters:,} params | B={B} T={T} grad_accum={grad_accum}")

    train_loader = DistributedDataLoader(args.input_bin, B, T, 0, 1)
    val_loader = DistributedDataLoader(args.input_val_bin, B, T, 0, 1) if glob.glob(args.input_val_bin) else None
    try:
        import tiktoken
        enc = tiktoken.get_encoding("gpt2")
    except ImportError:
        enc = None
    logfile = None
    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)
        logfile = os.path.join(args.output_dir, "main.log")
        if not args.resume:
            open(logfile, "w").close()

    start_step = 0
    if args.resume:
        start_step = model.load_state(os.path.join(args.output_dir, "state_latest.bin"), train_loader)
        print(f"resumed from step {start_step}")

    timings = []
    for step in range(start_step, args.num_iterations + 1):
        last = step == args.num_iterations

        if val_loader is not None and args.val_loss_every > 0 and (step % args.val_loss_every == 0 or last):
            val_loader.reset()
            val_loss = sum(model.forward(*val_loader.next_batch()) for _ in range(args.val_max_steps)) / args.val_max_steps
            print(f"val loss {val_loss:.6f}")
            if logfile:
                with open(logfile, "a") as f:
                    f.write(f"s:{step} tel:{val_loss:f}\n")

        if args.sample_every > 0 and step > 0 and (step % args.sample_every == 0 or last):
            # no KV cache: full forward per token like gpt.cu, row 0 only
            tokens = torch.full((1, T), 50256, dtype=torch.long, device="cuda")
            out = []
            for t in range(1, min(args.genT, T)):
                logits = model.forward(tokens[:, :t])[0, t - 1, :model.V]
                nxt = torch.multinomial(torch.softmax(logits, dim=-1), 1).item()
                tokens[0, t] = nxt
                out.append(nxt)
            print("generating:\n---\n" + (enc.decode(out) if enc else " ".join(map(str, out))) + "\n---")

        if args.checkpoint_every > 0 and args.output_dir and step > start_step and (step % args.checkpoint_every == 0 or last):
            model.save(os.path.join(args.output_dir, "model_latest.bin"))
            model.save_state(os.path.join(args.output_dir, "state_latest.bin"), step, train_loader)
            print(f"saved checkpoint at step {step}")

        if last:
            break

        torch.cuda.synchronize()
        t0 = time.time()
        if args.overfit_single_batch:
            train_loader.reset()
        model.zero_grad()
        lossf = 0.0
        for _ in range(grad_accum):
            x, y = train_loader.next_batch()
            lossf += model.forward(x, y, grad_scale=1.0 / grad_accum) / grad_accum
            model.backward()
        norm = model.grad_norm()
        clip = args.grad_clip / (norm + 1e-6) if args.grad_clip > 0 and norm > args.grad_clip else 1.0
        lr = get_lr(step, args.learning_rate, args.min_lr, args.warmup_iters, args.num_iterations)
        model.update(lr, 0.9, 0.95, 1e-8, args.weight_decay, step + 1, grad_scale=clip)
        torch.cuda.synchronize()
        dt = time.time() - t0
        if step > start_step + 1:  # skip autotuning / compile steps
            timings.append(dt)
        print(f"step {step + 1:4d}/{args.num_iterations} | train loss {lossf:.6f} | norm {norm:.4f} | lr {lr:.2e} "
              f"| {dt * 1000:.2f} ms | {total / dt:.0f} tok/s")
        if logfile:
            with open(logfile, "a") as f:
                f.write(f"s:{step} trl:{lossf:f}\n")
    if timings:
        print(f"average step time: {np.mean(timings) * 1000:.3f} ms")


if __name__ == "__main__":
    main()
