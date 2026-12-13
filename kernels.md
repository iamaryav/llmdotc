# Kernel & Inference

Kenels & Inference in CUDA/Triton

### Fundamentals

- Thread/block/grid mapping, shared memory tiling, bank conflicts, warp divergence
- Memory model — coalescing, occupancy, latency hiding, roofline analysis
- Numerics — FP32/FP16/BF16/FP8 ranges, error propagation, loss scaling
- Read a model file and know what inference needs (shapes, dtypes, memory budget) before writing a single kernel

---

### Training kernels

Learning order, easiest first: elementwise -> reductions -> fused -> matmul -> attention -> multi-GPU. Each forward is followed by its backward.

residual_forward -> gelu_forward -> gelu_backward -> relu_glu_forward -> relu_glu_backward -> rope_forward -> rope_backward -> adamw -> crossentropy_forward -> crossentropy_softmax_backward -> encoder_forward -> encoder_backward -> softmax_forward -> rmsnorm_forward -> rmsnorm_backward -> layernorm_forward -> layernorm_backward -> global_norm -> matmul_backward_bias -> fused_residual_forward -> classifier_fused -> matmul_forward -> matmul_backward -> permute -> trimat_forward -> attention_forward -> attention_backward -> gqa_attention_forward -> gqa_attention_backward -> nccl_all_reduce

---

### Inference kernels

kv_cache_append -> attention_prefill -> attention_decode -> sampler

- Play with the os-models and their weights
- Inference Engine
- Inference, mechinterp
- Inference Engineering Book
- Quantization
- Speculative Decoding
- caching (prefill + decoding)
- Flash attention, Paged attention, chunked prefill
- Model parallelism
- Dissaggregation
- Production
