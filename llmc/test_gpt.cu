/*
Checks llmc/gpt.cu against gpt.py (written by llmc/export_gpt.py): logits, loss, every param grad,
and the loss over AdamW steps. Same idea as llm.c test_gpt2.cu.

python llmc/export_gpt.py && make -C llmc test_gpt && ./llmc/test_gpt
*/
#define TESTING
#include "gpt.cu"

// max |a-b| with a relative component; prints the worst entry
int check_tensor(const char* name, const float* a, const float* b, size_t n, float tol) {
    float max_diff = 0.0f;
    size_t worst = 0;
    for (size_t i = 0; i < n; i++) {
        float d = fabsf(a[i] - b[i]) / (1.0f + fabsf(b[i]));
        if (d > max_diff) { max_diff = d; worst = i; }
    }
    int ok = max_diff <= tol;
    printf("%-10s %s  max rel diff %.3e at %zu (%f vs %f)\n", name, ok ? "OK   " : "NOT OK", max_diff, worst, a[worst], b[worst]);
    return ok;
}

int main(int argc, char* argv[]) {
    common_start();
    GPT model;
    gpt_build_from_checkpoint(&model, "gpt_test.bin");
    GPTConfig c = model.config;
    int Vp = c.padded_vocab_size;

    FILE* f = fopen_check("gpt_test_debug_state.bin", "rb");
    int header[256];
    fread_check(header, sizeof(int), 256, f);
    if (header[0] != 20261213) { printf("Bad magic in debug state\n"); exit(EXIT_FAILURE); }
    int B = header[1];
    int T = header[2];
    int steps = header[3];
    int* x = (int*)malloc_check(B * T * sizeof(int));
    int* y = (int*)malloc_check(B * T * sizeof(int));
    float* ref_logits = (float*)malloc_check((size_t)B * T * Vp * sizeof(float));
    float ref_loss;
    float* ref_grads = (float*)malloc_check(model.num_parameters * sizeof(float));
    float* ref_losses = (float*)malloc_check(steps * sizeof(float));
    float lr_wd[2];
    fread_check(x, sizeof(int), B * T, f);
    fread_check(y, sizeof(int), B * T, f);
    fread_check(ref_logits, sizeof(float), (size_t)B * T * Vp, f);
    fread_check(&ref_loss, sizeof(float), 1, f);
    fread_check(ref_grads, sizeof(float), model.num_parameters, f);
    fread_check(ref_losses, sizeof(float), steps, f);
    fread_check(lr_wd, sizeof(float), 2, f);
    fclose(f);
    printf("[gpt] L=%d NH=%d NKV=%d C=%d W=%d | B=%d T=%d | %zu params\n",
           c.num_layers, c.num_heads, c.num_kv_heads, c.channels, c.sliding_window, B, T, model.num_parameters);

    int ok = 1;
    // forward without targets keeps the logits (with targets they are overwritten by dlogits)
    gpt_forward(&model, x, NULL, B, T);
    float* logits = (float*)malloc_check((size_t)B * T * Vp * sizeof(float));
    cudaCheck(cudaMemcpy(logits, model.acts.output, (size_t)B * T * Vp * sizeof(float), cudaMemcpyDeviceToHost));
    ok &= check_tensor("logits", logits, ref_logits, (size_t)B * T * Vp, 1e-3f);

    gpt_forward(&model, x, y, B, T);
    printf("loss: %f (torch %f)\n", model.mean_loss, ref_loss);
    ok &= fabsf(model.mean_loss - ref_loss) < 1e-3f;
    gpt_zero_grad(&model);
    gpt_backward(&model, 1.0f);
    float* grads = (float*)malloc_check(model.num_parameters * sizeof(float));
    cudaCheck(cudaMemcpy(grads, model.grads_memory, model.num_parameters * sizeof(float), cudaMemcpyDeviceToHost));
    const char* names[NUM_PARAMETER_TENSORS] = {"wte", "ln1w", "ln1b", "qkvw", "attprojw", "ln2w", "ln2b", "fcw", "fcprojw", "lm_head"};
    size_t off = 0;
    for (int i = 0; i < NUM_PARAMETER_TENSORS; i++) {
        ok &= check_tensor(names[i], grads + off, ref_grads + off, model.param_sizes[i], 2e-3f);
        off += model.param_sizes[i];
    }

    // training steps from the same start point (params unchanged so far)
    for (int step = 0; step < steps; step++) {
        gpt_forward(&model, x, y, B, T);
        gpt_zero_grad(&model);
        gpt_backward(&model, 1.0f);
        gpt_update(&model, lr_wd[0], 0.9f, 0.95f, 1e-8f, lr_wd[1], 1.0f, step + 1);
        float diff = fabsf(model.mean_loss - ref_losses[step]);
        printf("step %2d: loss %f (torch %f) %s\n", step, model.mean_loss, ref_losses[step], diff < 1e-2f ? "OK" : "NOT OK");
        ok &= diff < 1e-2f;
    }
    printf("overall okay: %d\n", ok);

    free(x); free(y); free(ref_logits); free(ref_grads); free(ref_losses); free(logits); free(grads);
    gpt_free(&model);
    common_free();
    return ok ? 0 : 1;
}
