/* Hidden LoopCD exit against the scalar rule in native/windows/stc/replay.rs.
 * Cover a single token, a verify batch, and a partial prefill block. */
#include "../ds4_gpu.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static int check_exit(uint32_t rows, float omega) {
    const uint64_t count = (uint64_t)rows * 4 * 5120;
    const uint64_t bytes = (count + 1) * sizeof(float);
    float *a = malloc(bytes), *b = malloc(bytes), *result = malloc(bytes);
    ds4_gpu_tensor *first = ds4_gpu_tensor_alloc(bytes), *last = ds4_gpu_tensor_alloc(bytes);
    if (!a || !b || !result || !first || !last) return 1;
    for (uint64_t i = 0; i <= count; ++i) {
        a[i] = ((int)(i % 191) - 95) / 16.f;
        b[i] = ((int)(i % 127) - 63) / 8.f;
    }
    int ok = ds4_gpu_tensor_write(first, 0, a, bytes) &&
             ds4_gpu_tensor_write(last, 0, b, bytes) &&
             !ds4_gpu_v41_loop_cd_tensor(last, last, count, omega) &&
             !ds4_gpu_v41_loop_cd_tensor(last, first, count + 2, omega) &&
             ds4_gpu_v41_loop_cd_tensor(last, first, count, omega) &&
             ds4_gpu_tensor_read(last, 0, result, bytes);
    for (uint64_t i = 0; ok && i <= count; ++i) {
        /* The extra element guards against writing into the next token. */
        const float expected = i == count ? b[i] : fmaf(omega, b[i] - a[i], b[i]);
        if (result[i] != expected) {
            fprintf(stderr, "LoopCD row %u index %llu got %g expected %g\n",
                    rows, (unsigned long long)i, result[i], expected);
            ok = 0;
        }
    }
    ds4_gpu_tensor_free(first);
    ds4_gpu_tensor_free(last);
    free(a); free(b); free(result);
    return !ok;
}

#ifdef _WIN32
#include "../cuda/ds41_lora.h"

/* Sparse known matrices exercise the packed stride, all eight independent
 * output groups, and the coda at the far end of the adapter. */
static int check_trained(void) {
    enum { WIDTH = 32768, H = 4 * 5120 };
    static const unsigned dims[][3] = {
        {5120,512,1}, {5120,1280,1}, {1280,32768,1}, {4096,1024,8},
        {8192,5120,1}, {5120,2304,1}, {5120,2304,1}, {2304,5120,1}
    };
    const uint64_t bytes = V41_LORA_PARAMS * sizeof(float);
    float *weights = calloc(V41_LORA_PARAMS, sizeof(float));
    float *x = calloc(WIDTH, sizeof(float)), *y = calloc(WIDTH, sizeof(float));
    ds4_gpu_tensor *w = ds4_gpu_tensor_alloc(bytes), *tmp = ds4_gpu_tensor_alloc(V41_LORA_TMP * 4);
    ds4_gpu_tensor *in = ds4_gpu_tensor_alloc(WIDTH * 4), *out = ds4_gpu_tensor_alloc(WIDTH * 4);
    if (!weights || !x || !y || !w || !tmp || !in || !out) return 1;
    size_t base = V41_LORA_ENTRY + 13 * V41_LORA_LAYER;
    for (int site = 0; site < 8; ++site) {
        unsigned k = dims[site][0], m = dims[site][1], groups = dims[site][2];
        for (unsigned group = 0; group < groups; ++group) {
            weights[base + 16 * k - 1] = 0.5f;
            weights[base + 16 * (k + m) - 1] = (float)(group + 1);
            base += 16 * (k + m);
        }
    }
    if (base != V41_LORA_PARAMS) return 1;
    /* Pass 1 is identity on the anchor. Pass 2 has a rank-one update from
     * normalized prior coordinate 0 to coordinate 1 on each stream. */
    size_t p = V41_LORA_ENTRY / 2;
    weights[p] = 1;
    weights[p + 10240 * 128 + 1] = 1;
    for (int h = 0; h < 4; ++h)
        weights[p + 10240 * 128 + 128 * 5120 + H + h * 5120 + 1] = (float)(h + 1);
    for (int i = 0; i < WIDTH; ++i) x[i] = 1;
    int ok = ds4_gpu_tensor_write(w, 0, weights, bytes) && ds4_gpu_tensor_write(in, 0, x, WIDTH * 4);
    for (int site = 0; ok && site < 8; ++site) {
        unsigned m = dims[site][1], groups = dims[site][2];
        ok = ds4_gpu_tensor_write(out, 0, x, WIDTH * 4) &&
             ds4_gpu_v41_lora_add(out, in, w, tmp, 37, site, 1) &&
             ds4_gpu_tensor_read(out, 0, y, WIDTH * 4);
        for (unsigned j = 0; ok && j < WIDTH; ++j)
            ok = y[j] == (j < m * groups && j % m == m - 1 ? 2.f + j / m : 1.f);
    }
    for (unsigned pass = 1; ok && pass <= 2; ++pass) {
        ok = ds4_gpu_tensor_write(out, 0, x, H * 4) &&
             ds4_gpu_v41_lora_entry(out, in, w, tmp, pass, 1) &&
             ds4_gpu_tensor_read(out, 0, y, H * 4);
        for (int j = 0; ok && j < H; ++j)
            ok = y[j] == (pass == 2 && j % 5120 == 1 ? 2.f + j / 5120 : 1.f);
    }
    for (int j = 0; j < H; ++j) x[j] = 2;
    ok = ok && ds4_gpu_tensor_write(out, 0, x, H * 4) &&
         ds4_gpu_v41_lora_cd(out, in, 0.15f, 1) && ds4_gpu_tensor_read(out, 0, y, H * 4);
    for (int j = 0; ok && j < H; ++j) ok = y[j] == 2;
    ds4_gpu_tensor_free(w); ds4_gpu_tensor_free(tmp);
    ds4_gpu_tensor_free(in); ds4_gpu_tensor_free(out);
    free(weights); free(x); free(y);
    puts(ok ? "LoopLoRA projections, entry and RMS exit: PASS" : "LoopLoRA: FAIL");
    return !ok;
}
#endif

int main(void) {
    if (!ds4_gpu_init()) return 1;
    int fail = check_exit(1, 0) || check_exit(6, 0.15f) || check_exit(257, 0.3f);
#ifdef _WIN32
    fail |= check_trained();
#endif
    ds4_gpu_cleanup();
    puts(fail ? "Hidden LoopCD: FAIL" : "Hidden LoopCD: PASS");
    return fail;
}
