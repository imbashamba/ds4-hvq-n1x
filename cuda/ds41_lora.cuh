/* N1X 1214 step-60 adapter. Matches the publisher's WorkspaceEntry,
 * per-stream LoopCD and 8 projection sites. The hVQ engine carries BF16
 * values in float buffers. No allocations or host reads during capture. */
#include "ds41_lora.h"

static __device__ float v41_lora_sum(float x) {
    __shared__ float sums[8];
    const int t = threadIdx.x;
    for (int d = 16; d; d >>= 1) x += __shfl_down_sync(0xffffffffu, x, d);
    if (!(t & 31)) sums[t >> 5] = x;
    __syncthreads();
    x = (t & 31) < 8 ? sums[t & 31] : 0.f;
    __syncthreads();
    for (int d = 4; d; d >>= 1) x += __shfl_xor_sync(0xffffffffu, x, d);
    return __shfl_sync(0xffffffffu, x, 0);
}

// Each row of the grouped O projection has eight independent A,B pairs.
static __global__ void v41_lora_down(float *mid, const float *x, const float *w, int k, int m, int groups) {
    const int row = blockIdx.x / 16, rank = blockIdx.x % 16;
    const float *a = w + (row % groups) * (k + m) * 16 + rank * k;
    float dot = 0;
    for (int i = threadIdx.x; i < k; i += 256)
        dot += v41_bf16r(x[(uint64_t)row * k + i]) * v41_bf16r(a[i]);
    dot = v41_lora_sum(dot);
    if (!threadIdx.x) mid[blockIdx.x] = v41_bf16r(dot);
}

static __global__ void v41_lora_up(float *out, const float *mid, const float *w, int k, int m, int groups) {
    const int row = blockIdx.y, j = blockIdx.x * 256 + threadIdx.x;
    if (j >= m) return;
    const float *b = w + (row % groups) * (k + m) * 16 + k * 16;
    float dot = 0;
    #pragma unroll
    for (int i = 0; i < 16; i++) dot += mid[row * 16 + i] * v41_bf16r(2.f * b[i * m + j]);
    out[(uint64_t)row * m + j] = v41_bf16r(out[(uint64_t)row * m + j] + dot);
}

extern "C" int ds4_gpu_v41_lora_add(ds4_gpu_tensor *out, const ds4_gpu_tensor *in, const ds4_gpu_tensor *weights,
                                    ds4_gpu_tensor *tmp, uint32_t il, int site, uint32_t n) {
    static const struct { int k, m, groups, offset; } layout[] = {
        {5120, 512, 1, 0}, {5120, 1280, 1, 90112}, {1280, 32768, 1, 192512},
        {4096, 1024, 8, 737280}, {8192, 5120, 1, 1392640}, {5120, 2304, 1, 1605632},
        {5120, 2304, 1, 1724416}, {2304, 5120, 1, 1843200}
    };
    if (il < 24 || il > 37 || (unsigned)site >= 8 || !n || n > 4096 ||
        !in || !out || !tmp || !weights || weights->bytes != V41_LORA_PARAMS * 4ull) return 0;
    const auto p = layout[site];
    const uint32_t rows = n * p.groups;
    if (in->bytes < 4ull * rows * p.k || out->bytes < 4ull * rows * p.m ||
        tmp->bytes < 4ull * rows * 16) return 0;
    const float *w = (const float *)weights->ptr + V41_LORA_ENTRY + (il - 24) * V41_LORA_LAYER + p.offset;
    v41_lora_down<<<rows * 16, 256, 0, ds4_current_stream()>>>(
        (float *)tmp->ptr, (const float *)in->ptr, w, p.k, p.m, p.groups);
    v41_lora_up<<<dim3((p.m + 255) / 256, rows), 256, 0, ds4_current_stream()>>>(
        (float *)out->ptr, (float *)tmp->ptr, w, p.k, p.m, p.groups);
    return cuda_ok(cudaGetLastError(), "v41 LoopLoRA projection");
}

// Four independent 5120-element streams per token. The first 128 values
// of each tmp row hold the entry projection, the last two the input RMS.
static __global__ void v41_entry_norm(float *tmp, const float *hc, const float *anchor) {
    const int row = blockIdx.x;
    float a = 0, s = 0;
    for (int d = threadIdx.x; d < 5120; d += 256) {
        const int i = row * 5120 + d;
        a += anchor[i] * anchor[i];
        s += hc[i] * hc[i];
    }
    const float ar = sqrtf(v41_lora_sum(a) / 5120 + 1.e-6f);
    const float sr = sqrtf(v41_lora_sum(s) / 5120 + 1.e-6f);
    if (!threadIdx.x) {
        tmp[row * 130 + 128] = ar;
        tmp[row * 130 + 129] = sr;
    }
}

static __global__ void v41_entry_down(float *tmp, const float *hc, const float *anchor, const float *w) {
    const int row = blockIdx.x / 128, rank = blockIdx.x % 128;
    const float ai = 1.f / tmp[row * 130 + 128], si = 1.f / tmp[row * 130 + 129];
    const float *a = w + rank * 10240;
    float sum = 0;
    for (int d = threadIdx.x; d < 5120; d += 256) {
        const int i = row * 5120 + d;
        sum += (hc[i] * si) * a[d] + (anchor[i] * ai) * a[5120 + d];
    }
    sum = v41_lora_sum(sum);
    if (!threadIdx.x) tmp[row * 130 + rank] = sum;
}

static __global__ void v41_entry_apply(float *hc, const float *anchor, const float *tmp, const float *w) {
    const int row = blockIdx.y, d = blockIdx.x * 256 + threadIdx.x, i = row * 5120 + d;
    const float *b = w + 10240 * 128;
    const float *gs = b + 128 * 5120, *gm = gs + 4 * 5120;
    const int gate = (row % 4) * 5120 + d;
    const float *mid = tmp + row * 130;
    float delta = 0;
    for (int j = 0; j < 128; ++j) delta += mid[j] * b[j * 5120 + d];
    const float ar = mid[128], sr = mid[129];
    const float ns_rms = sqrtf(fmaxf(0.f, 1.f - 1.e-6f / (sr * sr)) + 1.e-6f);
    const float shat = (hc[i] / sr) * (ar / ns_rms);
    hc[i] = v41_bf16r(anchor[i] + tanhf(gs[gate]) * (shat - anchor[i]) + gm[gate] * delta);
}

extern "C" int ds4_gpu_v41_lora_entry(ds4_gpu_tensor *hc, const ds4_gpu_tensor *anchor, const ds4_gpu_tensor *weights,
                                      ds4_gpu_tensor *tmp, uint32_t pass, uint32_t n) {
    if (!hc || !anchor || !weights || !tmp || pass < 1 || pass > 2 || !n || n > 4096 ||
        weights->bytes != V41_LORA_PARAMS * 4ull || tmp->bytes < 4ull * n * V41_LORA_TMP ||
        hc->bytes < n * 81920ull || anchor->bytes < n * 81920ull) return 0;
    const float *w = (const float *)weights->ptr + (pass - 1) * (V41_LORA_ENTRY / 2);
    float *mid = (float *)tmp->ptr, *x = (float *)hc->ptr;
    const float *a = (const float *)anchor->ptr;
    v41_entry_norm<<<n * 4, 256, 0, ds4_current_stream()>>>(mid, x, a);
    v41_entry_down<<<n * 4 * 128, 256, 0, ds4_current_stream()>>>(mid, x, a, w);
    v41_entry_apply<<<dim3(20, n * 4), 256, 0, ds4_current_stream()>>>(x, a, mid, w);
    return cuda_ok(cudaGetLastError(), "v41 LoopLoRA entry");
}

static __global__ void v41_lora_cd_kernel(float *hc, const float *ref, float omega) {
    const int base = blockIdx.x * 5120;
    float xx = 0, yy = 0;
    for (int d = threadIdx.x; d < 5120; d += 256) {
        const float x = hc[base + d], y = x + omega * (x - ref[base + d]);
        xx += x * x;
        yy += y * y;
    }
    const float xr = sqrtf(v41_lora_sum(xx) / 5120 + 1.e-6f);
    const float yr = sqrtf(v41_lora_sum(yy) / 5120 + 1.e-6f);
    for (int d = threadIdx.x; d < 5120; d += 256) {
        const float x = hc[base + d];
        hc[base + d] = v41_bf16r((x + omega * (x - ref[base + d])) * (xr / yr));
    }
}

extern "C" int ds4_gpu_v41_lora_cd(ds4_gpu_tensor *hc, const ds4_gpu_tensor *ref, float omega, uint32_t n) {
    if (!hc || !ref || !n || n > 4096 || hc->bytes < n * 81920ull || ref->bytes < n * 81920ull) return 0;
    v41_lora_cd_kernel<<<n * 4, 256, 0, ds4_current_stream()>>>((float *)hc->ptr, (const float *)ref->ptr, omega);
    return cuda_ok(cudaGetLastError(), "v41 LoopLoRA guidance");
}
