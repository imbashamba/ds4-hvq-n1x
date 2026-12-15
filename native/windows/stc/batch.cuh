// 1214 grouped prefill and verification. One stream, one Rust-owned handle.
#include <cublas_v2.h>

API project(cublasHandle_t h, const float *w, const float *x, float *y, int cols, int rows, int groups,
            int count) {
    if (count == 1)
        return dense(w, x, y, cols, rows, groups);
    const float one = 1, zero = 0;
    for (int g = 0; g < groups; ++g) {
        auto rc = cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, rows, count, cols, &one,
                              w + size_t(g) * rows * cols, cols, x + g * cols, cols * groups, &zero,
                              y + g * rows, rows * groups);
        if (rc != CUBLAS_STATUS_SUCCESS)
            return 10000 + rc;
    }
    return 0;
}

__global__ void activation(float *gate, const float *up) {
    int i = blockIdx.x * D + threadIdx.x;
    float g = fminf(gate[i], 10.f);
    gate[i] = g / (1 + expf(-g)) * fminf(10.f, fmaxf(-10.f, up[i]));
}

// Decode each selected expert once for all its rows in a prefill chunk.
// Only one expanded matrix lives at any point, reused in stream order.
API expert_batch(cublasHandle_t h, const uint8_t *p, const float *x, float *y, float *tmp, int count,
                 int *bad) {
    auto *gate = tmp + N * D;
    auto *up = gate + count * M;
    auto *sc = reinterpret_cast<const half *>(p + 3 * N * 57);
    for (int j = 0; j < 3; ++j) {
        int k = j == 1 ? 2 : j == 2 ? 1 : 0;
        int e = unpack(p + k * N * 57, sc + k * N, 57, N, tmp, bad);
        if (e)
            return e;
        if (j == 2)
            activation<<<count * M / D, D>>>(gate, up);
        e = project(h, tmp, j == 2 ? gate : x,
                    j == 2   ? y
                    : j == 1 ? up
                             : gate,
                    j == 2 ? M : H, j == 2 ? H : M, 1, count);
        if (e)
            return e;
    }
    return 0;
}

// Each warp computes one score. Every head includes its learned sink.
__global__ void attend(const float *q, const float *kv, const float *sink, const int *index,
                       float *out) {
    constexpr int width = 640;
    __shared__ float scores[width];
    int t = threadIdx.x, lane = t % 32, head = blockIdx.x, row = blockIdx.y;
    const int *ids = index + row * (width + 1);
    const int n = *ids++;
    q += (row * 64 + head) * 512;
    for (int j = t / 32; j < n; j += blockDim.x / 32) {
        const float *k = kv + ids[j] * 512;
        float v = 0;
#pragma unroll
        for (int i = lane; i < 512; i += 32)
            v = fmaf(q[i], k[i], v);
        for (int s = 16; s; s /= 2)
            v += __shfl_down_sync(0xffffffff, v, s);
        if (!lane)
            scores[j] = v * 0.04419417382415922f;
    }
    __syncthreads();
    if (!t) {
        float mx = sink[head];
        for (int j = 0; j < n; j++)
            mx = fmaxf(mx, scores[j]);
        float den = expf(sink[head] - mx);
        for (int j = 0; j < n; j++) {
            scores[j] = expf(scores[j] - mx);
            den += scores[j];
        }
        for (int j = 0; j < n; j++)
            scores[j] /= den;
    }
    __syncthreads();
    float v = 0;
    for (int j = 0; j < n; j++)
        v = fmaf(scores[j], kv[ids[j] * 512 + t], v);
    out[(row * 64 + head) * 512 + t] = v;
}
API attention(const float *q, const float *kv, const float *sink, const int *index, float *out, int n) {
    attend<<<dim3(64, n), 512>>>(q, kv, sink, index, out);
    return cudaGetLastError();
}
__global__ void rank_keys(const float *q, const float *keys, const float *weights, float *scores,
                          int count) {
    int t = threadIdx.x, row = blockIdx.y;
    int i = blockIdx.x * 8 + t / 32;
    if (i >= count)
        return;
    float y = 0;
    for (int h = 0; h < 32; h++) {
        float sum = 0;
        for (int j = t % 32; j < 128; j += 32)
            sum = fmaf(q[(row * 32 + h) * 128 + j], keys[i * 128 + j], sum);
        for (int s = 16; s; s /= 2)
            sum += __shfl_down_sync(0xffffffff, sum, s);
        y += weights[row * 32 + h] * fmaxf(sum, 0.f);
    }
    if (t % 32 == 0)
        scores[row * count + i] = y;
}
API ranking(const float *q, const float *k, const float *weights, float *scores, int rows, int n) {
    rank_keys<<<dim3((n + 7) / 8, rows), 256>>>(q, k, weights, scores, n);
    return cudaGetLastError();
}
