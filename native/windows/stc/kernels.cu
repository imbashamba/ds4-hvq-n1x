// STCQuant d9540ab, ball_codec.py and triton_kernels.py. The serialized
// entropy state is per 256 weights. Decode independent blocks in parallel.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define API extern "C" __declspec(dllexport) int
#define TRY(call)                                                                                       \
    do {                                                                                                \
        cudaError_t e = (call);                                                                         \
        if (e != cudaSuccess)                                                                           \
            return e;                                                                                   \
    } while (0)
constexpr int D = 256, H = 5120, M = 2304, K = 6, N = H * M / D;
__constant__ float signs[2 * D];
__device__ unsigned lut[2 * D];

API configure(const unsigned *t, const float *s) {
    TRY(cudaMemcpyToSymbol(lut, t, sizeof(lut)));
    TRY(cudaMemcpyToSymbol(signs, s, sizeof(signs)));
    return 0;
}

// A zero-state trellis rollout yields the constant term. Solve (I+M^256)s
// using the four binary inverse rows [15,14,12,7], then recover each sign.
__device__ int advance(int s, int m) {
    int bit = (s ^ m ^ (m >> 1)) & 1;
    return (s >> 1) ^ ((s & 1) * 11) ^ (bit * 7);
}
template <int W, bool Dot>
__global__ void rans(const uint8_t *raw, const half *sc, int blocks, const float *x, float *out,
                     int stride, int *bad) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= blocks)
        return;
    const auto *p = raw + size_t(i) * W;
    unsigned a = p[0] | (p[1] << 8) | (p[2] << 16) | (unsigned(p[3]) << 24);
    int bytes = p[4];
    if (bytes > W - 5 || a < 65536 || a >= 1u << 24) {
        atomicExch(bad, 1);
        return;
    }
    uint8_t mags[D];
    int s = 0;
#pragma unroll 4
    for (int j = 0; j < D; ++j) {
        unsigned q = a & 255;
        unsigned t = lut[(W == 57 ? 0 : D) + q];
        int m = t >> 16;
        a = ((t >> 8) & 255) * (a >> 8) + q - (t & 255);
        if (a < 65536) {
            if (bytes == 0) {
                atomicExch(bad, 2);
                return;
            }
            a = (a << 8) | p[4 + bytes--];
        }
        mags[j] = m;
        s = advance(s, m);
    }
    if (bytes || a != 65536) {
        atomicExch(bad, 3);
        return;
    }
    s = (__popc(s & 15) & 1) | ((__popc(s & 14) & 1) << 1) | ((__popc(s & 12) & 1) << 2) |
        ((__popc(s & 7) & 1) << 3);
    const float scale = __half2float(sc[i]);
    [[maybe_unused]] float acc = 0;
    [[maybe_unused]] const int base = (i % stride) * D;
#pragma unroll 8
    for (int j = 0; j < D; ++j) {
        int m = mags[j];
        float v = ((s ^ m) & 1) ? -float(2 * m + 1) : float(2 * m + 1);
        if constexpr (Dot)
            acc = fmaf(v, x[base + j], acc);
        else
            out[i * D + j] = v * (0.5f * scale);
        s = advance(s, m);
    }
    if constexpr (Dot)
        out[i] = acc * (0.5f * scale);
}

// One thread per coordinate. The first five butterflies use warp shuffles.
__device__ float fwht(float v) {
    __shared__ float tmp[D];
    int t = threadIdx.x;
#pragma unroll
    for (int step = 1; step < 32; step *= 2) {
        float other = __shfl_xor_sync(0xffffffffu, v, step);
        v = other + ((t & step) ? -v : v);
    }
#pragma unroll
    for (int step = 32; step < D; step *= 2) {
        tmp[t] = v;
        __syncthreads();
        float other = tmp[t ^ step];
        __syncthreads();
        v = other + ((t & step) ? -v : v);
    }
    return v;
}

template <bool Inverse> __global__ void rotate(const float *src, float *dst) {
    int t = threadIdx.x, i = blockIdx.x * D + t;
    float v = src[i];
    if constexpr (Inverse)
        v = fwht(fwht(v) * signs[D + t]) * signs[t];
    else
        v = fwht(fwht(v * signs[t]) * signs[D + t]);
    dst[i] = v / D;
}

// Each call is ordered on the caller's stream. bad must be zero at entry.
API unpack(const uint8_t *slots, const half *scales, int width, int blocks, float *out, int *bad) {
    if (blocks < 1 || blocks > 1048576)
        return cudaErrorInvalidValue;
    int grid = (blocks + 127) / 128;
    if (width == 57)
        rans<57, false><<<grid, 128>>>(slots, scales, blocks, nullptr, out, 1, bad);
    else if (width == 95)
        rans<95, false><<<grid, 128>>>(slots, scales, blocks, nullptr, out, 1, bad);
    else
        return cudaErrorInvalidValue;
    TRY(cudaGetLastError());
    rotate<true><<<blocks, D>>>(out, out);
    return cudaGetLastError();
}

__global__ void matvec(const float *w, const float *x, float *y, int n, int rows) {
    int row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= rows)
        return;
    row += blockIdx.y * rows;
    float sum = 0;
    for (int j = lane; j < n; j += 32)
        sum = fmaf(w[size_t(row) * n + j], x[blockIdx.y * n + j], sum);
    for (int step = 16; step; step >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, step);
    if (!lane)
        y[row] = sum;
}

API dense(const float *w, const float *x, float *out, int n, int rows, int groups) {
    if (n <= 0 || rows <= 0 || groups < 1 || rows % 4)
        return cudaErrorInvalidValue;
    matvec<<<dim3(rows / 4, groups), 128>>>(w, x, out, n, rows);
    return cudaGetLastError();
}

__device__ float reduce(const float *p, int n) {
    float sum = 0;
    for (int i = 0; i < n; ++i)
        sum += p[i];
    return sum;
}

__global__ void swiglu(const float *tmp, float weight, float *x) {
    int i = blockIdx.x * D + threadIdx.x;
    float gate = fminf(reduce(tmp + i * (H / D), H / D), 10.f);
    float up = fminf(fmaxf(reduce(tmp + N + i * (H / D), H / D), -10.f), 10.f);
    float v = gate / (1 + expf(-gate)) * up * weight;
    int t = threadIdx.x;
    x[i] = fwht(fwht(v * signs[t]) * signs[D + t]) / D;
}

__global__ void combine(const float *tmp, float *out, int top) {
    int i = blockIdx.x * D + threadIdx.x;
    float sum = 0;
    for (int k = 0; k < top; ++k)
        sum += reduce(tmp + k * N + i * (M / D), M / D);
    out[i] = sum;
}

// Packed expert layout: W1 W2 W3 slots, then W1 W2 W3 FP16 scales.
// Share the activation transform across all six gate/up projections.
// Reuse scratch in stream order. No expanded matrix is stored in the cache.
API route_n(const uint8_t *const *experts, const float *weights, const float *x, float *buf, float *out,
            int *bad, int top) {
    if (top != 3 && top != K)
        return cudaErrorInvalidValue;
    auto *input = buf;
    auto *hidden = input + H;
    auto *tmp = hidden + M;
    auto *down = tmp + 2 * N;
    rotate<false><<<H / D, D>>>(x, input);
    for (int k = 0; k < top; ++k) {
        auto *p = experts[k];
        auto *sc = reinterpret_cast<const half *>(p + 3 * N * 57);
        rans<57, true><<<N / 128, 128>>>(p, sc, N, input, tmp, H / D, bad);
        rans<57, true><<<N / 128, 128>>>(p + 2 * N * 57, sc + 2 * N, N, input, tmp + N, H / D, bad);
        swiglu<<<M / D, D>>>(tmp, weights[k], hidden);
        rans<57, true><<<N / 128, 128>>>(p + N * 57, sc + N, N, hidden, down + k * N, M / D, bad);
    }
    combine<<<H / D, D>>>(down, out, top);
    return cudaGetLastError();
}

API routed(const uint8_t *const *experts, const float *weights, const float *x, float *buf, float *out,
           int *bad) {
    return route_n(experts, weights, x, buf, out, bad, K);
}
#include "batch.cuh"
