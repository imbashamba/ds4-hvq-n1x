// STCQuant d9540ab, ball_codec.py and triton_kernels.py. The serialized
// entropy state is per 256 weights. Decode independent blocks in parallel.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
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
template <int W, bool Dot, bool Packed = false, int Rows = 1>
__device__ __forceinline__ void decode_block(const uint8_t *raw, const half *sc, int blocks, const float *x, float *out,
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
    [[maybe_unused]] float acc[Rows] = {};
    [[maybe_unused]] const int base = (i % stride) * D;
    // A thread walks one 256-value block. Vectorize its aligned traffic
    // while preserving the serial trellis and dot accumulation order.
#pragma unroll 2
    for (int j = 0; j < D; j += 4) {
        float v[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            int m = mags[j + k];
            v[k] = ((s ^ m) & 1) ? -float(2 * m + 1) : float(2 * m + 1);
            s = advance(s, m);
        }
        if constexpr (Dot) {
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                float4 a4 = *reinterpret_cast<const float4 *>(x + r * stride * D + base + j);
                acc[r] = fmaf(v[0], a4.x, acc[r]);
                acc[r] = fmaf(v[1], a4.y, acc[r]);
                acc[r] = fmaf(v[2], a4.z, acc[r]);
                acc[r] = fmaf(v[3], a4.w, acc[r]);
            }
        } else if constexpr (Packed) {
            // Width 57 symbols are 0..19. All signed odd levels fit in a byte.
            auto *dst = reinterpret_cast<char4 *>(out + i * D);
            dst[j / 4] = make_char4(v[0], v[1], v[2], v[3]);
        } else {
            float f = 0.5f * scale;
            *reinterpret_cast<float4 *>(out + i * D + j) =
                make_float4(v[0] * f, v[1] * f, v[2] * f, v[3] * f);
        }
    }
    if constexpr (Dot) {
#pragma unroll
        for (int r = 0; r < Rows; ++r)
            out[r * blocks + i] = acc[r] * (0.5f * scale);
    }
}

template <int W, bool Dot, bool Packed = false, int Rows = 1>
__global__ void rans(const uint8_t *raw, const half *sc, int blocks, const float *x, float *out,
                     int stride, int *bad) {
    decode_block<W, Dot, Packed, Rows>(raw, sc, blocks, x, out, stride, bad);
}

// One thread per coordinate. The first five butterflies use warp shuffles.
template <int Width = D> __device__ float fwht(float v) {
    __shared__ float tmp[Width];
    int t = threadIdx.x;
#pragma unroll
    for (int step = 1; step < 32; step *= 2) {
        float other = __shfl_xor_sync(0xffffffffu, v, step);
        v = other + ((t & step) ? -v : v);
    }
#pragma unroll
    for (int step = 32; step < Width; step *= 2) {
        tmp[t] = v;
        __syncthreads();
        float other = tmp[t ^ step];
        __syncthreads();
        v = other + ((t & step) ? -v : v);
    }
    return v;
}

template <bool Inverse, int Width = D> __global__ void rotate(const float *src, float *dst) {
    int t = threadIdx.x, i = blockIdx.x * Width + t;
    float v = src[i];
    if constexpr (Inverse)
        v = fwht<Width>(fwht<Width>(v) * signs[D + t]) * signs[t];
    else
        v = fwht<Width>(fwht<Width>(v * signs[t]) * signs[D + t]);
    dst[i] = v / Width;
}

// Each block owns its input and output. FWHT barriers precede the
// in-place stores, so all signed codes have been read before reuse.
template <bool Inverse = true> __global__ void expand_codes(float *out, const half *sc) {
    int t = threadIdx.x;
    float *row = out + blockIdx.x * D;
    float v = reinterpret_cast<const signed char *>(row)[t] * (0.5f * __half2float(sc[blockIdx.x]));
    if constexpr (Inverse)
        v = fwht(fwht(v) * signs[D + t]) * signs[t] / D;
    else
        __syncthreads(); // All codes must be read before in-place expansion.
    row[t] = v;
}

// Each call is ordered on the caller's stream. bad must be zero at entry.
API unpack(const uint8_t *slots, const half *scales, int width, int blocks, float *out, int *bad) {
    if (blocks < 1 || blocks > 1048576)
        return cudaErrorInvalidValue;
    int grid = (blocks + 127) / 128;
    if (width == 57)
        rans<57, false, true><<<grid, 128>>>(slots, scales, blocks, nullptr, out, 1, bad);
    else if (width == 95)
        rans<95, false><<<grid, 128>>>(slots, scales, blocks, nullptr, out, 1, bad);
    else
        return cudaErrorInvalidValue;
    TRY(cudaGetLastError());
    if (width == 57)
        expand_codes<><<<blocks, D>>>(out, scales);
    else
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

template <int Rows = 1, int Width = D> __device__ void apply_gate(const float *tmp, float weight, float *x) {
    int i = blockIdx.x * Width + threadIdx.x;
    float gate = fminf(reduce(tmp + i * (H / Width), H / Width), 10.f);
    float up = fminf(fmaxf(reduce(tmp + Rows * (H * M / Width) + i * (H / Width), H / Width), -10.f), 10.f);
    float v = gate / (1 + expf(-gate)) * up * weight;
    int t = threadIdx.x;
    x[i] = fwht<Width>(fwht<Width>(v * signs[t]) * signs[D + t]) / Width;
}

template <int Rows = 1> __global__ void swiglu(const float *tmp, float weight, float *x) {
    apply_gate<Rows>(tmp, weight, x);
}

template <int Width = D> __global__ void combine(const float *tmp, float *out, int top) {
    tmp += blockIdx.y * top * (H * M / Width);
    out += blockIdx.y * H;
    int i = blockIdx.x * D + threadIdx.x;
    float sum = 0;
    for (int k = 0; k < top; ++k)
        sum += reduce(tmp + k * (H * M / Width) + i * (M / Width), M / Width);
    out[i] = sum;
}

// A DSpark verify pass has at most six rows. Kernel parameters copy
// addresses and weights by value before the Rust worklist is released.
constexpr int Verify = 6;
struct Routes {
    const uint8_t *ptr[Verify * K];
    float weight[Verify * K];
    int top;
};

template <bool Down>
__global__ void routed_dot(const Routes routes, const float *x, float *out, int *bad) {
    int slot = blockIdx.y;
    int matrix = Down ? 1 : 2 * blockIdx.z;
    const auto *p = routes.ptr[slot];
    const auto *sc = reinterpret_cast<const half *>(p + 3 * N * 57);
    x += Down ? slot * M : slot / routes.top * H;
    out += Down ? slot * N : (2 * slot + blockIdx.z) * N;
    decode_block<57, true>(p + matrix * N * 57, sc + matrix * N, N, x, out, Down ? M / D : H / D, bad);
}

__global__ void routed_gate(const Routes routes, const float *tmp, float *hidden) {
    int slot = blockIdx.y;
    apply_gate(tmp + 2 * slot * N, routes.weight[slot], hidden + slot * M);
}

API verify_routes(const uint8_t *const *experts, const float *weights, const float *x, float *buf,
                  float *out, int *bad, int top, int rows) {
    if ((top != 3 && top != K) || rows < 1 || rows > Verify)
        return cudaErrorInvalidValue;
    const int items = top * rows;
    Routes routes{};
    routes.top = top;
    for (int i = 0; i < items; ++i) {
        routes.ptr[i] = experts[i];
        routes.weight[i] = weights[i];
    }
    float *hidden = buf + rows * H;
    float *tmp = hidden + items * M;
    rotate<false><<<rows * H / D, D>>>(x, buf);
    routed_dot<false><<<dim3(N / 128, items, 2), 128>>>(routes, buf, tmp, bad);
    routed_gate<<<dim3(M / D, items), D>>>(routes, tmp, hidden);
    routed_dot<true><<<dim3(N / 128, items), 128>>>(routes, hidden, tmp, bad);
    combine<><<<dim3(H / D, rows), D>>>(tmp, out, top);
    return cudaGetLastError();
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
        swiglu<><<<M / D, D>>>(tmp, weights[k], hidden);
        rans<57, true><<<N / 128, 128>>>(p + N * 57, sc + N, N, hidden, down + k * N, M / D, bad);
    }
    combine<><<<H / D, D>>>(down, out, top);
    return cudaGetLastError();
}

API routed(const uint8_t *const *experts, const float *weights, const float *x, float *buf, float *out,
           int *bad) {
    return route_n(experts, weights, x, buf, out, bad, K);
}
#include "batch.cuh"
#include "fixed.cuh"
// CUB imports Windows macros that collide with names in fixed.cuh.
#include "select.cuh"
