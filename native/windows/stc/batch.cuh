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

// Match the shared expert's host evaluation order (gate times sigmoid).
__global__ void shared_activation(float *gate, const float *up) {
    int i = blockIdx.x * D + threadIdx.x;
    float g = fminf(gate[i], 10.f);
    gate[i] = g * (1.f / (1.f + expf(-g))) * fminf(10.f, fmaxf(-10.f, up[i]));
}

API shared_ffn(cublasHandle_t h, const float *w1, const float *w2, const float *w3,
               const float *x, float *y, float *tmp, int count, int mid) {
    float *up = tmp + count * mid;
    int e = project(h, w1, x, tmp, H, mid, 1, count);
    if (e)
        return e;
    e = project(h, w3, x, up, H, mid, 1, count);
    if (e)
        return e;
    shared_activation<<<count * mid / D, D>>>(tmp, up);
    TRY(cudaGetLastError());
    return project(h, w2, tmp, y, mid, H, 1, count);
}

// The gathered rows become the output rows after gate/up consume them.
__global__ void gather(const float *x, float *rows, const int *index) {
    int offset = blockIdx.x * D + threadIdx.x;
    rows[offset] = x[index[offset / H] * H + offset % H];
}

API gather_rows(const float *x, float *rows, const int *index, int count) {
    gather<<<count * H / D, D>>>(x, rows, index);
    return cudaGetLastError();
}

struct Contribution {
    int row;
    float weight;
};

__global__ void accumulate(float *out, const float *rows, const Contribution *map, int top, int count) {
    int i = blockIdx.x * D + threadIdx.x;
    // The second span holds the shared projection. The router input in
    // the first span has been gathered and can now hold the final result.
    float v = out[count * H + i];
    for (int j = 0; j < top; ++j) {
        Contribution term = map[i / H * top + j];
        v += __fmul_rn(rows[term.row * H + i % H], term.weight);
    }
    out[i] = v;
}

API sum_rows(float *out, const float *rows, const Contribution *map, int top, int count) {
    accumulate<<<count * H / D, D>>>(out, rows, map, top, count);
    return cudaGetLastError();
}

// For small groups reuse each entropy decode across a few dot products.
// The host applies the route weights after projection, as for SGEMM.
template <int Rows>
int small_expert(const uint8_t *p, const float *x, float *y, float *buf, int *bad) {
    auto *sc = reinterpret_cast<const half *>(p + 3 * N * 57);
    auto *hidden = buf + Rows * H;
    auto *tmp = hidden + Rows * M;
    rotate<false><<<Rows * H / D, D>>>(x, buf);
    rans<57, true, false, Rows><<<N / 128, 128>>>(p, sc, N, buf, tmp, H / D, bad);
    rans<57, true, false, Rows><<<N / 128, 128>>>(
        p + 2 * N * 57, sc + 2 * N, N, buf, tmp + Rows * N, H / D, bad);
    swiglu<Rows><<<Rows * M / D, D>>>(tmp, 1.f, hidden);
    rans<57, true, false, Rows><<<N / 128, 128>>>(
        p + N * 57, sc + N, N, hidden, tmp, M / D, bad);
    combine<<<Rows * H / D, D>>>(tmp, y, 1);
    return cudaGetLastError();
}

// Decode each selected expert once for all its rows in a prefill chunk.
// Only one expanded matrix lives at any point, reused in stream order.
API expert_group(cublasHandle_t h, const uint8_t *p, float *x, float *y, float *tmp, int count,
                 int *bad, int small, int forward) {
    if (count <= small) {
        while (count > 4) {
            int tile = count >= 8 ? 8 : 4;
            int e = tile == 8 ? small_expert<8>(p, x, y, tmp, bad)
                              : small_expert<4>(p, x, y, tmp, bad);
            if (e || tile == count)
                return e;
            count -= tile;
            x += tile * H;
            y += tile * H;
        }
        switch (count) {
        case 1: return small_expert<1>(p, x, y, tmp, bad);
        case 2: return small_expert<2>(p, x, y, tmp, bad);
        case 3: return small_expert<3>(p, x, y, tmp, bad);
        case 4: return small_expert<4>(p, x, y, tmp, bad);
        }
    }
    auto *gate = tmp + N * D;
    auto *up = gate + count * M;
    auto *sc = reinterpret_cast<const half *>(p + 3 * N * 57);
    for (int j = 0; j < 3; ++j) {
        int k = j == 1 ? 2 : j == 2 ? 1 : 0;
        if (forward) {
            // x is a private gather of this expert's rows. Reuse the
            // rotated rows for both gate and up before rotating SwiGLU.
            if (!j)
                rotate<false><<<count * H / D, D>>>(x, x);
            rans<57, false, true><<<N / 128, 128>>>(p + k * N * 57, sc + k * N, N, nullptr, tmp, 1, bad);
            expand_codes<false><<<N, D>>>(tmp, sc + k * N);
            TRY(cudaGetLastError());
        } else {
            int e = unpack(p + k * N * 57, sc + k * N, 57, N, tmp, bad);
            if (e)
                return e;
        }
        if (j == 2)
            activation<<<count * M / D, D>>>(gate, up);
        if (j == 2 && forward)
            rotate<false><<<count * M / D, D>>>(gate, gate);
        int e = project(h, tmp, j == 2 ? gate : x,
                    j == 2   ? y
                    : j == 1 ? up
                             : gate,
                    j == 2 ? M : H, j == 2 ? H : M, 1, count);
        if (e)
            return e;
    }
    return 0;
}

// The first warp merges one partial per warp. The learned sink is
// included exactly once in both reductions, with no value contribution.
template <bool Max> __device__ float head_reduce(float x) {
    __shared__ float partial[16];
    int t = threadIdx.x;
    for (int step = 16; step; step /= 2) {
        float y = __shfl_down_sync(0xffffffff, x, step);
        x = Max ? fmaxf(x, y) : x + y;
    }
    if (t % 32 == 0)
        partial[t / 32] = x;
    __syncthreads();
    if (t < 32) {
        x = t < 16 ? partial[t] : (Max ? -CUDART_INF_F : 0.f);
        for (int step = 8; step; step /= 2) {
            float y = __shfl_down_sync(0xffffffff, x, step);
            x = Max ? fmaxf(x, y) : x + y;
        }
        if (!t)
            partial[0] = x;
    }
    __syncthreads();
    return partial[0];
}

// Each warp computes one score. Every head includes its learned sink.
template <bool Parallel>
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
    if constexpr (Parallel) {
        float peak = sink[head];
        for (int j = t; j < n; j += blockDim.x)
            peak = fmaxf(peak, scores[j]);
        float mx = head_reduce<true>(peak);
        float mass = t ? 0.f : expf(sink[head] - mx);
        for (int j = t; j < n; j += blockDim.x) {
            scores[j] = expf(scores[j] - mx);
            mass += scores[j];
        }
        float den = head_reduce<false>(mass);
        for (int j = t; j < n; j += blockDim.x)
            scores[j] /= den;
    } else if (!t) {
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
API attention_rows(const float *q, const float *kv, const float *sink, const int *index, float *out,
                   int n, int parallel) {
    if (parallel)
        attend<true><<<dim3(64, n), 512>>>(q, kv, sink, index, out);
    else
        attend<false><<<dim3(64, n), 512>>>(q, kv, sink, index, out);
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
