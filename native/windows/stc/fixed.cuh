// OhRats stcquant d9540ab, hf_job_dsv41_pack_stc2.py:68-101,192-210.
// Each expert has three column-major code planes, then scales and states.
// Shape tensors between W1/W2 and W2/W3 remain in the first direct read.
namespace stc2 {
constexpr int Width = 128, Blocks = H * M / Width;
constexpr int CodeStride = Blocks * 32 + 2 * sizeof(int32_t);
constexpr int ScaleOffset = 3 * CodeStride - 2 * sizeof(int32_t);
constexpr int StateOffset = ScaleOffset + 3 * Blocks * sizeof(half);

// Eight steps are linear over GF(2). Form each sign and final state
// bit directly from the starting state and eight two-bit magnitudes.
__device__ constexpr unsigned trellis_bit(int bit) {
    unsigned mask = 0;
    for (int i = 0; i < 20; ++i) {
        unsigned z = 1u << i;
        int s = z & 15;
        int signs = 0;
        for (int j = 0; j < 8; ++j) {
            int m = (z >> (4 + 2 * j)) & 3;
            signs |= ((s ^ m) & 1) << j;
            s = (s >> 1) ^ ((s & 1) * 11) ^ (((s ^ m ^ (m >> 1)) & 1) * 7);
        }
        mask |= ((signs | (s << 8)) >> bit & 1) << i;
    }
    return mask;
}
template <int Bit>
__device__ __forceinline__ int parity(unsigned z) {
    constexpr auto mask = trellis_bit(Bit);
    return __popc(z & mask) & 1;
}
template <int Start>
__device__ __forceinline__ int nibble(unsigned z) {
    return parity<Start>(z) | parity<Start + 1>(z) << 1 |
           parity<Start + 2>(z) << 2 | parity<Start + 3>(z) << 3;
}

__device__ float level(int m) {
    return m < 2 ? (m ? 0.6035f : 0.1767f) : (m == 2 ? 1.0558f : 1.8525f);
}

// One thread per trellis. Adjacent threads fetch adjacent words from
// each of the eight planes. The signed scale includes antipodal packing.
template <int Rows>
__device__ __forceinline__ void decode(const uint8_t *p, int matrix, const float *x,
                                       float *out, int stride, int *bad) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    const auto *words = reinterpret_cast<const unsigned *>(p + matrix * CodeStride);
    int index = matrix * Blocks + i;
    int init = p[StateOffset + index], state = init;
    float scale = __half2float(reinterpret_cast<const half *>(p + ScaleOffset)[index]);
    float acc[Rows ? Rows : 1] = {};
    [[maybe_unused]] const int base = (i % stride) * Width;
#pragma unroll 2
    for (int j = 0; j < 8; ++j) {
        unsigned word = words[j * Blocks + i];
        unsigned z = 0;
#pragma unroll
        for (int k = 0; k < 16; k += 4) {
            if (!(k & 4)) {
                z = ((word >> (2 * k)) << 4) | state;
                state = nibble<8>(z);
            }
            int signs = (k & 4) ? nibble<4>(z) : nibble<0>(z);
            float v[4];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                int m = (word >> (2 * (k + b))) & 3;
                v[b] = (signs >> b & 1) ? -level(m) : level(m);
            }
            int col = 16 * j + k;
            if constexpr (Rows == 0) {
                *reinterpret_cast<float4 *>(out + i * Width + col) =
                    make_float4(v[0] * scale, v[1] * scale, v[2] * scale, v[3] * scale);
            } else {
#pragma unroll
                for (int r = 0; r < Rows; ++r) {
                    float4 a = *reinterpret_cast<const float4 *>(x + r * stride * Width + base + col);
                    acc[r] = fmaf(v[0], a.x, acc[r]);
                    acc[r] = fmaf(v[1], a.y, acc[r]);
                    acc[r] = fmaf(v[2], a.z, acc[r]);
                    acc[r] = fmaf(v[3], a.w, acc[r]);
                }
            }
        }
    }
    if (state != init || init >= 16 || !isfinite(scale))
        atomicExch(bad, 4);
#pragma unroll
    for (int r = 0; r < Rows; ++r)
        out[r * Blocks + i] = acc[r] * scale;
}

__global__ void expand(const uint8_t *p, int matrix, float *out, int *bad) {
    decode<0>(p, matrix, nullptr, out, 1, bad);
}

// A single expert may serve several rows during prefill. During verify,
// each slot gets one row and the batch shares its rotated inputs.
struct Subset : Routes {
    uint8_t slot[Verify * K];
};
__device__ inline int route_slot(const Routes &) { return blockIdx.y; }
__device__ inline int route_slot(const Subset &r) { return r.slot[blockIdx.y]; }

template <int Rows, bool Down, class Batch>
__global__ void dot(const Batch routes, const float *x, float *out, int *bad) {
    int slot = route_slot(routes);
    x += Down ? slot * M : slot / routes.top * H;
    out += Down ? slot * Blocks : (2 * slot + blockIdx.z) * Rows * Blocks;
    decode<Rows>(routes.ptr[slot], Down ? 1 : 2 * blockIdx.z, x, out,
                 (Down ? M : H) / Width, bad);
}

template <int Rows, class Batch>
__global__ void gate(const Batch routes, const float *tmp, float *hidden) {
    int slot = route_slot(routes);
    apply_gate<Rows, Width>(tmp + slot * 2 * Rows * Blocks, routes.weight[slot],
                            hidden + slot * Rows * M);
}

template <int Rows>
int fused(const Routes &routes, const float *x, float *y, float *buf, int count, int *bad) {
    int items = routes.top * count;
    float *hidden = buf + count * Rows * H;
    float *tmp = hidden + items * Rows * M;
    rotate<false, Width><<<count * Rows * H / Width, Width>>>(x, buf);
    dot<Rows, false><<<dim3(Blocks / 128, items, 2), 128>>>(routes, buf, tmp, bad);
    gate<Rows><<<dim3(Rows * M / Width, items), Width>>>(routes, tmp, hidden);
    dot<Rows, true><<<dim3(Blocks / 128, items), 128>>>(routes, hidden, tmp, bad);
    combine<Width><<<dim3(Rows * H / D, count), D>>>(tmp, y, routes.top);
    return cudaGetLastError();
}

int tiled(const uint8_t *p, const float *x, float *y, float *tmp, int n, int *bad) {
    Routes routes{};
    routes.top = 1;
    routes.ptr[0] = p;
    routes.weight[0] = 1.f;
    while (n) {
        int tile = n >= 8 ? 8 : (n >= 4 ? 4 : n);
        int e;
        switch (tile) {
        case 8: e = fused<8>(routes, x, y, tmp, 1, bad); break;
        case 4: e = fused<4>(routes, x, y, tmp, 1, bad); break;
        case 3: e = fused<3>(routes, x, y, tmp, 1, bad); break;
        case 2: e = fused<2>(routes, x, y, tmp, 1, bad); break;
        default: e = fused<1>(routes, x, y, tmp, 1, bad);
        }
        if (e)
            return e;
        x += tile * H;
        y += tile * H;
        n -= tile;
    }
    return 0;
}
} // namespace stc2

API fixed_unpack(const uint8_t *p, int matrix, float *y, int *bad) {
    if (matrix < 0 || matrix > 2)
        return cudaErrorInvalidValue;
    stc2::expand<<<stc2::Blocks / 128, 128>>>(p, matrix, y, bad);
    rotate<true, stc2::Width><<<stc2::Blocks, stc2::Width>>>(y, y);
    return cudaGetLastError();
}

API fixed_routes(const uint8_t *const *experts, const float *weights, const float *x, float *buf,
                 float *out, int *bad, int top, int rows) {
    if ((top != 3 && top != K) || rows < 1 || rows > Verify)
        return cudaErrorInvalidValue;
    Routes routes{};
    routes.top = top;
    for (int i = 0; i < rows * top; ++i) {
        routes.ptr[i] = experts[i];
        routes.weight[i] = weights[i];
    }
    return stc2::fused<1>(routes, x, out, buf, rows, bad);
}

// The two passes share the rotated input and original route slots. Keep
// completed down projections separate from the next pass's gate scratch.
API fixed_split(const uint8_t *const *experts, const float *weights, const float *x, float *buf,
                float *out, int *bad, int top, int rows, uint64_t ready, int finish) {
    using namespace stc2;
    if ((top != 3 && top != K) || rows < 1 || rows > Verify)
        return cudaErrorInvalidValue;
    const int items = rows * top;
    Subset routes{};
    routes.top = top;
    int count = 0;
    for (int i = 0; i < items; ++i) {
        if (((ready >> i) & 1) == finish) continue;
        if (!experts[i]) return cudaErrorInvalidValue;
        routes.slot[count++] = i;
        routes.ptr[i] = experts[i];
        routes.weight[i] = weights[i];
    }
    if (!count || count == items) return cudaErrorInvalidValue;
    float *hidden = buf + rows * H;
    float *tmp = hidden + items * M;
    float *down = tmp + 2 * items * Blocks;
    if (!finish) rotate<false, Width><<<rows * H / Width, Width>>>(x, buf);
    dot<1, false><<<dim3(Blocks / 128, count, 2), 128>>>(routes, buf, tmp, bad);
    gate<1><<<dim3(M / Width, count), Width>>>(routes, tmp, hidden);
    dot<1, true><<<dim3(Blocks / 128, count), 128>>>(routes, hidden, down, bad);
    if (finish) combine<Width><<<dim3(H / D, rows), D>>>(down, out, top);
    return cudaGetLastError();
}

API fixed_group(cublasHandle_t h, const uint8_t *p, float *x, float *y, float *tmp, int count,
                int *bad, int small, int forward) {
    using namespace stc2;
    if (count < 1 || count > 1024)
        return cudaErrorInvalidValue;
    if (count <= small)
        return tiled(p, x, y, tmp, count, bad);
    auto *gate_out = tmp + H * M;
    auto *up = gate_out + count * M;
    if (forward)
        rotate<false, Width><<<count * H / Width, Width>>>(x, x);
    for (int j = 0; j < 3; ++j) {
        int matrix = j == 0 ? 0 : 3 - j;
        if (forward) {
            expand<<<Blocks / 128, 128>>>(p, matrix, tmp, bad);
        } else {
            int e = fixed_unpack(p, matrix, tmp, bad);
            if (e)
                return e;
        }
        if (j == 2) {
            activation<<<count * M / D, D>>>(gate_out, up);
            if (forward)
                rotate<false, Width><<<count * M / Width, Width>>>(gate_out, gate_out);
        }
        TRY(cudaGetLastError());
        int e = project(h, tmp, j == 2 ? gate_out : x, j == 2 ? y : j == 1 ? up : gate_out,
                        j == 2 ? M : H, j == 2 ? H : M, 1, count);
        if (e)
            return e;
    }
    return 0;
}
