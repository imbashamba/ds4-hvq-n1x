// One CTA per causal query. Find the exact FP32 cutoff, then compact
// in key order. Equal scores take the lowest IDs, like Rust select_keys.
#include <cub/block/block_scan.cuh>

namespace stc_select {
constexpr int threads = 256;
constexpr int keep = 512;

__device__ unsigned ordered(float v) {
    unsigned bits = __float_as_uint(v);
    return bits ^ ((bits >> 31) ? ~0u : 0x80000000u);
}

__global__ void select_rows(const float *scores, int *out, int cols, int pos, int ratio,
                            const int *blocks) {
    const int t = threadIdx.x, row = blockIdx.x;
    const int visible = (pos + row + 1) / ratio;
    scores += row * cols;
    out += row * keep;
    int count = visible;
    if (blocks) {
        blocks += row * (cols / 8);
        // Candidate blocks are sorted. The last includes the newest key,
        // and only that block can be partial. Earlier rows may have padding.
        if (visible > cols) count = cols - ((-visible) & 7);
    }
    if (count <= keep) {
        for (int i = t; i < keep; i += threads) out[i] = i < count ? i : -1;
        return;
    }

    using Scan = cub::BlockScan<unsigned, threads>;
    __shared__ Scan::TempStorage scratch;
    __shared__ unsigned hist[threads], cutoff, ties;
    if (!t) {
        cutoff = 0;
        ties = keep;
    }
    __syncthreads();
    unsigned mask = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        const unsigned prefix = cutoff, rank = ties;
        hist[t] = 0;
        __syncthreads();
        for (int i = t; i < count; i += threads) {
            unsigned v = ordered(scores[i]);
            if ((v & mask) == prefix) atomicAdd(&hist[(v >> shift) & 255], 1u);
        }
        __syncthreads();
        unsigned above, bucket = 255 - t;
        unsigned size = hist[bucket];
        Scan(scratch).ExclusiveSum(size, above);
        if (above < rank && above + size >= rank) {
            cutoff = prefix | (bucket << shift);
            ties = rank - above;
        }
        mask |= 255u << shift;
        __syncthreads();
    }

    // Pack counts of strict winners and ties into two 16-bit fields.
    // Each scan covers at most 256 entries. Keep full-width running totals.
    unsigned before = 0, equal = 0;
    for (int base = 0; base < count; base += threads) {
        int i = base + t;
        unsigned v = i < count ? ordered(scores[i]) : 0;
        bool win = i < count && v > cutoff;
        bool tie = i < count && v == cutoff;
        unsigned offset, total;
        Scan(scratch).ExclusiveSum((unsigned(win) << 16) | unsigned(tie), offset, total);
        unsigned tied = equal + (offset & 65535);
        if (win || (tie && tied < ties)) {
            unsigned dst = before + (offset >> 16) + min(tied, ties);
            out[dst] = blocks ? blocks[i / 8] * 8 + i % 8 : i;
        }
        before += total >> 16;
        equal += total & 65535;
        __syncthreads();
        if (before + min(equal, ties) == keep) break;
    }
}
}

API select_index(const float *scores, int *out, int rows, int cols, int pos, int ratio,
                 const int *blocks) {
    stc_select::select_rows<<<rows, stc_select::threads>>>(scores, out, cols, pos, ratio, blocks);
    return cudaGetLastError();
}
