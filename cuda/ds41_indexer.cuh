/* ds41_indexer.cuh — DeepSeek V4.1 (ds41) indexer three-piece family, ported
 * from the C engine at /data/YoungAi (commit 3946dbc), file
 * `src/cuda/cuda_v41_indexer.inc.cu`:
 *   - the score kernel and its entry (:25-122, official Indexer.forward:
 *     score[i][g] = bf16(sum_h bf16(relu(bf16(q_h·k_g))·w[i][h])) with
 *     invisible groups at -inf; V41_IDX_G groups per warp);
 *   - the candidate-block selector (:132-238, official
 *     select_candidate_blocks: block score = in-block max, the block holding
 *     the query's newest position pinned +inf, topk_blocks blocks kept;
 *     radix select when kk < nb) and its [nb] scratch (:145-149);
 *   - the topk selector (:260-406, official topk over min(index_topk, visible)
 *     then position-ascending, unreachable slots -1; 1024-thread radix select
 *     + segmented write-out).
 *
 * The C2 compact candidate list is the contract (ds4_gpu_v41.h:126-152): the
 * candidate kernel writes list[i][0] = block count nc followed by nc
 * ascending block numbers; when a list is present the score kernel writes a
 * compact row [ns] with ns = v41_cand_ns(ng, bs, cap) and the topk kernel maps
 * compact index c back to group cl[1 + c/bs]·bs + c%bs.  The list is
 * ascending, so compact order == position order and the "ties take the smaller
 * index" rule holds unchanged.
 *
 * ★Named port deviations (P4-4)★:
 *   - the s8 mma score variant (cuda_v41_indexer_mma.inc.cu) lives in
 *     ds41_indexer_mma.cuh; eager prefill blocks take it by default, where
 *     the engine keeps it behind --idx-mma (v41_idx_mma_use below);
 *   - the engine's candidate scratch is per decode lane (DS4_GPU_MAX_LANES,
 *     concurrent captured decode graphs); the port has no lane concept yet —
 *     one static slot, named here because the day lanes land this must split.
 *
 * posd (the captured-graph device-position convention, ds4_gpu_v41.h:116-124)
 * is kept in the kernels and entries with the engine's refusals (n_tok > 8);
 * the port's eager forward passes NULL.
 */
#pragma once

/* Groups per warp in the score kernel.  The engine's archived negative result
 * (2026-10-07) kept 4: 8 groups took registers 64 -> 96 (half the blocks per
 * SM), A/B 46.68 -> 46.48 t/s within noise, bit-identical output. */
#define V41_IDX_G 4u

/* Compact-row width (cuda_v41_indexer.inc.cu:25-28): ns = min(cap·bs, ng).
 * The score kernel and the topk kernel each compute it with this one copy or
 * their row strides drift apart. */
__host__ __device__ __forceinline__ static uint32_t v41_cand_ns(uint32_t ng, uint32_t cand_bs, uint32_t cand_cap) {
    const uint64_t full = (uint64_t)cand_cap * cand_bs;
    return full < ng ? (uint32_t)full : ng;
}

/* All visible groups fit. The packed stride is the last row's group
 * count, including during graph replay when the position can change. */
__global__ static void v41_visible_index_kernel(int32_t *idx, int32_t *cand, uint32_t pos0,
                                                uint32_t ratio, uint32_t bs, uint32_t blocks,
                                                const int32_t *posd) {
    v41_pdl_wait();
    if (posd) pos0 = (uint32_t)posd[0];
    const uint32_t row = blockIdx.x;
    const uint32_t stride = (pos0 + gridDim.x) / ratio;
    const uint32_t visible = (pos0 + row + 1u) / ratio;
    for (uint32_t j = threadIdx.x; j < stride; j += blockDim.x)
        idx[(uint64_t)row * stride + j] = j < visible ? (int32_t)j : -1;
    if (cand) {
        const uint32_t count = visible ? 1u + (visible - 1u) / bs : 0u;
        int32_t *list = cand + (uint64_t)row * (1u + blocks);
        if (!threadIdx.x) list[0] = (int32_t)count;
        for (uint32_t j = threadIdx.x; j < count; j += blockDim.x) list[1u + j] = (int32_t)j;
    }
}

extern "C" int ds4_gpu_v41_visible_index_tensor(ds4_gpu_tensor *idx, ds4_gpu_tensor *cand,
        uint32_t n, uint32_t pos0, uint32_t ratio, uint32_t limit,
        uint32_t bs, uint32_t blocks, const ds4_gpu_tensor *posd) {
    /* On capture pos0 is the upper bound for the first row of any replay. */
    if (!idx || !n || !ratio || (posd && (n > 8u || posd->bytes < sizeof(int32_t))) ||
        (uint64_t)pos0 + n > UINT32_MAX || (uint64_t)pos0 + n > (uint64_t)limit * ratio) return 0;
    const uint32_t ng = (pos0 + n) / ratio;
    if (idx->bytes / sizeof(int32_t) < (uint64_t)n * ng) return 0;
    if (cand && (!bs || !blocks || blocks == UINT32_MAX || ng > (uint64_t)bs * blocks ||
                 cand->bytes / sizeof(int32_t) < (uint64_t)n * (1u + blocks))) return 0;
    v41_visible_index_kernel<<<n, 128, 0, ds4_current_stream()>>>(
        (int32_t *)idx->ptr, cand ? (int32_t *)cand->ptr : NULL, pos0, ratio, bs, blocks,
        posd ? (const int32_t *)posd->ptr : NULL);
    return cuda_ok(cudaGetLastError(), "v41 visible index");
}

/* ---- indexer score (cuda_v41_indexer.inc.cu:29-92) ----
 * One warp advances V41_IDX_G groups at once (2026-09-23): the per-(group,
 * head) chain "4 MACs -> 5-level shfl reduce -> round" is a serial dependency;
 * G chains interleave and each head's q is read once for G groups.
 * Bit-identical to one-group-per-warp: the MAC order (e ascending), the xor
 * reduction tree, the bf16 rounding point and the head accumulation order are
 * all unchanged.  grid.y covers the group dimension so a decode step is not
 * one block; the kernel wraps by grid stride when grid.y runs out (65535 cap).
 * The key is unpacked to registers once and reused across all 64 heads. */
__global__ static void v41_indexer_score_kernel(float *score, const float *q, const uint8_t *k, const float *w, const int32_t *cand,
                                                uint32_t pos0, uint32_t ng, uint32_t n_head, uint32_t dk, uint32_t ratio,
                                                const int32_t *posd, uint32_t cand_bs, uint32_t cand_cap) {
    v41_pdl_wait();   /* PDL: first instruction waits for the upstream; no-op when not launched through PDL */
    const uint32_t i = blockIdx.x, lane = threadIdx.x & 31u, warp = threadIdx.x >> 5, nwarp = blockDim.x >> 5;
    if (posd) { pos0 = (uint32_t)posd[0]; ng = (pos0 + gridDim.x) / ratio; }   /* graph: device position; host ng is the bucket cap */
    const uint32_t vis = (pos0 + i + 1u) / ratio;   /* visible groups at this absolute position */
    const uint32_t per = dk / 32u;                 /* dk=128 => 4 dims per lane */
    /* C2: with a list only the compact row [ns] is scored, item c maps to group g */
    const int32_t *cl = cand ? cand + (uint64_t)i * (1u + cand_cap) : NULL;
    const uint32_t nc = cl ? (uint32_t)cl[0] : 0u;
    const uint32_t ns = cl ? v41_cand_ns(ng, cand_bs, cand_cap) : ng;
    const uint32_t gstride = nwarp * gridDim.y * V41_IDX_G;
    for (uint32_t gb = (blockIdx.y * nwarp + warp) * V41_IDX_G; gb < ns; gb += gstride) {
        float kv[V41_IDX_G][4], acc[V41_IDX_G];
        bool live[V41_IDX_G];
        #pragma unroll
        for (uint32_t j = 0; j < V41_IDX_G; j++) {
            const uint32_t c = gb + j;
            uint32_t g = c;
            if (cl) { const uint32_t b = c / cand_bs; g = b < nc ? (uint32_t)cl[1u + b] * cand_bs + c % cand_bs : ng; }   /* off-list item = dead group */
            live[j] = c < ns && g < ng && g < vis;
            acc[j] = 0.f;
            /* Unpack the packed MXFP4 index key into registers once, reuse across all heads */
            const uint8_t *kg = k + (uint64_t)(live[j] ? g : 0u) * DS4_V41_IDXK_BYTES;
            #pragma unroll
            for (uint32_t e = 0; e < 4u; e++) kv[j][e] = (live[j] && e < per) ? v41_idxk_get(kg, lane * per + e) : 0.f;
        }
        for (uint32_t h = 0; h < n_head; h++) {
            const float *qh = q + ((uint64_t)i * n_head + h) * dk;
            float qv[4];
            #pragma unroll
            for (uint32_t e = 0; e < 4u; e++) qv[e] = e < per ? qh[lane * per + e] : 0.f;
            const float wh = w[(uint64_t)i * n_head + h];
            float d[V41_IDX_G];
            #pragma unroll
            for (uint32_t j = 0; j < V41_IDX_G; j++) {
                d[j] = 0.f;
                #pragma unroll
                for (uint32_t e = 0; e < 4u; e++) if (e < per) d[j] += qv[e] * kv[j][e];
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                #pragma unroll
                for (uint32_t j = 0; j < V41_IDX_G; j++) d[j] += __shfl_xor_sync(0xffffffffu, d[j], o);
            }
            #pragma unroll
            for (uint32_t j = 0; j < V41_IDX_G; j++) {
                float dd = v41_bf16r(d[j]);          /* einsum lands in bf16 */
                dd = fmaxf(dd, 0.0f);                /* relu_ */
                acc[j] += v41_bf16r(dd * wh);        /* x weights (bf16), then sum */
            }
        }
        if (lane == 0) {
            #pragma unroll
            for (uint32_t j = 0; j < V41_IDX_G; j++) if (gb + j < ns) score[(uint64_t)i * ns + gb + j] = live[j] ? v41_bf16r(acc[j]) : -INFINITY;
        }
    }
}

/* The tensor-core score (ds41_indexer_mma.cuh, included after this file) and
 * the engine's switch for it (cuda_v41_indexer.inc.cu:94-99). */
static int v41_indexer_score_mma_launch(ds4_gpu_tensor *score, const ds4_gpu_tensor *q, const ds4_gpu_tensor *k, const ds4_gpu_tensor *weights,
                                        const ds4_gpu_tensor *cand_list, uint32_t cand_bs, uint32_t cand_cap, uint32_t n_tok, uint32_t pos0,
                                        uint32_t ng, uint32_t n_head, uint32_t dk, uint32_t ratio, const ds4_gpu_tensor *posd);
static int g_v41_idx_mma = 0;
void ds4_gpu_v41_set_indexer_mma(int on) { g_v41_idx_mma = on ? 1 : 0; }

/* Which eager launches take the tensor-core score.  Named deviation: the
 * engine routes by --idx-mma alone (default off); here a prefill block takes
 * it by default, because its 2,048 rows x every visible group grow with the
 * context (35% of a block at 60K), and DS4_DS41_IDX_MMA=0 restores the scalar
 * kernel.  Decode and verify widths stay scalar unless the switch is on.
 * Captured steps stay scalar: the q scratch would have to grow before the
 * capture (core_decode_graph.c:179), which is not wired. */
static bool v41_idx_mma_use(uint32_t n_tok, uint32_t n_head, uint32_t dk, const ds4_gpu_tensor *posd) {
    static int off = -1;
    if (off < 0) {
        const char *env = getenv("DS4_DS41_IDX_MMA");
        off = env && !strcmp(env, "0");
    }
    if (posd) { return false; }
    if (g_v41_idx_mma) { return true; }
    const bool shape = (n_head == 32u || n_head == 64u) && dk == 128u;

    return !off && shape && n_tok > V41_GEMV_MAX_TOK;
}

extern "C" int ds4_gpu_v41_indexer_score_tensor(ds4_gpu_tensor *score, const ds4_gpu_tensor *q, const ds4_gpu_tensor *k,
                                                const ds4_gpu_tensor *weights, const ds4_gpu_tensor *cand_list, uint32_t cand_bs, uint32_t cand_cap,
                                                uint32_t n_tok, uint32_t pos0, uint32_t ng, uint32_t n_head, uint32_t dk, uint32_t ratio,
                                                const ds4_gpu_tensor *posd) {
    if (!score || !q || !k || !weights || (dk % 32u) || ratio == 0) return 0;
    if (dk / 32u > 4u) { fprintf(stderr, "ds4: [ds41] indexer score supports dk <= 128 (<= 4 dims per lane)\n"); return 0; }
    if (posd && n_tok > 8u) return 0;   /* graph path: pure decode 1 row or a verify batch <= 8 rows */
    if (ng == 0) return 1;
    if (cand_list && (cand_bs == 0u || cand_cap == 0u)) return 0;
    if (v41_idx_mma_use(n_tok, n_head, dk, posd)) {
        return v41_indexer_score_mma_launch(score, q, k, weights, cand_list, cand_bs, cand_cap, n_tok, pos0, ng, n_head, dk, ratio, posd);
    }
    /* One block = 8 warps x V41_IDX_G groups; more groups = more blocks
     * (65535 is CUDA's grid.y hard cap; the kernel wraps by grid stride).
     * C2: with a list the grid is sized by the compact width. */
    const uint32_t ns = cand_list ? v41_cand_ns(ng, cand_bs, cand_cap) : ng;
    uint32_t gblocks = (ns + 8u * V41_IDX_G - 1u) / (8u * V41_IDX_G);
    if (gblocks > 65535u) gblocks = 65535u;
    v41_indexer_score_kernel<<<dim3(n_tok, gblocks), 256, 0, ds4_current_stream()>>>((float *)score->ptr, (const float *)q->ptr, (const uint8_t *)k->ptr,
        (const float *)weights->ptr, cand_list ? (const int32_t *)cand_list->ptr : NULL, pos0, ng, n_head, dk, ratio,
        posd ? (const int32_t *)posd->ptr : NULL, cand_bs, cand_cap);
    return cuda_ok(cudaGetLastError(), "v41 indexer score");
}

/* ---- candidate blocks (cuda_v41_indexer.inc.cu:132-238) ----
 * The engine's original was one serial O(kk x nb) thread-0 loop: at 12k
 * context (nb = 1558, kk = 2048 > nb) that was 2.4M rounds = 46.4 ms/step.
 * The rewrite keeps the selection set bit-identical:
 *   (1) kk >= nb (16,384 positions for 1214 layer 20): select every
 *       block with score > -inf — written directly, no selection needed;
 *   (2) kk < nb: parallel radix select for the kk-th key; keys > threshold
 *       all selected, keys == threshold filled in ascending block order
 *       (the original scanned with strict > so ties take the smaller block).
 * The [nb] block scores live in global scratch (not shared):
 * the old static shared 48 KB capped nb at 9830 blocks, which was the wall
 * that pinned ctx to 32768; the row stride is the host's bucket cap nb_cap so
 * two rows can never overlap when the kernel's own nb is smaller.
 * float -> order-preserving u32 key, shared with topk (:137-141):
 * -inf and NaN -> 0 (both originals scan with `x > bv`, bv = -inf, so those
 * never win; key 0 reproduces that).  Positives set the top bit; negatives are
 * complemented — IEEE float order becomes unsigned key order. */
__device__ __forceinline__ static uint32_t v41_topk_key(float f) {
    if (!(f > -INFINITY)) return 0u;
    uint32_t u; memcpy(&u, &f, 4);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

/* C2: compact item c -> real group number (ascending list => monotone); no list => c is the group */
__device__ __forceinline__ static int32_t v41_cand_map(const int32_t *cl, uint32_t c, uint32_t bs) {
    return cl ? cl[1u + c / bs] * (int32_t)bs + (int32_t)(c % bs) : (int32_t)c;
}
// Each lane counts scores above the threshold and ties, independently.
// The two exclusive ranks give its first output position. Only warp
// totals need shared storage. Both launches use complete warps.
__device__ __forceinline__ static uint2 v41_rank_scan(uint2 v) {
    const uint32_t lane = threadIdx.x & 31u;
    #pragma unroll
    for (unsigned d = 1; d < 32; d *= 2) {
        const uint32_t x = __shfl_up_sync(0xffffffffu, v.x, d);
        const uint32_t y = __shfl_up_sync(0xffffffffu, v.y, d);
        if (lane >= d) { v.x += x; v.y += y; }
    }
    return v;
}

// Issue independent loads together before inspecting the scores.
template <unsigned B>
__device__ __forceinline__ static void v41_load_keys(uint32_t (&keys)[B], const float *scores,
                                                       uint32_t first, uint32_t end, uint32_t stride = 1) {
    float values[B];
    #pragma unroll
    for (unsigned i = 0; i < B; ++i) {
        const uint32_t g = first + i * stride;
        values[i] = g < end ? scores[g] : -INFINITY;
    }
    #pragma unroll
    for (unsigned i = 0; i < B; ++i) keys[i] = v41_topk_key(values[i]);
}

// One block selects a row. With a count pointer, emit an ascending
// block list. Otherwise map compact scores back to positions and pad
// the unused token slots. Key zero never qualifies, even for short rows.
template <unsigned B>
__device__ __forceinline__ static void v41_select_row(int32_t *out, int32_t *count, const float *s, uint32_t ns,
                                                       uint32_t topk, const int32_t *cl, uint32_t bs) {
    const uint32_t tid = threadIdx.x, nt = blockDim.x;
    // The token selector measured slower with separate histograms per warp.
    __shared__ uint32_t hist[256], suf[257], sh_bucket;
    // When every position fits, a zero threshold skips radix selection
    // and keeps exactly the valid keys. Otherwise kk tracks remaining ties.
    uint32_t prefix = 0, kk = 0;
    for (int shift = ns > topk ? 24 : -1; shift >= 0; shift -= 8) {
        for (uint32_t b = tid; b < 256u; b += nt) hist[b] = 0;
        __syncthreads();
        for (uint32_t gb = tid; gb < ns; gb += B * nt) {
            uint32_t keys[B];
            v41_load_keys(keys, s, gb, ns, nt);
            #pragma unroll
            for (unsigned j = 0; j < B; ++j) {
                const uint32_t key = keys[j];
                /* shift=24 has no higher bits to compare (a 32-bit right shift is UB); everything counts */
                if (key == 0u || (shift < 24 && (key >> (shift + 8)) != (prefix >> (shift + 8)))) continue;
                atomicAdd(&hist[(key >> shift) & 0xffu], 1u);
            }
        }
        __syncthreads();
        if (tid < 32u) {   /* suffix sums suf[b] = sum_{b' >= b} hist[b']: lane l owns buckets [8l, 8l+8), shfl for "lanes above me" */
            uint32_t loc = 0;
            for (uint32_t b = 0; b < 8u; b++) loc += hist[tid * 8u + b];
            uint32_t inc = loc;
            for (int o = 1; o < 32; o <<= 1) { const uint32_t t = __shfl_down_sync(0xffffffffu, inc, o); if (tid + (uint32_t)o < 32u) inc += t; }
            uint32_t run = inc - loc;   /* buckets above this lane */
            for (int b = 7; b >= 0; b--) { run += hist[tid * 8u + (uint32_t)b]; suf[tid * 8u + (uint32_t)b] = run; }
            if (tid == 0u) { suf[256] = 0u; sh_bucket = 0u; }
        }
        __syncthreads();
        if (shift == 24) {   /* round 1's histogram covers every valid key => suf[0] = nvalid */
            const uint32_t nval = suf[0];
            kk = topk < nval ? topk : nval;
            if (kk == 0u) break;   /* original: kk == 0 never enters radix, prefix stays 0 (block-uniform branch) */
        }
        for (uint32_t b = 1u + tid; b < 256u; b += nt) if (suf[b] >= kk) atomicMax(&sh_bucket, b);
        __syncthreads();
        const uint32_t bucket = sh_bucket;
        prefix |= bucket << shift;
        kk -= suf[bucket + 1u];   /* how many more to take inside this bucket */
        __syncthreads();      /* everyone must finish reading hist/suf before the next round clears them */
    }

    const uint32_t chunk = (ns + nt - 1u) / nt;
    const uint32_t first = tid * chunk, end = min(first + chunk, ns);
    uint2 mine = make_uint2(0, 0);
    for (uint32_t g = first; g < end; g += B) {
        uint32_t keys[B];
        v41_load_keys(keys, s, g, end);
        #pragma unroll
        for (unsigned j = 0; j < B; ++j) {
            mine.x += keys[j] > prefix;
            mine.y += keys[j] && keys[j] == prefix;
        }
    }
    const uint32_t warp = tid / 32, warps = nt / 32;
    __shared__ uint2 sums[32];
    const uint2 inc = v41_rank_scan(mine);
    if ((tid & 31u) == 31u) sums[warp] = inc;
    __syncthreads();
    if (warp == 0) {
        const uint2 v = tid < warps ? sums[tid] : make_uint2(0, 0);
        const uint2 scan = v41_rank_scan(v);
        if (tid < warps) sums[tid] = scan;
    }
    __syncthreads();
    const uint2 prior = warp ? sums[warp - 1] : make_uint2(0, 0);
    uint32_t equal = prior.y + inc.y - mine.y;
    uint32_t write = prior.x + inc.x - mine.x + min(equal, kk);
    for (uint32_t g = first; g < end; g += B) {
        uint32_t keys[B];
        v41_load_keys(keys, s, g, end);
        #pragma unroll
        for (unsigned j = 0; j < B; ++j) {
            const uint32_t key = keys[j];
            if (key > prefix || (key && key == prefix && equal++ < kk))
                out[write++] = v41_cand_map(cl, g + j, bs);
        }
    }
    const uint2 last = sums[warps - 1];
    const uint32_t used = last.x + min(last.y, kk);
    if (count) {
        if (!tid) *count = (int32_t)used;
    } else {
        for (uint32_t j = used + tid; j < topk; j += nt) out[j] = -1;
    }
}

/* One score per block per row, shared by successive launches on the main stream. */
static v41_scratch g_v41_cand_blk;

extern "C" int ds4_gpu_v41_candidate_scratch_prepare(uint32_t n_tok, uint32_t nb) {
    if (n_tok == 0u || nb == 0u) return 1;
    return v41_grow(&g_v41_cand_blk, (uint64_t)n_tok * nb * sizeof(float), "v41 candidate blocks") ? 1 : 0;
}

__global__ static void v41_candidate_kernel(int32_t *list, const float *score, uint32_t pos0, uint32_t ng, uint32_t ratio,
                                            uint32_t topk_blocks, uint32_t bs, const int32_t *posd,
                                            float *blk, uint32_t nb_cap) {
    v41_pdl_wait();   /* PDL: first instruction waits for the upstream; no-op when not launched through PDL */
    const uint32_t i = blockIdx.x;
    if (posd) { pos0 = (uint32_t)posd[0]; ng = (pos0 + gridDim.x) / ratio; }   /* graph: device position; scratch sized by the bucket cap */
    const uint32_t nb = (ng + bs - 1u) / bs;
    float *bsc = blk + (uint64_t)i * nb_cap;
    const uint32_t vis = (pos0 + i + 1u) / ratio;
    for (uint32_t b = threadIdx.x; b < nb; b += blockDim.x) {
        float m = -INFINITY;
        for (uint32_t j = b * bs; j < (b + 1u) * bs && j < ng; j++) m = fmaxf(m, score[(uint64_t)i * ng + j]);
        if (vis > 0u && b == (vis - 1u) / bs) m = INFINITY;   /* pin the block holding the newest position */
        bsc[b] = m;
    }
    __syncthreads();
    int32_t *row = list + (uint64_t)i * (1u + topk_blocks);
    v41_select_row<1>(row + 1, row, bsc, nb, topk_blocks, NULL, 0);
}

extern "C" int ds4_gpu_v41_candidate_blocks_tensor(ds4_gpu_tensor *cand_list, const ds4_gpu_tensor *score, uint32_t n_tok, uint32_t pos0,
                                                   uint32_t ng, uint32_t ratio, uint32_t topk_blocks, uint32_t block_size,
                                                   const ds4_gpu_tensor *posd) {
    if (!cand_list || !score || block_size == 0 || ratio == 0 || topk_blocks == 0) return 0;
    if (posd && n_tok > 8u) return 0;
    if (ng == 0) return 1;
    const uint32_t nb = (ng + block_size - 1u) / block_size;
    /* Eager path grows the scratch here; on the graph path the prepare has
     * already grown it to the bucket cap and this call is a no-op. */
    float *blk = (float *)v41_grow(&g_v41_cand_blk, (uint64_t)n_tok * nb * sizeof(float), "v41 candidate blocks");
    if (!blk) return 0;
    v41_candidate_kernel<<<n_tok, 256, 0, ds4_current_stream()>>>((int32_t *)cand_list->ptr, (const float *)score->ptr, pos0, ng, ratio,
                                                                   topk_blocks, block_size, posd ? (const int32_t *)posd->ptr : NULL,
                                                                   blk, nb);
    return cuda_ok(cudaGetLastError(), "v41 candidate blocks");
}

#define V41_TOPK_THREADS 1024u
__global__ static void __launch_bounds__(V41_TOPK_THREADS) v41_topk_kernel(int32_t *idx, const float *score, uint32_t ng, uint32_t topk,
                                                                           uint32_t ratio, const int32_t *posd,
                                                                           const int32_t *cand, uint32_t cand_bs, uint32_t cand_cap) {
    v41_pdl_wait();   /* PDL: first instruction waits for the upstream; no-op when not launched through PDL */
    const uint32_t i = blockIdx.x;
    if (posd) {   /* graph: ng and topk recomputed from the device position (same formula as the host's min(index_topk, ng)) */
        ng = ((uint32_t)posd[0] + gridDim.x) / ratio;
        if (ng < topk) topk = ng;
    }
    /* C2: with a list score is the compact row [ns] the score kernel wrote; the scan covers ns items and writes map back; the topk cap still uses ng */
    const int32_t *cl = cand ? cand + (uint64_t)i * (1u + cand_cap) : NULL;
    const uint32_t ns = cl ? v41_cand_ns(ng, cand_bs, cand_cap) : ng;
    const float *s = score + (uint64_t)i * ns;
    v41_select_row<8>(idx + (uint64_t)i * topk, NULL, s, ns, topk, cl, cand_bs);
}

extern "C" int ds4_gpu_v41_indexer_topk_tensor(ds4_gpu_tensor *idx, const ds4_gpu_tensor *score, uint32_t n_tok, uint32_t ng,
                                               uint32_t topk, uint32_t ratio, const ds4_gpu_tensor *posd,
                                               const ds4_gpu_tensor *cand_list, uint32_t cand_bs, uint32_t cand_cap) {
    if (!idx || !score || topk == 0) return 0;
    if (posd && (n_tok > 8u || ratio == 0u)) return 0;
    if (cand_list && (cand_bs == 0u || cand_cap == 0u)) return 0;
    if (ng == 0) return 1;
    /* Shared memory is independent of the context length. */
    v41_topk_kernel<<<n_tok, V41_TOPK_THREADS, 0, ds4_current_stream()>>>((int32_t *)idx->ptr, (const float *)score->ptr, ng, topk, ratio,
                                                     posd ? (const int32_t *)posd->ptr : NULL,
                                                     cand_list ? (const int32_t *)cand_list->ptr : NULL, cand_bs, cand_cap);
    return cuda_ok(cudaGetLastError(), "v41 topk");
}
