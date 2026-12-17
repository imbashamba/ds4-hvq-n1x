/* test_ds41_indexer.cu — the V4.1 indexer score on tensor cores against the
 * scalar kernel (model-free).
 *
 * A prefill-width launch (the default dispatch, cuda/ds41_indexer.cuh
 * v41_idx_mma_use) is compared with one scalar launch per row (width 1).
 * Inputs follow the model's formats: q is an E2M1 mantissa times a
 * power-of-two scale per 32-dim block (act_quant mode 1), keys are packed
 * MXFP4 rows, weights are bf16 values.
 *
 *   near   block scales within 2^4 on each side: every sum is exact in f32,
 *          so the two kernels must agree bit for bit;
 *   wide   block scales 2^24 apart: the four block sums add in a different
 *          order, so a dot may land on the other side of a bf16 boundary;
 *          few scores may differ, each by a few bf16 steps of its row's
 *          largest score, never more.
 * Both run with and without a compact candidate list.
 *
 * Build and run: make test-ds41-indexer */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>
#include <vector>

#include "ds4_gpu.h"
#include "ds41_kvfmt.h"

enum { HEADS = 32, DIM = 128, BLOCK = 32, ROWS = 24, GROUPS = 1000, RATIO = 2, POS0 = 1990,
       CAND_BS = 8, CAND_CAP = 40, E8M0_BIAS = 127 };
static const float E2M1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
/* Wide case: a score differs by at most this many bf16 steps of the row's
 * largest score, and at most this share of the scores differs at all. */
static const float WIDE_STEPS = 4.0f;
static const float WIDE_SHARE = 0.01f;

static uint32_t g_seed = 0x2545F491u;
static uint32_t rnd(void) { g_seed = g_seed * 1664525u + 1013904223u; return g_seed >> 8; }

static float bf16(float v) {
    uint32_t u;
    memcpy(&u, &v, 4);
    u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
    memcpy(&v, &u, 4);
    return v;
}

/* Block scale exponents: `spread` octaves below `top`. */
static int scale_exp(int top, int spread) { return top - (int)(rnd() % (uint32_t)(spread + 1)); }

static void fill_q(float *q, int spread) {
    for (uint32_t rh = 0; rh < ROWS * HEADS; rh++) {
        for (uint32_t b = 0; b < DIM / BLOCK; b++) {
            const float s = ldexpf(1.0f, scale_exp(-2, spread));
            for (uint32_t d = 0; d < BLOCK; d++) {
                const uint32_t n = rnd() & 15u;
                q[(size_t)rh * DIM + b * BLOCK + d] = ((n & 8u) ? -1.0f : 1.0f) * E2M1[n & 7u] * s;
            }
        }
    }
}

static void fill_keys(uint8_t *k, int spread) {
    for (uint32_t g = 0; g < GROUPS; g++) {
        uint8_t *row = k + (size_t)g * DS4_V41_IDXK_BYTES;
        for (uint32_t i = 0; i < DS4_V41_IDXK_NIB; i++) { row[i] = (uint8_t)rnd(); }
        for (uint32_t b = 0; b < DIM / BLOCK; b++) { row[DS4_V41_IDXK_NIB + b] = (uint8_t)(E8M0_BIAS + scale_exp(1, spread)); }
    }
}

static void fill_weights(float *w) {
    for (uint32_t i = 0; i < ROWS * HEADS; i++) { w[i] = bf16(((float)(rnd() % 2001u) - 1000.0f) / 4096.0f); }
}

/* Per row: a count, then ascending block numbers (the C2 compact list). */
static void fill_cand(int32_t *cand) {
    const uint32_t blocks = GROUPS / CAND_BS;
    for (uint32_t r = 0; r < ROWS; r++) {
        int32_t *list = cand + (size_t)r * (1 + CAND_CAP);
        uint32_t n = 0;
        // Some rows fill fewer blocks than the cap: their tail items are off-list.
        const uint32_t cap = CAND_CAP - r % 5u;
        for (uint32_t b = r % 3u; b < blocks && n < cap; b += 1u + rnd() % 4u) { list[1 + n++] = (int32_t)b; }
        list[0] = (int32_t)n;
    }
}

static int run_case(const char *name, int spread, int use_cand) {
    const uint32_t ns = use_cand ? CAND_CAP * CAND_BS : GROUPS;
    const size_t qb = (size_t)ROWS * HEADS * DIM * 4, kb = (size_t)GROUPS * DS4_V41_IDXK_BYTES;
    const size_t wb = (size_t)ROWS * HEADS * 4, cb = (size_t)ROWS * (1 + CAND_CAP) * 4, sb = (size_t)ROWS * ns * 4;
    float *q = (float *)malloc(qb), *w = (float *)malloc(wb);
    float *wide = (float *)malloc(sb), *one = (float *)malloc(sb);
    uint8_t *k = (uint8_t *)calloc(1, kb);
    int32_t *cand = (int32_t *)malloc(cb);
    fill_q(q, spread); fill_keys(k, spread); fill_weights(w); fill_cand(cand);

    ds4_gpu_tensor *q_t = ds4_gpu_tensor_alloc(qb), *k_t = ds4_gpu_tensor_alloc(kb), *w_t = ds4_gpu_tensor_alloc(wb);
    ds4_gpu_tensor *c_t = ds4_gpu_tensor_alloc(cb), *s_t = ds4_gpu_tensor_alloc(sb);
    int ok = q_t && k_t && w_t && c_t && s_t &&
        ds4_gpu_tensor_write(q_t, 0, q, qb) && ds4_gpu_tensor_write(k_t, 0, k, kb) &&
        ds4_gpu_tensor_write(w_t, 0, w, wb) && ds4_gpu_tensor_write(c_t, 0, cand, cb);

    /* The prefill-width launch: the tensor-core kernel by default. */
    ok = ok && ds4_gpu_v41_indexer_score_tensor(s_t, q_t, k_t, w_t, use_cand ? c_t : NULL, CAND_BS, CAND_CAP,
                                                 ROWS, POS0, GROUPS, HEADS, DIM, RATIO, NULL) &&
         ds4_gpu_synchronize() && ds4_gpu_tensor_read(s_t, 0, wide, sb);

    /* The scalar kernel, one row per launch. */
    for (uint32_t r = 0; ok && r < ROWS; r++) {
        ds4_gpu_tensor *qv = ds4_gpu_tensor_view(q_t, (uint64_t)r * HEADS * DIM * 4, (uint64_t)HEADS * DIM * 4);
        ds4_gpu_tensor *wv = ds4_gpu_tensor_view(w_t, (uint64_t)r * HEADS * 4, (uint64_t)HEADS * 4);
        ds4_gpu_tensor *cv = ds4_gpu_tensor_view(c_t, (uint64_t)r * (1 + CAND_CAP) * 4, (uint64_t)(1 + CAND_CAP) * 4);
        ok = qv && wv && cv &&
            ds4_gpu_v41_indexer_score_tensor(s_t, qv, k_t, wv, use_cand ? cv : NULL, CAND_BS, CAND_CAP,
                                             1, POS0 + r, GROUPS, HEADS, DIM, RATIO, NULL) &&
            ds4_gpu_synchronize() && ds4_gpu_tensor_read(s_t, 0, one + (size_t)r * ns, (uint64_t)ns * 4);
        ds4_gpu_tensor_free(qv); ds4_gpu_tensor_free(wv); ds4_gpu_tensor_free(cv);
    }
    if (!ok) { printf("%-12s FAIL (launch)\n", name); return 1; }

    uint32_t finite = 0, masked = 0, differ = 0, bad = 0;
    float worst = 0.0f;
    for (uint32_t r = 0; r < ROWS; r++) {
        const float *a = wide + (size_t)r * ns, *b = one + (size_t)r * ns;
        float peak = 0.0f;
        for (uint32_t i = 0; i < ns; i++) { if (isfinite(b[i]) && fabsf(b[i]) > peak) { peak = fabsf(b[i]); } }

        for (uint32_t i = 0; i < ns; i++) {
            const int same = !memcmp(&a[i], &b[i], 4);
            if (!isfinite(b[i])) { masked++; bad += !same; continue; }
            finite++;
            if (same) { continue; }
            differ++;
            const float steps = fabsf(a[i] - b[i]) / (peak * ldexpf(1.0f, -8));
            if (steps > worst) { worst = steps; }
        }
    }
    const int exact = spread <= 4;
    const int close = worst <= WIDE_STEPS && (float)differ <= WIDE_SHARE * (float)finite;
    const int pass = !bad && finite && masked && (exact ? differ == 0 : close);
    printf("%-12s %s: %u scores, %u masked, %u differ, worst %.2f bf16 steps of the row peak\n", name, pass ? "PASS" : "FAIL",
           finite, masked, differ, (double)worst);

    ds4_gpu_tensor_free(q_t); ds4_gpu_tensor_free(k_t); ds4_gpu_tensor_free(w_t);
    ds4_gpu_tensor_free(c_t); ds4_gpu_tensor_free(s_t);
    free(q); free(w); free(wide); free(one); free(k); free(cand);
    return !pass;
}

/* Compare every index and every candidate entry, including padding.
 * Replay a single captured kernel with several packed row strides. */
static int visible_case(uint32_t n, uint32_t ratio, bool graph) {
    constexpr uint32_t limit = 512, blocks = 64, bs = 8;
    const uint32_t cap = ratio * limit - n;
    const size_t ib = n * limit * sizeof(int32_t), cb = n * (1 + blocks) * sizeof(int32_t);
    ds4_gpu_tensor *idx = ds4_gpu_tensor_alloc(ib), *cand = ds4_gpu_tensor_alloc(cb);
    ds4_gpu_tensor *scores = ds4_gpu_tensor_alloc(ib), *pos = ds4_gpu_tensor_alloc(sizeof(int32_t));
    bool ok = idx && cand && scores && pos;
    void *exec = NULL;
    if (graph && ok) {
        if (!ds4_gpu_decode_graph_capture_begin()) ok = false;
        else {
            ok = ds4_gpu_v41_visible_index_tensor(idx, cand, n, cap, ratio, limit, bs, blocks, pos);
            exec = ds4_gpu_decode_graph_capture_end();
            ok = ok && exec;
        }
    }
    std::vector<float> score(n * limit);
    std::vector<int32_t> ref(n * limit), actual(n * limit), lists(n * (1 + blocks)), got(lists.size());
    uint32_t checked = 0;
    const uint32_t positions[] = {0u, cap ? 1u : 0u, cap / 2, cap ? cap - 1 : 0u, cap};
    for (uint32_t start : positions) {
        if (!ok) break;
        const uint32_t groups = (start + n) / ratio;
        for (uint32_t i = 0; i < n; i++) {
            const uint32_t visible = (start + i + 1) / ratio;
            for (uint32_t j = 0; j < groups; j++)
                score[i * groups + j] = j < visible ? (float)((int)(rnd() % 9) - 4) : -INFINITY;
        }
        auto reset = [&]() {
            std::fill(actual.begin(), actual.end(), -7);
            std::fill(got.begin(), got.end(), -7);
            return ds4_gpu_tensor_write(idx, 0, actual.data(), ib) && ds4_gpu_tensor_write(cand, 0, got.data(), cb);
        };
        ok = reset() && ds4_gpu_tensor_write(scores, 0, score.data(), ib) &&
             ds4_gpu_tensor_write(pos, 0, &start, sizeof start);
        if (ok && groups)
            ok = ds4_gpu_v41_candidate_blocks_tensor(cand, scores, n, start, groups, ratio, blocks, bs, NULL) &&
                 ds4_gpu_v41_indexer_topk_tensor(idx, scores, n, groups, groups, ratio, NULL, NULL, 0, 0);
        ok = ok && ds4_gpu_synchronize() && ds4_gpu_tensor_read(idx, 0, ref.data(), ib) &&
             ds4_gpu_tensor_read(cand, 0, lists.data(), cb) && reset() && ds4_gpu_synchronize();
        if (!groups) lists[0] = 0;
        ok = ok && (graph ? ds4_gpu_decode_graph_launch(exec) :
                   ds4_gpu_v41_visible_index_tensor(idx, cand, n, start, ratio, limit, bs, blocks, NULL)) &&
             ds4_gpu_synchronize() && ds4_gpu_tensor_read(idx, 0, actual.data(), ib) &&
             ds4_gpu_tensor_read(cand, 0, got.data(), cb) && ref == actual && lists == got;
        // Later layers consume the emitted candidate list. With no pruning
        // the compact scores have the same stride as the dense scores.
        if (ok && groups) {
            std::fill(actual.begin(), actual.end(), -7);
            ok = ds4_gpu_tensor_write(idx, 0, actual.data(), ib) &&
                 ds4_gpu_v41_indexer_topk_tensor(idx, scores, n, groups, groups, ratio, NULL, cand, bs, blocks) &&
                 ds4_gpu_synchronize() && ds4_gpu_tensor_read(idx, 0, actual.data(), ib) && ref == actual;
        }
        if (ok) checked++;
    }
    ok = ok && !ds4_gpu_v41_visible_index_tensor(idx, cand, n, cap + 1, ratio, limit, bs, blocks, graph ? pos : NULL) &&
         !ds4_gpu_v41_visible_index_tensor(idx, cand, n, cap, ratio, limit, bs, blocks - 1, NULL) &&
         !ds4_gpu_v41_visible_index_tensor(idx, cand, n, cap, 0, limit, bs, blocks, NULL);
    if (exec) ds4_gpu_decode_graph_free(exec);
    ds4_gpu_tensor_free(idx); ds4_gpu_tensor_free(cand);
    ds4_gpu_tensor_free(scores); ds4_gpu_tensor_free(pos);
    printf("visible ratio=%u n=%u graph=%d checked=%u %s\n", ratio, n, (int)graph, checked, ok ? "PASS" : "FAIL");
    return !ok;
}

// A visible key with an invalid score breaks the dense-prefix assumption.
// This is why the unscored shortcut must be opt-in.
static int filtered_scores(void) {
    const float score[] = {0.f, NAN, -INFINITY, 1.f};
    const int32_t expected[] = {0, 3, -1, -1};
    int32_t got[4];
    ds4_gpu_tensor *idx = ds4_gpu_tensor_alloc(sizeof got), *s = ds4_gpu_tensor_alloc(sizeof score);
    bool ok = idx && s && ds4_gpu_tensor_write(s, 0, score, sizeof score) &&
              ds4_gpu_v41_indexer_topk_tensor(idx, s, 1, 4, 4, 1, NULL, NULL, 0, 0) &&
              ds4_gpu_synchronize() && ds4_gpu_tensor_read(idx, 0, got, sizeof got) &&
              !memcmp(expected, got, sizeof expected);
    ds4_gpu_tensor_free(idx);
    ds4_gpu_tensor_free(s);
    printf("filtered scores %s\n", ok ? "PASS" : "FAIL");
    return !ok;
}

// The 1214 layer-20 selector keeps 2048 blocks of eight. Even below
// capacity, a fully invalid older block can make the mapping nonidentity.
static int candidate_boundary(uint32_t n, bool graph) {
    constexpr uint32_t bs = 8, blocks = 2048, limit = bs * blocks;
    std::vector<float> scores(n * (limit + 1));
    std::vector<int32_t> got(n * (1 + blocks));
    const size_t bytes = got.size() * sizeof(int32_t);
    auto *list = ds4_gpu_tensor_alloc(bytes);
    auto *src = ds4_gpu_tensor_alloc(scores.size() * sizeof(float));
    auto *pos = ds4_gpu_tensor_alloc(sizeof(int32_t));
    void *exec = NULL;
    bool ok = list && src && pos && ds4_gpu_v41_candidate_scratch_prepare(n, blocks + 1);
    if (ok && graph) {
        if (!ds4_gpu_decode_graph_capture_begin()) ok = false;
        else {
            ok = ds4_gpu_v41_candidate_blocks_tensor(list, src, n, limit + 1 - n, limit + 1, 1, blocks, bs, pos);
            exec = ds4_gpu_decode_graph_capture_end();
            ok = ok && exec;
        }
    }
    unsigned checked = 0;
    for (uint32_t end : {8192u, limit - 1, limit, limit + 1}) {
        const uint32_t start = end - n;
        for (float missing : {1.f, -INFINITY, NAN}) {
            const bool hole = missing != 1.f;
            if (!ok) break;
            std::fill(scores.begin(), scores.end(), -INFINITY);
            for (uint32_t i = 0; i < n; ++i) {
                const uint32_t visible = start + i + 1;
                float *row = scores.data() + i * end;
                std::fill(row, row + visible, 1.f);
                if (hole) {
                    std::fill(row + bs, row + 2 * bs, missing);
                    // Even an invalid newest block must remain pinned.
                    std::fill(row + ((visible - 1) / bs) * bs, row + visible, -INFINITY);
                }
            }
            ok = ds4_gpu_tensor_write(pos, 0, &start, sizeof start) &&
                 ds4_gpu_tensor_write(src, 0, scores.data(), n * end * sizeof(float)) &&
                 (graph ? ds4_gpu_decode_graph_launch(exec) :
                  ds4_gpu_v41_candidate_blocks_tensor(list, src, n, start, end, 1, blocks, bs, NULL)) &&
                 ds4_gpu_synchronize() && ds4_gpu_tensor_read(list, 0, got.data(), bytes);
            for (uint32_t i = 0; ok && i < n; ++i) {
                const uint32_t newest = (start + i) / bs;
                const int32_t *row = got.data() + i * (blocks + 1);
                // Ties take the earliest blocks, reserving one for newest.
                unsigned count = 0;
                for (uint32_t b = 0; b < newest && count < blocks - 1; ++b) {
                    if (hole && b == 1) continue;
                    if (row[++count] != (int32_t)b) {
                        fprintf(stderr, "end=%u hole=%d row=%u count=%d at %u expected=%u actual=%d\n",
                                end, (int)hole, i, row[0], count, b, row[count]);
                        ok = false;
                        break;
                    }
                }
                if (!ok) break;
                ++count;
                ok = ok && row[count] == (int32_t)newest && row[0] == (int32_t)count;
                if (ok) ++checked;
            }
        }
    }
    if (exec) ds4_gpu_decode_graph_free(exec);
    ds4_gpu_tensor_free(list);
    ds4_gpu_tensor_free(src);
    ds4_gpu_tensor_free(pos);
    fprintf(stderr, "candidate boundary n=%u graph=%d rows=%u %s\n", n, (int)graph, checked, ok ? "PASS" : "FAIL");
    return !ok;
}

// Independent CPU selection for long score rows. Count and order must
// survive repeated keys across warp boundaries and compact-list remapping.
static int check_topk(uint32_t ng, bool compact) {
    constexpr uint32_t n = 5, bs = 8, blocks = 2048, k = 512;
    const uint32_t width = compact ? blocks * bs : ng;
    std::vector<float> scores(n * width, -INFINITY);
    std::vector<int32_t> lists(n * (1 + blocks)), expected(n * k, -1), got(n * k);
    for (uint32_t i = 0; i < n; ++i) {
        float *s = scores.data() + i * width;
        int32_t *cl = lists.data() + i * (1 + blocks);
        cl[0] = blocks - i;
        for (int j = 0; j < cl[0]; ++j) cl[1 + j] = 2 * j;
        std::vector<uint32_t> valid;
        const uint32_t live = compact ? bs * cl[0] : width;
        for (uint32_t j = 0; j < live; ++j) {
            switch (i) {
            case 0: break; // all masked
            case 1: s[j] = (j % 3 == 0) ? NAN : 1.f; break;
            case 2: if (j < k - 1) s[j] = -2.f; break;
            case 3: s[j] = j % 37 == 0 ? INFINITY : (float)((int)(rnd() % 17) - 8); break;
            case 4: s[j] = (float)rnd(); break;
            }
            if (s[j] > -INFINITY) valid.push_back(j);
        }
        const size_t take = std::min<size_t>(k, valid.size());
        std::partial_sort(valid.begin(), valid.begin() + take, valid.end(), [s](uint32_t a, uint32_t b) {
            return s[a] == s[b] ? a < b : s[a] > s[b];
        });
        std::sort(valid.begin(), valid.begin() + take);
        for (size_t t = 0; t < take; ++t) {
            const uint32_t j = valid[t];
            expected[i * k + t] = compact ? cl[1 + j / bs] * bs + j % bs : j;
        }
    }
    const size_t sb = scores.size() * sizeof(float), lb = lists.size() * sizeof(int32_t);
    const size_t ib = got.size() * sizeof(int32_t);
    auto *src = ds4_gpu_tensor_alloc(sb), *idx = ds4_gpu_tensor_alloc(ib);
    auto *list = compact ? ds4_gpu_tensor_alloc(lb) : NULL;
    bool ok = src && idx && (!compact || (list && ds4_gpu_tensor_write(list, 0, lists.data(), lb))) &&
              ds4_gpu_tensor_write(src, 0, scores.data(), sb) &&
              ds4_gpu_v41_indexer_topk_tensor(idx, src, n, ng, k, 1, NULL, list, bs, blocks) &&
              ds4_gpu_synchronize() && ds4_gpu_tensor_read(idx, 0, got.data(), ib) && got == expected;
    ds4_gpu_tensor_free(src);
    ds4_gpu_tensor_free(idx);
    if (list) ds4_gpu_tensor_free(list);
    printf("topk groups=%u compact=%d %s\n", ng, (int)compact, ok ? "PASS" : "FAIL");
    return !ok;
}

int main(void) {
    if (!ds4_gpu_init()) { fprintf(stderr, "test_ds41_indexer: ds4_gpu_init failed\n"); return 2; }
    int fail = 0;
    fail |= run_case("near", 4, 0);
    fail |= run_case("near+list", 4, 1);
    fail |= run_case("wide", 24, 0);
    fail |= run_case("wide+list", 24, 1);
    fail |= filtered_scores();
    for (uint32_t ng : {512u, 513u, 8193u, 16385u, 65536u, 1048576u}) {
        fail |= check_topk(ng, false);
        if (ng >= 32768u) fail |= check_topk(ng, true);
    }
    fail |= candidate_boundary(6, false);
    fail |= candidate_boundary(6, true);
    fail |= candidate_boundary(65, false); // earlier rows can have fewer than 2048 visible blocks
    for (uint32_t ratio = 1; ratio <= 2; ratio++) {
        for (uint32_t n = 1; n <= 6; n++) {
            fail |= visible_case(n, ratio, false);
            fail |= visible_case(n, ratio, true);
        }
        fail |= visible_case(65, ratio, false);
        fail |= visible_case(512, ratio, false);
    }
    printf("DS41 indexer score: %s\n", fail ? "FAIL" : "PASS");
    ds4_gpu_cleanup();
    return fail;
}
