/* Exercise Windows feed ownership and cached suffix sizing without a GPU.
 * The boundary driver supplies the production feed and sizing functions.
 * Stub the memory query, allocations, workspace teardown and cache hint. */
#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../ds41_forward.h"

#define DS4_VARIANT_V41 41u
#define DS4_MODEL_VARIANT DS4_VARIANT_V41
#define DS4_V41_MAX_ENGRAM DS41_MAX_ENGRAM
#define DS4_V41_CHUNK 2048u
typedef int ds4_gpu_tensor;
static int released_bases;
static void ds4_gpu_tensor_free(ds4_gpu_tensor *t) { assert(t); ++released_bases; }
typedef struct {
    ds4_v41_feed *v41_idle_feed;
    ds4_gpu_tensor *v41_idle_q, *v41_idle_o;
    double v41_attn_expires;
    struct { struct { int main_proj, markov_embd, confidence; } v41_towers; } weights;
} ds4_engine;
typedef struct {
    bool replay;
    float loop_cd;
    uint32_t lora_passes;
    uint32_t ctx, n_engram, engram_max_ngram, engram_heads, engram_head_dim;
    uint32_t mtp_towers, mtp_block, n_mtp_target;
    uint32_t candidate_topk_blocks, candidate_block_size, is_kv_source[40];
} ds4_v41_cfg;
static ds4_v41_cfg g_ds4_v41 = { .ctx = 1024, .n_engram = 2, .engram_max_ngram = 2,
                .engram_heads = 1, .engram_head_dim = 32 };

typedef struct { uint32_t dwLength; uint64_t ullAvailPhys; } MEMORYSTATUSEX;
static int pins, freed, upload_releases;
static void ds4_gpu_v41_release_upload_buffers(void) { upload_releases++; }
static double clock_seconds;
static double now_sec(void) { return clock_seconds; }
static uint64_t available_mb = 4096;
static int GlobalMemoryStatusEx(MEMORYSTATUSEX *out) {
    assert(out->dwLength == sizeof *out);
    out->ullAvailPhys = available_mb << 20;
    return available_mb != 0;
}
static int v41_dspark_mode(void) { return 0; }
static void *ds4_gpu_host_alloc(size_t n) { pins++; return calloc(1, n); }
static void ds4_gpu_host_free(void *p) { pins--; free(p); }
static void v41_workspace_free(void *ptr) { if (ptr) freed++; }

/* Force a mismatch between the read-only prediction and the actual restore. */
#define DS4_MTP_MAX_BLOCK 8u
typedef struct {
    uint32_t cap_tok, ctx, head_last_only;
    ds4_gpu_tensor *q, *o;
    const ds41_engram_feed *efeed;
} ds4_v41_state;
static uint32_t predicted;
static ds4_engine *fallback_owner;
static int g_v41_kvreuse_last_reused, released, fail_alloc;
uint32_t v41_kvreuse_peek(const int32_t *prompt, uint32_t np, const uint64_t *sig) {
    return predicted;
}
static void v41_state_free(ds4_v41_state *st) {
    released++;
    memset(st, 0, sizeof *st);
}
static bool v41_state_alloc(ds4_v41_state *st, uint32_t cap, uint32_t ctx, uint32_t logits, ds4_engine *reuse) {
    assert(logits == DS4_MTP_MAX_BLOCK + 2u && !st->cap_tok);
    fallback_owner = reuse;
    if (fail_alloc) return false;
    st->cap_tok = cap;
    st->ctx = ctx;
    return true;
}

/* 1214 hVQ shape for the native admission account. */
#include "../ds41_kvfmt.h"
#define DS4_N_LAYER 40u
#define V41_LOOP_WIDTH 4u
#define V41_LORA_TMP 520u
#define DS4_N_HEAD_DIM 512u
#define DS4_N_HEAD 64u
#define DS4_N_EMBD 5120u
#define DS4_N_LORA_Q 1280u
#define DS4_N_LORA_O 1024u
#define DS4_N_OUT_GROUP 8u
#define DS4_N_INDEXER_HEAD 32u
#define DS4_N_INDEXER_HEAD_DIM 128u
#define DS4_N_INDEXER_TOP_K 512u
#define DS4_N_SWA 128u
#define DS4_N_FF_EXP 2304u
#define DS4_N_HC 4u
#define DS4_N_EXPERT 384u
#define DS4_N_EXPERT_USED 6u
#define DS4_N_VOCAB 129280u
static uint32_t ds4_layer_compress_ratio(uint32_t il) { return il < 20 ? 2 : 1; }

#define _WIN32
#include "ds41_workspace.inc"

static void test_admission(void) {
    const ds4_v41_cfg saved = g_ds4_v41;
    ds4_engine e = {0};
    g_ds4_v41 = (ds4_v41_cfg){ .ctx = 1048576, .n_engram = 2, .engram_max_ngram = 4,
        .engram_heads = 8, .engram_head_dim = 256, .mtp_towers = 3, .mtp_block = 5,
        .n_mtp_target = 3, .candidate_topk_blocks = 2048, .candidate_block_size = 8,
        .is_kv_source = {[2]=1, [8]=1, [14]=1, [20]=1} };
    unsetenv("DS41_N1X_CHUNK");
    const uint64_t stock = v41_prefill_peak(&e, 2048, 8192);
    const uint64_t windows = 4ull * (DS4_N_SWA + 2048) * DS4_N_HEAD_DIM * sizeof(float);
    g_ds4_v41.replay = true;
    assert(v41_prefill_peak(&e, 2048, 8192) == stock + windows);
    g_ds4_v41.loop_cd = 0.15f;
    assert(v41_prefill_peak(&e, 2048, 8192) == stock + windows +
           2048ull * DS4_N_HC * DS4_N_EMBD * sizeof(float));
    g_ds4_v41.replay = false;
    g_ds4_v41.lora_passes = 3;
    assert(v41_window_count() == 64);
    assert(v41_prefill_peak(&e, 2048, 8192) == stock + windows * 6 +
           2048ull * (2 * DS4_N_HC * DS4_N_EMBD + DS4_N_HC + V41_LORA_TMP) * sizeof(float));
    g_ds4_v41.lora_passes = 2;
    assert(v41_window_count() == 52);
    g_ds4_v41.lora_passes = 0;
    g_ds4_v41.loop_cd = 0;
    assert(v41_pressure_cap(2048, 3000) == 2048);
    setenv("DS41_N1X_CHUNK", "auto", 1);
    assert(v41_pressure_cap(2048, 0) == 2048);
    assert(v41_pressure_cap(2048, 5119) == 512);
    assert(v41_pressure_cap(2048, 5120) == 1024);
    assert(v41_pressure_cap(2048, 5632) == 2048);
    assert(v41_pressure_cap(17, 3000) == 17);
    setenv("DS41_N1X_CHUNK", "2048", 1);
    assert(v41_pressure_cap(2048, 3000) == 2048);
    unsetenv("DS41_N1X_CHUNK");
    unsetenv("DS41_N1X_PACK_O");
    setenv("DS41_N1X_PACK_Q", "1", 1);
    setenv("DS41_N1X_GRAPH_REUSE", "1", 1);
    assert(v41_request_ctx(8291, 10) == 8311);
    assert(v41_request_ctx(8291, -1) == 8301);
    assert(v41_request_ctx(8291, 0) == 8301);
    assert(v41_request_ctx(8291, INT32_MAX) == g_ds4_v41.ctx);
    for (int n = 1; n < 2048; ++n)
        assert(ds4_v41_text_prefill_bytes(&e, n, 1) == ds4_v41_prefill_bytes(&e, n));
    setenv("DS41_N1X_CHUNK", "512", 1);
    assert(ds4_v41_text_prefill_bytes(&e, 8291, 10) == ds4_v41_prefill_bytes(&e, 8291));
    setenv("DS41_N1X_CHUNK", "1024", 1);
    assert(ds4_v41_text_prefill_bytes(&e, 8291, 10) == ds4_v41_prefill_bytes(&e, 8291));
    unsetenv("DS41_N1X_CHUNK");
    const int lengths[] = {2048, 2327, 8291, 16384, 17252, 65536, 262144, 1048575};
    for (unsigned i = 0; i < sizeof lengths / sizeof lengths[0]; ++i) {
        const int n = lengths[i];
        const int predict = n == 2327 ? 256 : 10;
        const uint32_t cap = v41_gen_cap(&e, n), ctx = v41_request_ctx(n, predict);
        const uint64_t full = ds4_v41_prefill_bytes(&e, n);
        const uint64_t bounded = ds4_v41_text_prefill_bytes(&e, n, predict);
        /* All allocations outside the position-dependent cache still cover
         * the full cold path, even if the optimistic restore below fails. */
        assert(full - v41_bytes_kv(g_ds4_v41.ctx, cap) == bounded - v41_bytes_kv(ctx, cap));
        assert(ds4_v41_text_prefill_bytes(&e, n, INT32_MAX) == full);
        if (n == 2327) {
            /* Replay the available memory recorded on a cold request. */
            assert(ctx == 2593 && (full >> 20) == 2446);
            assert((bounded >> 20) == 1544);
            assert(2 * (bounded >> 20) <= 4585 && 2 * (full >> 20) > 4585);
        }
        if (n == 8291) {
            assert((full >> 20) == 2452);
            assert(2 * (bounded >> 20) <= 4691 && 2 * (full >> 20) > 4782);
        }
        printf("admission n=%d cap=%u ctx=%u kv=%.3f MiB full=%.3f MiB bounded=%.3f MiB\n",
               n, cap, ctx, v41_bytes_kv(ctx, cap)/1048576., full/1048576., bounded/1048576.);
    }
    g_ds4_v41 = saved;
}

static void test_suffix(void) {
    const uint32_t np = 8192, cap = 2048;
    predicted = np;
    unsetenv("DS41_N1X_SUFFIX");
    assert(v41_suffix_cap(NULL, np, cap) == cap);
    setenv("DS41_N1X_SUFFIX", "1", 1);
    assert(v41_suffix_cap(NULL, np, cap) == 64);
    assert(v41_suffix_cap(NULL, 32, 32) == 32);
    for (uint32_t n = 0; n <= np; ++n) {
        predicted = np - n;
        uint32_t rows = v41_suffix_cap(NULL, np, cap);
        assert(rows >= 64 && rows <= cap && rows % 64 == 0);
        if (n >= cap) assert(rows == cap);
        else assert(rows >= n && (n == 0 || rows - n < 64));
    }
    predicted = 1;
    assert(v41_suffix_cap(NULL, 66, 66) == 66);
    predicted = np + 1;
    assert(v41_suffix_cap(NULL, np, cap) == cap);
    predicted = 0;
    assert(v41_suffix_cap(NULL, np, cap) == cap);
    ds41_engram_feed feed = {0};
    ds4_v41_state st = { .cap_tok = 64, .ctx = np + 128, .head_last_only = 1, .efeed = &feed };
    uint32_t reused = np - 64;
    assert(v41_suffix_fit(&st, cap, np, &reused, NULL) && !released && reused == np - 64);
    /* Restore found a shorter prefix. The compact allocation is discarded. */
    ds4_engine owner = {0};
    reused--;
    g_v41_kvreuse_last_reused = (int)reused;
    assert(v41_suffix_fit(&st, cap, np, &reused, &owner) && released == 1);
    assert(fallback_owner == &owner);
    assert(!reused && !g_v41_kvreuse_last_reused && st.cap_tok == cap);
    assert(st.ctx == np + 128 && st.head_last_only && st.efeed == &feed);
    st.cap_tok = 64;
    assert(v41_suffix_fit(&st, cap, np, &reused, NULL) && released == 2 && st.cap_tok == cap);
    st.cap_tok = 64;
    fail_alloc = 1;
    assert(!v41_suffix_fit(&st, cap, np, &reused, NULL) && released == 3 && !st.cap_tok);
}

static int rows(uint32_t pos, const int *ids, int n, uint8_t *const *dst, void *ud) {
    return *(int *)ud;
}
static int wait_rows(int k, void *ud) { return *(int *)ud; }
static ds4_v41_feed *open_feed(ds4_engine *e, unsigned np, int *cookie) {
    return ds4_v41_feed_open(e, np, rows, cookie, wait_rows, cookie, NULL, NULL);
}

static void test_attention(void) {
    ds4_engine a = {0}, b = {0};
    ds4_gpu_tensor q, o;
    ds4_v41_state st = { .cap_tok = DS4_V41_CHUNK, .q = &q, .o = &o };
    clock_seconds = 10;
    available_mb = 4095;
    v41_attn_park(&a, &st);
    assert(!a.v41_idle_q && st.q == &q);
    available_mb = 4096;
    st.cap_tok = 1024;
    v41_attn_park(&a, &st);
    assert(!a.v41_idle_q && st.q == &q);
    st.cap_tok = DS4_V41_CHUNK;
    st.o = NULL;
    v41_attn_park(&a, &st);
    assert(!a.v41_idle_q && st.q == &q);
    st.o = &o;
    v41_attn_park(&a, &st);
    assert(!st.q && !st.o && a.v41_idle_q == &q && a.v41_idle_o == &o);
    v41_attn_take(&b, &st);
    assert(!st.q && !st.o);
    clock_seconds += 4;
    /* A cached suffix cannot replace the full pair or extend its lease. */
    ds4_gpu_tensor sq, so;
    ds4_v41_state small = { .cap_tok = 64, .q = &sq, .o = &so };
    v41_attn_park(&a, &small);
    assert(small.q == &sq && small.o == &so && a.v41_idle_q == &q && a.v41_idle_o == &o);
    assert(ds4_v41_idle_wait_ms(&a) == 1001);
    v41_attn_take(&a, &st);
    assert(st.q == &q && st.o == &o && !ds4_v41_idle_wait_ms(&a));
    v41_attn_park(&a, &st);
    clock_seconds += 5;
    v41_attn_take(&a, &st);
    assert(!st.q && !st.o && released_bases == 2 && !ds4_v41_trim_attention(&a));
    /* A late loss of headroom, a failed memory query, and recovery. */
    for (int i = 0; i < 3; ++i) {
        available_mb = 4585;
        st.q = &q; st.o = &o;
        v41_attn_park(&a, &st);
        assert(a.v41_idle_q == &q);
        if (i < 2) {
            available_mb = i ? 0 : 3087;
            v41_attn_take(&a, &st);
        } else {
            assert(ds4_v41_trim_attention(&a));
        }
        assert(!st.q && !st.o && !a.v41_idle_q && !a.v41_idle_o);
    }
    assert(released_bases == 8);
    st.q = &q; st.o = &o;
    v41_attn_park(&a, &st);
    int cookie = 1;
    ds4_v41_feed *f = open_feed(&a, 16, &cookie);
    assert(f && released_bases == 10 && !a.v41_idle_q);
    ds4_v41_feed_close(f);
    clock_seconds = 0;
    available_mb = 4096;
}

int main(void) {
    test_admission();
    test_suffix();
    ds4_engine a = {0}, b = {0};
    int old = 1, next = 2;
    unsetenv("DS41_N1X_GRAPH_REUSE");
    unsetenv("DS41_N1X_GRAPH_RESERVE_MB");
    unsetenv("DS41_N1X_GRAPH_IDLE_SEC");
    test_attention();
    assert(v41_feed_cap(&a, 9) == 9);
    setenv("DS41_N1X_GRAPH_REUSE", "1", 1);
    assert(v41_feed_cap(&a, 8) == 8 && v41_feed_cap(&a, 9) == 64);
    assert(v41_feed_cap(&a, 64) == 64 && v41_feed_cap(&a, 65) == 65);
    /* Sampling and disabled DSpark use an ordinary state. A nine-token
     * prompt with one output token cannot fit a 64-row state. */
    assert(v41_gen_cap(&a, 9) == 9);
    ds4_v41_feed *f = open_feed(&a, 64, &old);
    assert(f && pins == 3);
    f->workspace = &a;
    f->feed.graph_seq = f->feed.flags[0] = 42;
    assert(upload_releases == 0);
    ds4_v41_feed_finish(f);
    assert(upload_releases == 1);
    assert(a.v41_idle_feed == f && !f->fn && !f->ud && !f->wait_fn && !f->wait_ud);
    assert(ds4_v41_idle_wait_ms(&a) == 5000 && !ds4_v41_idle_wait_ms(&b));

    ds4_v41_feed *other = open_feed(&b, 9, &next);
    assert(other && !other->workspace && pins == 6 && a.v41_idle_feed == f);
    ds4_v41_feed_close(other);
    assert(open_feed(&a, 9, &next) == f && !a.v41_idle_feed);
    assert(!ds4_v41_idle_wait_ms(&a) && pins == 3);
    assert(!f->feed.graph_seq && !f->feed.flags[0] && f->workspace == &a);
    assert(f->feed.prepare(0, NULL, 0, f->feed.ud) == next);
    assert(f->feed.wait(0, f->feed.ud) == next);
    ds4_v41_feed_finish(f);

    /* Pressure can arrive after a successful return. Checkout must drop it. */
    available_mb = 4095;
    f = open_feed(&a, 64, &old);
    assert(f && !f->workspace && freed == 1 && pins == 3);
    f->workspace = &b;
    ds4_v41_feed_finish(f);
    assert(!a.v41_idle_feed && freed == 2 && !pins);
    available_mb = 4096;
    f = open_feed(&a, 64, &next);
    f->workspace = &a;
    ds4_v41_feed_finish(f);
    clock_seconds = 300;
    assert(ds4_v41_idle_wait_ms(&a) == 5000 && freed == 2);
    available_mb = 4095;
    assert(!ds4_v41_idle_wait_ms(&a) && !a.v41_idle_feed && !pins && freed == 3);
    assert(!ds4_v41_idle_wait_ms(&a) && freed == 3);
    available_mb = 4096;
    setenv("DS41_N1X_GRAPH_IDLE_SEC", "7", 1);
    f = open_feed(&a, 64, &next);
    f->workspace = &a;
    ds4_v41_feed_finish(f);
    clock_seconds += 5;
    assert(ds4_v41_idle_wait_ms(&a) >= 2000 && ds4_v41_idle_wait_ms(&a) <= 2001);
    assert(open_feed(&a, 9, &old) == f && f->workspace == &a);
    ds4_v41_feed_finish(f);
    clock_seconds += 2;
    assert(ds4_v41_idle_wait_ms(&a) == 5000 && pins == 3);
    clock_seconds += 5;
    assert(!ds4_v41_idle_wait_ms(&a) && !a.v41_idle_feed && !pins && freed == 4);
    f = open_feed(&a, 64, &next);
    f->workspace = &a;
    ds4_v41_feed_finish(f);
    clock_seconds += 7;
    f = open_feed(&a, 64, &old);
    assert(f && !f->workspace && freed == 5);
    ds4_v41_feed_close(f);
    assert(!pins);
    available_mb = 0;
    assert(!v41_workspace_room(false));
    puts("V4.1 engine-owned workspace gate passed");
    return 0;
}
