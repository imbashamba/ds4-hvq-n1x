/* The production generate/forward/feed functions run unchanged. Bounded host
 * tensors replace CUDA, and a deterministic rejection keeps every frontier
 * reachable without numerical inference or a model fixture. */
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include "../ds4_gpu.h"
#include "../ds41_forward.h"

#define DS4_VARIANT_V41 41u
#define DS4_MODEL_VARIANT DS4_VARIANT_V41
#define DS4_V41_CHUNK 2048u
#define DS4_MTP_MAX_BLOCK 8u
#define DS4_V41_DRAFT_GROWS 8u
#define DS4_MAX_LAYER 2u
#define DS4_MTP_MAX_TOWERS 2u
#define DS4_V41_MAX_ENGRAM DS41_MAX_ENGRAM
#define DS4_N_HC 4u
#define DS4_N_SWA 8u
#define DS4_N_VOCAB 4u
#define DS4_N_LAYER 2u
static uint32_t v41_window_count(void) { return DS4_N_LAYER; }
static uint32_t head_dim = 8, q_rank = 1280;
#define DS4_N_HEAD_DIM head_dim
#define DS4_N_LORA_Q q_rank
#define DS4_N_INDEXER_HEAD 32u
#define DS4_N_INDEXER_HEAD_DIM 128u
static uint32_t embed = 8, heads = 1, ff_width = 8;
#define DS4_N_EMBD embed
#define DS4_N_HEAD heads
#define DS4_N_FF_EXP ff_width
#define DS4_V41_CKV_BYTES 32u
#define DS4_V41_IDXK_BYTES 32u

typedef struct { int unused; } ds4_tensor;
typedef struct {
    struct {
        struct { const ds4_tensor *main_proj, *markov_embd, *confidence; } v41_towers;
    } weights;
} ds4_engine;
struct ds4_gpu_tensor { uint64_t bytes; unsigned char *data; bool view; };
#include "ds41_boundary_types.inc"

static struct {
    uint32_t ctx, n_engram, engram_max_ngram, engram_heads, engram_head_dim;
    uint32_t mtp_towers, mtp_block, n_mtp_target;
    uint8_t is_kv_source[DS4_MAX_LAYER];
} g_ds4_v41;
static ds4_decode_sampling g_decode_sampling;
int g_ds4_v41_prof, g_ds4_v41_emit_trace;
static int g_ds4_v41_decoder_full;
static int g_v41_last_spec_rounds, g_v41_last_spec_off, g_v41_last_spec_acc;
static int g_v41_last_decode_steps, g_mixed;
static int (*g_v41_progress)(void *, const char *, int, int);
static void *g_v41_progress_ud;
static int g_spec, g_pad_state, g_emitted, g_expected, g_body_calls;
static int g_graph, g_graph_pending, g_launches, g_waits;
static uint32_t g_run_np;   /* the prompt length of the run in flight (the graph's warm-up edge) */
static uint32_t g_snap_past, g_alloc_cap, g_peak_block;
static uint32_t g_vision_first;
static int g_vision_calls;

static void *xmalloc(size_t bytes) { return malloc(bytes); }
static void *xmalloc_zeroed(size_t n, size_t size) { return calloc(n, size); }
static double now_sec(void) { return (double)clock() / CLOCKS_PER_SEC; }
ds4_gpu_tensor *ds4_gpu_tensor_alloc(uint64_t bytes) {
    ds4_gpu_tensor *t = calloc(1, sizeof *t);
    if (t) { t->bytes = bytes; t->data = calloc(1, (size_t)bytes); }
    return t;
}
static int view_fail, views;
ds4_gpu_tensor *ds4_gpu_tensor_view(const ds4_gpu_tensor *base, uint64_t offset, uint64_t bytes) {
    if (!base || offset > base->bytes || bytes > base->bytes - offset || views + 1 == view_fail) return NULL;
    ds4_gpu_tensor *t = malloc(sizeof *t);
    if (t) { *t = (ds4_gpu_tensor){bytes, base->data + offset, true}; views++; }
    return t;
}
void ds4_gpu_tensor_free(ds4_gpu_tensor *t) {
    if (!t) return;
    if (t->view) views--;
    else free(t->data);
    free(t);
}
int ds4_gpu_tensor_write(ds4_gpu_tensor *t, uint64_t offset, const void *src, uint64_t bytes) {
    if (!t || offset > t->bytes || bytes > t->bytes - offset) { return 0; }
    memcpy(t->data + offset, src, (size_t)bytes);
    return 1;
}
int ds4_gpu_tensor_read(const ds4_gpu_tensor *t, uint64_t offset, void *dst, uint64_t bytes) {
    if (!t || offset > t->bytes || bytes > t->bytes - offset) { return 0; }
    memcpy(dst, t->data + offset, (size_t)bytes);
    return 1;
}
const void *ds4_gpu_tensor_ptr(const ds4_gpu_tensor *t) { return t ? t->data : NULL; }
void *ds4_gpu_host_alloc(uint64_t bytes) { return calloc(1, (size_t)bytes); }
void ds4_gpu_host_free(void *ptr) { free(ptr); }
int ds4_gpu_begin_commands(void) { return 1; }
int ds4_gpu_end_commands(void) { return 1; }
int ds4_gpu_synchronize(void) { return 1; }
int ds4_gpu_tensor_fill_f32(ds4_gpu_tensor *t, float value, uint64_t n) {
    if (!t || n > t->bytes / 4u) { return 0; }
    for (uint64_t i = 0; i < n; i++) { ((float *)t->data)[i] = value; }
    return 1;
}

static void v41_alloc_dense(ds4_v41_state *st, uint32_t cap, uint32_t rows, bool *ok) {
    g_alloc_cap = cap;
    /* Padding only isolates the second, independently undersized feed buffer. */
    st->cap_tok = g_pad_state && cap < 6u ? 6u : cap;
    st->tok = ds4_gpu_tensor_alloc(st->cap_tok * 4u);
    st->pos = ds4_gpu_tensor_alloc(st->cap_tok * 4u);
    st->vrows = ds4_gpu_tensor_alloc(st->cap_tok * 4u);
    st->pre_mix = ds4_gpu_tensor_alloc(st->cap_tok * DS4_N_HC * 4u);
    st->logits = ds4_gpu_tensor_alloc((uint64_t)rows * DS4_N_VOCAB * 4u);
    *ok = st->tok && st->pos && st->pre_mix && st->logits;
}
static void v41_alloc_attn_rows(ds4_v41_state *st, uint32_t cap, bool *ok) {}
static uint32_t ds4_layer_compress_ratio(uint32_t il) { return 4u; }
static ds4_gpu_tensor *v41_alloc(uint64_t bytes, bool *ok) {
    ds4_gpu_tensor *t = ds4_gpu_tensor_alloc(bytes);
    if (!t) { *ok = false; }
    else { memset(t->data, 0xa5, bytes); }  /* Simulate recycled device storage. */
    return t;
}
static void v41_state_free(ds4_v41_state *st) {
    free(st->himg);
    ds4_gpu_tensor_free(st->tok); ds4_gpu_tensor_free(st->pos);
    ds4_gpu_tensor_free(st->vrows);
    ds4_gpu_tensor_free(st->pre_mix); ds4_gpu_tensor_free(st->logits);
    ds4_gpu_tensor_free(st->wintmp); ds4_gpu_tensor_free(st->mainh);
    for (uint32_t il = 0; il < DS4_N_LAYER; il++) { ds4_gpu_tensor_free(st->win[il]); }
}
#include "ds41_boundary_alloc.inc"
static int query_views(void) {
    const uint32_t cap = 65;
    embed = 5120; ff_width = 2304; heads = 32768 / DS4_N_HEAD_DIM;
    const uint64_t used = (4 * embed + 3 * ff_width) * cap * 4ull;
    setenv("DS41_N1X_PACK_Q", "0", 1);
    bool pass = !v41_scratch_bytes(cap, false);
    setenv("DS41_N1X_PACK_Q", "1", 1);
    pass = pass && !v41_scratch_bytes(63, false) && v41_scratch_bytes(cap, false) == used;
    heads = 27392 / DS4_N_HEAD_DIM;
    pass = pass && v41_scratch_bytes(cap, false) == used;
    heads--;
    pass = pass && !v41_scratch_bytes(cap, false);
    heads = 32768 / DS4_N_HEAD_DIM;
    ff_width--;
    pass = pass && !v41_scratch_bytes(cap, false);
    ff_width++;
    head_dim = 512; heads = 64;
    setenv("DS41_N1X_PACK_O", "0", 1);
    pass = pass && !v41_scratch_bytes(cap, true);
    setenv("DS41_N1X_PACK_O", "1", 1);
    pass = pass && !v41_scratch_bytes(63, true) && v41_scratch_bytes(2048, true) == 81002496;
    heads = 19;
    pass = pass && !v41_scratch_bytes(cap, true);
    heads = 64; q_rank--;
    pass = pass && !v41_scratch_bytes(cap, true);
    q_rank++;
    for (int output = 0; output <= 1; output++) {
        const uint32_t count = output ? 11 : 7;
        const uint32_t before[] = {1280, 1280, 512, 512, 512, 512, 512, 512, 128, 4096, 32};
        const uint32_t after[] = {5120, 5120, 2304, 2304, 2304, 5120, 5120};
        const uint32_t *width = output ? before : after;
        for (view_fail = 0; view_fail <= (int)count; view_fail++) {
            ds4_v41_state st = {0};
            ds4_gpu_tensor *base = ds4_gpu_tensor_alloc((uint64_t)cap * heads * head_dim * 4);
            if (output) st.o = base; else st.q = base;
            memset(base->data, 0xaa, base->bytes);
            bool ok = true;
            v41_alloc_scratch(&st, cap, output, &ok);
            ds4_gpu_tensor *pre[] = {st.qr, st.qrn, st.kv, st.kvn, st.ckv, st.csc, st.pooled,
                                     st.latent, st.ktmp, st.iq, st.iw};
            ds4_gpu_tensor *post[] = {st.attn_out, st.routed, st.sg, st.su, st.sh, st.so, st.y};
            ds4_gpu_tensor **parts = output ? pre : post;
            pass = pass && ok == !view_fail && views == (view_fail ? view_fail - 1 : (int)count);
            uint64_t off = 0;
            for (uint32_t i = 0; i < count; i++) {
                if (!parts[i]) continue;
                const uint64_t n = width[i] * cap * 4ull;
                pass = pass && parts[i]->view && parts[i]->data == base->data + off &&
                       off % 256 == 0 && parts[i]->bytes == n;
                memset(parts[i]->data, i, parts[i]->bytes);
                off += n;
                ds4_gpu_tensor_free(parts[i]);
            }
            pass = pass && !views && (view_fail || off == v41_scratch_bytes(cap, output)) && base->data[off] == 0xaa;
            ds4_gpu_tensor_free(base);
        }
    }
    unsetenv("DS41_N1X_PACK_O");
    head_dim = 8;
    unsetenv("DS41_N1X_PACK_Q");
    embed = 8; ff_width = 8; heads = 1; view_fail = 0;
    printf("query and output storage bounds and partial failures: %s\n", pass ? "PASS" : "FAIL");
    return !pass;
}

static int window_clear(void) {
    ds4_v41_state st;
    g_ds4_v41.ctx = 64u;
    if (!v41_state_alloc(&st, 13u, 64u, 1u, NULL)) return 1;
    bool ok = true;
    for (int pass = 0; pass < 2; pass++) {
        for (uint32_t il = 0; il < DS4_N_LAYER; il++) {
            if (pass && !v41_clear_window(&st, il)) ok = false;
            ds4_gpu_tensor *w = st.win[il];
            for (uint64_t i = 0; i < w->bytes; i++) {
                if (w->data[i]) ok = false;
            }
            memset(w->data, 0xa5, w->bytes);
        }
    }
    /* A short last window must propagate the fill failure. */
    st.win[DS4_N_LAYER - 1]->bytes--;
    if (v41_clear_window(&st, DS4_N_LAYER - 1)) ok = false;
    v41_state_free(&st);
    printf("fresh and reused attention windows: %s\n", ok ? "PASS" : "FAIL");
    return !ok;
}

static bool v41_forward_body(ds4_engine *e, ds4_v41_state *st) {
    if (g_emitted >= g_expected) { return false; }
    g_body_calls++;
    if (st->n > g_peak_block) { g_peak_block = st->n; }
    for (uint32_t i = 0; i < st->logits->bytes / 4u; i++) {
        ((float *)st->logits->data)[i] = i % DS4_N_VOCAB == 1u ? 1.0f : 0.0f;
    }
    return true;
}
static int v41_dspark_mode(void) { return g_spec; }
/* Keep the real forward's dispatch and row mapping; replace only tower math. */
static bool v41_vision_encode(ds4_engine *e, struct ds4_v41_images *imgs, uint32_t first_row) {
    if (imgs->encoded) { return true; }
    g_vision_first = first_row;
    g_vision_calls++;
    imgs->row_base = first_row;
    imgs->encoded = 1;
    return true;
}
#include "ds41_boundary_feed.inc"
#include "ds41_boundary_forward.inc"

static bool v41_draft_alloc(ds4_engine *e, ds4_v41_draft *dr) {
    memset(dr, 0, sizeof *dr); dr->block = g_ds4_v41.mtp_block; return true;
}
static void v41_draft_free(ds4_v41_draft *dr) {}
static int g_accept_one, g_drafts, g_draft_waits;
static int g_unavailable, g_stop_at, g_wait_error;
static int v41_draft_launch(ds4_engine *e, ds4_v41_state *st, ds4_v41_draft *dr, int32_t tok, uint32_t pos) {
    g_drafts++;
    if (g_drafts == g_unavailable) return 0;
    for (uint32_t i = 1; i <= dr->block; i++) { dr->host_ids[i] = 2; }
    if (g_accept_one) dr->host_ids[1] = 1;
    return g_accept_one ? 1 : 2;
}
static bool v41_draft_wait(ds4_v41_draft *dr) {
    return ++g_draft_waits == g_drafts && g_draft_waits != g_wait_error;
}
#include "ds41_boundary_sched.inc"

static int cold_sample(void) {
    /* Rounded N1X first-capture timings. Hold confidence fixed to
     * isolate the effect of one stale point in the verification fit. */
    v41_sched s = {0};
    const float conf[5] = {0};
    const double single[] = {45.869, 34.473, 32.635, 36.017, 36.792, 36.272, 33.517};
    v41_sched_cost(&s, 6, 247.620);
    v41_sched_cost(&s, 2, 59.329);
    v41_sched_draft_cost(&s, 8);
    const v41_sched initial = s;
    bool ok = !v41_sched_recover(&s, 6, 153.94, 8, true);
    for (unsigned i = 0; i < sizeof single / sizeof single[0]; i++) v41_sched_cost(&s, 1, single[i]);
    const v41_sched before = s;
    ok = ok && v41_draft_pick_k(conf, 5, NULL, &s) == 0 &&
         !v41_sched_recover(&s, 6, 153.94, 7, true) &&
         !v41_sched_recover(&s, 6, 9.8, 8, true) &&
         !v41_sched_recover(&s, 6, 250, 8, true) &&
         !v41_sched_recover(&s, 6, NAN, 8, true) &&
         v41_sched_recover(&s, 6, 153.94, 8, false) &&
         s.ms[6] == initial.ms[6] && v41_sched_recover(&s, 6, 153.94, 8, true) &&
         fabs(s.ms[6] - 93.68) < 1e-6 && s.ms[1] == before.ms[1] && s.ms[2] == before.ms[2] &&
         s.cnt[6] == 1 && v41_draft_pick_k(conf, 5, NULL, &s) > 0;
    s = before;
    v41_sched_cost(&s, 6, 94);
    ok = ok && !v41_sched_recover(&s, 6, 153.94, 10, true);
    printf("single-row streak and cold capture correction: %s\n", ok ? "PASS" : "FAIL");
    return !ok;
}
static uint32_t v41_kvreuse_restore(ds4_v41_state *st, const int *ids, uint32_t n, const uint64_t *sig) { return 0; }
static void v41_kvreuse_save(ds4_v41_state *st, const int *ids, uint32_t n, const uint64_t *sig) {}
static int g_v41_kv_reuse = 1;
static int ds4_token_user(ds4_engine *e) { return 2; }
static int ds4_token_assistant(ds4_engine *e) { return 3; }
static struct { int partial; } fixture_chat, *v41_active = &fixture_chat;
static void v41_save_frontier(int *slot, const ds4_v41_state *st, const int32_t *ids,
                              uint32_t np, const int32_t *gen, uint32_t ng, const uint64_t *sig) {
    if (np != 13u || st->n_past != np || ng || sig) abort();
    *slot = (int)np;
}
/* The post-generation checkpoint's ids: what the run appended and what the
 * save was handed.  The two must be the state's own advance -- a step that
 * commits a position without appending shows up as a short buffer, and the
 * run then writes no checkpoint at all. */
static uint32_t g_turn_ids, g_turn_saved_ng, g_turn_saved_np, g_turn_saved_past;
static void v41_kvreuse_save_turn(const ds4_v41_state *st, const int32_t *ids, uint32_t np,
                                  const int32_t *gen, uint32_t ng, const uint64_t *sig) {
    g_turn_saved_ng = ng; g_turn_saved_np = np; g_turn_saved_past = st->n_past;
}
static void v41_turn_ids_add(v41_turn_ids *t, const int32_t *ids, uint32_t n) { t->n += n; g_turn_ids += n; }
static void v41_turn_ids_free(v41_turn_ids *t) {}
static bool v41_next_token(ds4_v41_state *st, ds4_gpu_tensor *am, uint32_t row, float *buf, uint64_t *rng, v41_hist *hist, int32_t *tok) { *tok = 1; return true; }
static bool v41_device_next(ds4_v41_state *st, ds4_gpu_tensor *am, uint32_t row, uint32_t n, const int32_t *batch, int32_t *want) {
    for (uint32_t i = 0; i < n; i++) { want[i] = 1; }
    return true;
}
static uint8_t *ds4_decode_breakers(ds4_engine *e, uint32_t n) { return NULL; }
static int ds4_token_eos(ds4_engine *e) { return 3; }
static void v41_gen_dump_row(ds4_v41_state *st, FILE *fd) {}
static bool v41_graph_ready(ds4_v41_state *st) { return g_graph != 0 && st->n_past > g_run_np; }   /* a shape's first step stays direct */
static bool v41_graph_launch(ds4_engine *e, ds4_v41_state *st, int32_t tok, int verify) {
    g_launches++;
    if (g_graph_pending || !v41_forward(e, st, &tok, 1u)) { return false; }
    g_graph_pending = 1;
    return true;
}
static bool v41_graph_wait(ds4_engine *e, ds4_v41_state *st, int32_t *tok) {
    if (!g_graph_pending) { return false; }
    g_graph_pending = 0; g_waits++; *tok = 1;
    return g_waits != g_wait_error;
}
static bool v41_graph_batch_ready(ds4_v41_state *st, uint32_t n) { return false; }
static bool v41_graph_batch_launch(ds4_engine *e, ds4_v41_state *st, const int32_t *ids, uint32_t n) { return false; }
static bool v41_graph_batch_wait(ds4_engine *e, ds4_v41_state *st, int32_t *ids) { return false; }
static void v41_graph_batch_host(ds4_v41_state *st, double *p, double *l, uint32_t *n) {}
static void v41_graph_batch_prep(ds4_v41_state *st, double *b, double *e, double *c, double *a) {}
static void v41_graph_capture_cost(ds4_v41_state *st, double *t, uint32_t *n) {}
static bool v41_spec_snapshot(ds4_v41_state *st, uint32_t n) { g_snap_past = st->n_past; return true; }
static bool v41_spec_rollback(ds4_v41_state *st, uint32_t keep) { st->n_past = g_snap_past + keep; return true; }
/* The mixed boundary fixture needs exactly four speculative rounds. */
#define v41_draft_pick_k(conf, block, val, cal) (g_mixed && g_drafts > 4 ? 0u : (block))
#include "ds41_boundary_generate.inc"
#undef v41_draft_pick_k

static int rows(uint32_t pos, const int *ids, int n, uint8_t *const *dst, void *ud) { return 0; }
static int emit(int tok, void *ud) { return ++g_emitted == g_stop_at; }

static int run_case(uint32_t np, int predict, uint32_t ctx, int spec, int pad) {
    ds4_engine engine = {0};
    const ds4_tensor weight = {0};
    engine.weights.v41_towers.main_proj = &weight;
    engine.weights.v41_towers.markov_embd = &weight;
    engine.weights.v41_towers.confidence = &weight;
    int prompt[6] = {1, 1, 1, 1, 1, 1};
    g_ds4_v41.ctx = ctx; g_ds4_v41.n_engram = 1u;
    g_ds4_v41.engram_max_ngram = 2u; g_ds4_v41.engram_heads = 1u; g_ds4_v41.engram_head_dim = 32u;
    g_ds4_v41.mtp_towers = 1u;
    g_ds4_v41.mtp_block = ctx < 64u ? DS4_MTP_MAX_BLOCK : 5u;
    g_ds4_v41.n_mtp_target = 1u;
    g_spec = spec; g_pad_state = pad; g_emitted = 0; g_peak_block = 0;
    g_alloc_cap = 0; g_body_calls = 0;
    g_drafts = g_draft_waits = 0;
    g_graph_pending = 0; g_launches = 0; g_waits = 0;
    g_turn_ids = g_turn_saved_ng = g_turn_saved_np = g_turn_saved_past = 0;
    g_run_np = np;
    const int room = (int)(ctx - np);
    const int expected = predict < room ? predict : room;
    g_expected = expected;
    ds4_v41_feed *feed = ds4_v41_feed_open(&engine, (int)np, rows, NULL, NULL, NULL, NULL, NULL);
    if (!feed) { return 1; }
    const int rc = ds4_v41_generate_argmax(&engine, prompt, (int)np, predict, 0, g_mixed ? 0 : 5, NULL, &feed->feed, emit, NULL);
    const uint32_t feed_cap = feed->rows_cap;
    ds4_v41_feed_close(feed);
    /* The single-token graph route: of the expected-1 committed positions the
     * shape's first step is direct and the rest launch, and the last emitted
     * token commits nothing. */
    const int graph_ok = !g_graph ||
        (g_launches == (expected > 1 ? expected - 2 : 0) && g_waits == g_launches && !g_graph_pending);
    /* Every position the state committed must be one the run appended, and the
     * checkpoint gets exactly that buffer. */
    const int turn_ok = g_turn_ids == g_turn_saved_ng &&
        g_turn_saved_ng == g_turn_saved_past - g_turn_saved_np;
    if (g_stop_at) {
        /* Token 2 interrupts a launched graph or an accepted suffix with
         * the next draft already launched. A failed drain forbids saving. */
        const bool drained = spec ? g_drafts == 2 && g_draft_waits == 2
                                  : g_launches == 1 && g_waits == 1 && !g_graph_pending;
        const bool saved = g_wait_error ? !g_turn_saved_ng : turn_ok && g_turn_saved_ng == 2;
        if (rc == (g_wait_error != 0) && drained && saved && g_emitted == g_stop_at) return 0;
        printf("FAIL interrupted spec=%d wait-error=%d rc=%d drained=%d saved=%d emitted=%d\n",
               spec, g_wait_error, rc, drained, saved, g_emitted);
        return 1;
    }
    if (g_wait_error) {
        /* Failure at the first or pipelined wait must not cause a second wait. */
        if (rc == 1 && g_drafts == g_wait_error && g_draft_waits == g_drafts &&
            !g_turn_saved_ng && g_emitted == 2 * g_wait_error - 1) return 0;
        printf("FAIL draft wait-error=%d rc=%d drafts=%d waits=%d saved=%u emitted=%d\n",
               g_wait_error, rc, g_drafts, g_draft_waits, g_turn_saved_ng, g_emitted);
        return 1;
    }
    /* A rejected draft advances one position. Accepting the first proposal
     * advances two. The final known token never needs another draft. */
    const int rounds = g_accept_one ? expected / 2 : expected - 1;
    if (g_unavailable && g_v41_last_spec_rounds != rounds - 1) return 1;
    const int steps = g_accept_one ? (expected + 1) / 2 : expected;
    if (ds4_engine_v41_last_decode_steps() != steps || (g_mixed && g_v41_last_spec_rounds != 4)) {
        printf("FAIL output=%d steps=%d/%d spec=%d\n", expected, ds4_engine_v41_last_decode_steps(),
               steps, g_v41_last_spec_rounds);
        return 1;
    }
    if (g_drafts != (spec ? rounds : 0) || g_draft_waits != (g_accept_one ? rounds : 0)) {
        printf("FAIL output=%d accept-one=%d drafts=%d waits=%d rounds=%d\n",
               expected, g_accept_one, g_drafts, g_draft_waits, rounds);
        return 1;
    }
    if (rc != 0 || g_emitted != expected || g_body_calls != rounds + 1 || !graph_ok || !turn_ok) {
        printf("FAIL prompt=%u output=%d ctx=%u mtp=%d pad-state=%d graph=%d: rc=%d emitted=%d/%d state-cap=%u feed-cap=%u forward=%d/%d launch/wait=%d/%d turn=%u/saved=%u state=%u+%u\n",
               np, predict, ctx, spec, pad, g_graph, rc, g_emitted, expected, g_alloc_cap, feed_cap,
               g_body_calls, rounds + 1, g_launches, g_waits, g_turn_ids, g_turn_saved_ng,
               g_turn_saved_np, g_turn_saved_past);
        return 1;
    }
    return 0;
}

static int vision_suffix(void) {
    ds4_engine engine = {0};
    const int32_t ids[] = {1};
    int32_t row_of[] = {-1, 0, 1, -1, 2, 3, -1};
    struct ds4_v41_images images = {.np = 7u, .n_rows = 4u, .row_of = row_of};
    g_ds4_v41.ctx = 16u;
    g_ds4_v41.n_engram = 0;
    g_expected = 16; g_emitted = 0; g_pad_state = 0;
    g_vision_calls = 0;
    ds4_v41_state st;
    bool ok = v41_state_alloc(&st, 1u, 16u, 1u, NULL);
    st.vimg = &images;
    st.n_past = 3u;  /* The first image's rows already live in restored KV. */
    unsetenv("DS41_VISION_REENCODE");
    ok = ok && v41_forward(&engine, &st, ids, 1u) && g_vision_calls == 0;
    ok = ok && v41_forward(&engine, &st, ids, 1u) && g_vision_calls == 1 && g_vision_first == 2u;
    ok = ok && ((int32_t *)st.vrows->data)[0] == 0 && st.himg[4] == 1;
    ok = ok && v41_forward(&engine, &st, ids, 1u) && g_vision_calls == 1;
    ok = ok && ((int32_t *)st.vrows->data)[0] == 1 && st.himg[5] == 1;
    ok = ok && v41_forward(&engine, &st, ids, 1u) && g_vision_calls == 1 && st.himg[6] == 0;

    /* The diagnostic control retains the original full-tower work. */
    st.n_past = 3u; images.encoded = 0; g_vision_calls = 0;
    setenv("DS41_VISION_REENCODE", "1", 1);
    ok = ok && v41_forward(&engine, &st, ids, 1u) && g_vision_calls == 1 && g_vision_first == 0u;
    unsetenv("DS41_VISION_REENCODE");
    v41_state_free(&st);
    printf("vision suffix dispatch and row mapping: %s\n", ok ? "PASS" : "FAIL");
    return !ok;
}

static int cancel_cut(void *ud, const char *stage, int pos, int total) {
    return pos == 13;
}

static int message_boundary(void) {
    ds4_engine engine = {0};
    int ids[36] = {0};
    ids[13] = 2;
    const uint32_t cut = v41_message_cut(ids, 36, 2, 3);
    bool ok = cut == 13 && v41_message_cut(ids, 20, 2, 3) == 0 &&
        v41_message_cut(ids, 21, 2, 3) == cut && !v41_message_cut(ids, 36, -1, 3) &&
        !v41_message_cut(ids, 36, 2, 2);
    ids[10] = 3;
    ok = ok && !v41_message_cut(ids, 36, 2, 3);
    ids[10] = 0;
    /* A one-row remainder must not push the first chunk beyond the cut. */
    ok = ok && v41_chunk_nc(36, 0, 12, cut) == 5 &&
         v41_chunk_nc(36, 5, 12, cut) == 8 && v41_chunk_nc(36, cut, 12, cut) == 12;
    setenv("DS41_N1X_PREFIX", "message", 1);
    g_spec = g_graph = 0;
    g_ds4_v41.ctx = 64;
    g_expected = 1;
    for (int pass = 0; pass < 4; pass++) {
        g_ds4_v41_emit_trace = pass != 3;
        g_v41_progress = pass == 0 ? cancel_cut : NULL;
        g_v41_kv_reuse = pass != 1;
        g_emitted = g_body_calls = v41_active->partial = 0;
        int rc = ds4_v41_generate_argmax(&engine, ids, 36, 1, 1, 0, NULL, NULL, emit, NULL);
        ok = ok && ds4_engine_v41_last_decode_steps() == (pass != 0) &&
             (pass == 0 ? rc != 0 : rc == 0) && g_emitted == (pass != 0) &&
             v41_active->partial == (pass == 2 ? 13 : 0) && g_body_calls == (pass == 2 ? 2 : 1);
    }
    printf("message checkpoint, cancellation and disabled reuse: %s\n", ok ? "PASS" : "FAIL");
    return !ok;
}

static int retry_bounds(void) {
    int prompt[2060] = {2, 3, 9, 1, 2, 3};
    int32_t ids[24];
    for (int i = 0; i < 24; ++i) prompt[6 + i] = ids[i] = 10 + i;
    prompt[30] = 1;
    prompt[32] = 2;
    prompt[33] = 3;
    uint32_t len;
    const int *src = v41_retry_source(prompt, 34, 2, 1, &len);
    v41_turn_ids turn = {ids, 14, 24};
    bool corrected = false;
    bool ok = src == prompt + 6 && len == 25 && src[24] == 1 &&
        !v41_retry_next(src, len, &turn, 24, 5, 24, false, &corrected);
    turn.n = 15;
    ok = ok && v41_retry_next(src, len, &turn, 25, 5, 21, false, &corrected) == src + 16 &&
        !v41_retry_next(src, len, &turn, 25, 5, 20, false, &corrected) &&
        !v41_retry_next(src, len, &turn, 26, 5, 24, true, &corrected) &&
        !v41_retry_next(src, 20, &turn, 25, 5, 24, false, &corrected);
    ids[0]++;
    ok = ok && !v41_retry_next(src, len, &turn, 25, 5, 24, false, &corrected);
    int32_t longer[48] = {0};
    turn = (v41_turn_ids){longer, 31, 48};
    ok = ok && !v41_retry_next(longer, 48, &turn, 7, 5, 48, true, &corrected) && !corrected;
    turn.n++;
    ok = ok && v41_retry_next(longer, 48, &turn, 7, 5, 48, true, &corrected) == longer + 33 && corrected;
    turn.n++;
    ok = ok && v41_retry_next(longer, 48, &turn, 0, 5, 48, true, &corrected) == longer + 34 &&
         !v41_retry_next(longer, 48, &turn, 7, 5, 48, true, &corrected);
    /* Do not skip a malformed last reply to use an older one. */
    prompt[30] = 0;
    ok = ok && !v41_retry_source(prompt, 34, 2, 1, &len) && !len;
    prompt[30] = 1;
    prompt[5] = 4;
    ok = ok && !v41_retry_source(prompt, 34, 2, 1, &len);
    prompt[32] = 0;
    prompt[2058] = 2;
    prompt[2059] = 3;
    ok = ok && !v41_retry_source(prompt, 2060, 2, 1, &len) &&
         !v41_retry_source(prompt, 1, 2, 1, &len);
    printf("retry source, prefix and budget: %s\n", ok ? "PASS" : "FAIL");
    return !ok;
}

int main(void) {
    setenv("DS41_N1X_PREFIX", "1", 1);
    const uint32_t prompts[] = {1u, 2u, 5u, 6u};
    const int outputs[] = {1, 16};
    int failures = window_clear(), cases = 1;
    failures += cold_sample(); cases++;
    failures += query_views(); cases++;
    failures += vision_suffix(); cases++;
    for (uint32_t p = 0; p < 4u; p++) {
        for (uint32_t n = 0; n < 2u; n++) {
            for (int spec = 0; spec <= 1; spec++) {
                failures += run_case(prompts[p], outputs[n], 64u, spec, 0); cases++;
            }
            failures += run_case(prompts[p], outputs[n], 64u, 1, 1); cases++;
        }
    }
    const uint32_t contexts[] = {8u, 11u};
    for (uint32_t c = 0; c < 2u; c++) {
        for (uint32_t n = 0; n < 2u; n++) {
            failures += run_case(6u, outputs[n], contexts[c], 1, 0); cases++;
        }
    }
    /* Stop both on an accepted proposal and on the following known token. */
    g_accept_one = 1;
    for (int limit = 1; limit <= 6; limit++) {
        failures += run_case(6u, limit, 64u, 1, 1); cases++;
    }
    g_accept_one = 0;
    /* Four rejected verification batches followed by single-token steps. */
    g_mixed = 1;
    failures += run_case(6u, 16, 64u, 1, 1); cases++;
    g_mixed = 0;
    for (g_unavailable = 1; g_unavailable <= 2; g_unavailable++) {
        failures += run_case(6u, 16, 64u, 1, 1); cases++;
    }
    g_unavailable = 0;
    g_stop_at = 2;
    for (int spec = 0; spec <= 1; spec++) {
        g_accept_one = spec;
        g_graph = !spec;
        for (int fail = 0; fail <= 1; fail++) {
            g_wait_error = fail ? (spec ? 2 : 1) : 0;
            failures += run_case(6u, 16, 64u, spec, 0); cases++;
        }
    }
    g_stop_at = 0;
    for (g_wait_error = 1; g_wait_error <= 2; g_wait_error++) {
        failures += run_case(6u, 16, 64u, 1, 1); cases++;
    }
    g_wait_error = g_accept_one = 0;
    /* The last output needs no next graph launch; earlier launches must drain. */
    g_graph = 1;
    for (uint32_t p = 0; p < 4u; p++) {
        for (uint32_t n = 0; n < 2u; n++) {
            failures += run_case(prompts[p], outputs[n], 64u, 0, 0); cases++;
        }
    }
    failures += message_boundary(); cases++;
    failures += retry_bounds(); cases++;
    printf("ds41 generate boundary gate: %s (%d/%d failures)\n", failures ? "FAIL" : "PASS", failures, cases);
    return failures ? 1 : 0;
}
