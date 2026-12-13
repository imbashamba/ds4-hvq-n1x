// Exercise the N1X single-query sparse MMA path without model weights.
#include <ggml-alloc.h>
#include <ggml-cuda.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace {
using Half = ggml_fp16_t;
constexpr Half hidden = 0xfc00;
constexpr int dim = 512, heads = 64, window = 128, count = 512;
constexpr int raw_rows = 2304;

void measure(ggml_backend_t gpu, ggml_context * ctx, ggml_tensor * dst, const char * label) {
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, dst);
    GGML_ASSERT(ggml_backend_graph_compute(gpu, graph) == GGML_STATUS_SUCCESS);
    const int repeats = 5;
    const auto start = ggml_time_us();
    for (int i = 0; i < repeats; ++i) {
        GGML_ASSERT(ggml_backend_graph_compute_async(gpu, graph) == GGML_STATUS_SUCCESS);
    }
    ggml_backend_synchronize(gpu);
    printf("%s %.4f ms\n", label, (ggml_time_us() - start)/(1000.0*repeats));
}

void check(ggml_backend_t gpu, int keys, int queries) {
    printf("%d compressed keys, %d queries\n", keys, queries);
    auto * ctx = ggml_init({10 << 20, nullptr, true});
    auto * input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, dim, heads, queries);
    auto * q = ggml_permute(ctx, input, 0, 2, 1, 3);
    auto * sinks = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, heads);
    auto * raw = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, dim, raw_rows);
    auto * comp = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, dim, keys);
    auto * kv = ggml_concat(ctx, raw, comp, 1);
    auto * raw_mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, raw_rows, queries);
    auto * causal = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, keys, queries);
    auto * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, count, queries);
    auto * selected = ggml_top_k_mask(ctx, causal, ids, nullptr, nullptr, nullptr);
    auto * mask = ggml_concat(ctx, raw_mask, selected, 0);

    const float scale = 1.0f / sqrtf(dim);
    auto * full = ggml_flash_attn_ext(ctx, q, kv, kv, mask, scale, 0, 0);
    auto * direct = ggml_flash_attn_ext(ctx, q, kv, kv, raw_mask, scale, 0, 0);
    direct->src[8] = ids;
    direct->src[9] = causal;
    for (auto * attn : {full, direct}) {
        ggml_flash_attn_ext_set_n_kv_max(attn, window + count);
        ggml_flash_attn_ext_add_sinks(attn, sinks);
        ggml_prec_set_acc(attn, GGML_PREC_F32);
        GGML_ASSERT(ggml_backend_supports_op(gpu, attn));
    }

    auto buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
    GGML_ASSERT(buf);
    std::mt19937 rng(1017);
    for (auto * tensor : {input, sinks}) {
        std::vector<float> data(ggml_nelements(tensor));
        for (auto & x : data) x = std::uniform_real_distribution<float>(-0.5f, 0.5f)(rng);
        ggml_backend_tensor_set(tensor, data.data(), 0, ggml_nbytes(tensor));
    }
    for (auto * tensor : {raw, comp}) {
        std::vector<Half> data(ggml_nelements(tensor));
        for (auto & x : data) x = Half(0x3000 + rng()%2048 + (rng() & 0x8000));
        ggml_backend_tensor_set(tensor, data.data(), 0, ggml_nbytes(tensor));
    }

    // Mix wrapped windows, partial windows, shuffled IDs and invisible selections.
    std::vector<Half> recent(raw_rows*queries, hidden), visible(size_t(keys)*queries, hidden);
    std::vector<int> top(count*queries);
    for (int i = 0; i < queries; ++i) {
        const int end = i == 0 ? 0 : keys - queries + i + 1;
        std::fill_n(visible.data() + size_t(i)*keys, end, 0);
        for (int j = 0; j < (i == 0 ? 1 : window); ++j) {
            recent[i*raw_rows + (i + raw_rows - j)%raw_rows] = 0;
        }
        auto * row = top.data() + i*count;
        const int group = keys/count;
        for (int j = 0; j < count; ++j) row[j] = j*group + rng()%group;
        std::shuffle(row, row + count, rng);
    }
    ggml_backend_tensor_set(raw_mask, recent.data(), 0, ggml_nbytes(raw_mask));
    ggml_backend_tensor_set(causal, visible.data(), 0, ggml_nbytes(causal));
    ggml_backend_tensor_set(ids, top.data(), 0, ggml_nbytes(ids));

    measure(gpu, ctx, selected, "selection");
    measure(gpu, ctx, mask, "selection + concat");
    measure(gpu, ctx, kv, "KV concat");
    measure(gpu, ctx, full, "original");
    measure(gpu, ctx, direct, "direct");
    measure(gpu, ctx, direct, "direct");
    measure(gpu, ctx, full, "original");
    std::vector<float> a(ggml_nelements(full)), b(a.size());
    ggml_backend_tensor_get(full, a.data(), 0, ggml_nbytes(full));
    ggml_backend_tensor_get(direct, b.data(), 0, ggml_nbytes(direct));
    GGML_ASSERT(a == b && std::all_of(a.begin(), a.end(), [](float x) { return std::isfinite(x); }));
    printf("%zu outputs matched\n", a.size());
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}
}

int main() {
    auto gpu = ggml_backend_cuda_init(0);
    GGML_ASSERT(gpu);
    check(gpu, 32768, 257);
    for (int n : {32768, 65536, 131072}) check(gpu, n, 2048);
    ggml_backend_free(gpu);
}
