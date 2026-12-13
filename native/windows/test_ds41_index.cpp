#include <ggml-alloc.h>
#include <ggml-cuda.h>

#include <algorithm>
#include <cstdio>
#include <limits>
#include <vector>

// Reproduce the Guide cutoff across CUDA blocks, including a masked lower ID.
static void check_rows(ggml_backend_t backend, int rows) {
    constexpr int cols = 9728, keep = 512, low = 4135, high = 4643;
    constexpr int dim = 128, heads = 32;
    auto * ctx = ggml_init({4 << 20, nullptr, true});
    auto * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, dim, heads, rows);
    auto * k = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, dim, 1, cols);
    auto * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, heads, rows);
    auto * m = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, cols, rows);
    auto * scores = ggml_lightning_indexer(ctx, q, k, w, m);
    auto * ids = ggml_top_k(ctx, scores, keep);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, ids);
    auto * buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buffer);

    std::vector<float> queries(ggml_nelements(q), 1), weights(ggml_nelements(w), 1);
    std::vector<ggml_fp16_t> keys(ggml_nelements(k)), mask(ggml_nelements(m));
    for (int i = 0; i < keep - 1; ++i) {
        keys[i * dim] = ggml_fp32_to_fp16(2);
    }
    keys[low * dim] = keys[high * dim] = ggml_fp32_to_fp16(1);
    for (int row = 1; row < rows; row += 2) {
        mask[row * cols + low] = ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity());
    }
    ggml_backend_tensor_set(q, queries.data(), 0, ggml_nbytes(q));
    ggml_backend_tensor_set(k, keys.data(), 0, ggml_nbytes(k));
    ggml_backend_tensor_set(w, weights.data(), 0, ggml_nbytes(w));
    ggml_backend_tensor_set(m, mask.data(), 0, ggml_nbytes(m));

    // The gather sorts IDs after selection. Only membership matters here.
    std::vector<int> result(ggml_nelements(ids));
    for (int trial = 0; trial < 32; ++trial) {
        GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(ids, result.data(), 0, ggml_nbytes(ids));
        for (int row = 0; row < rows; ++row) {
            auto first = result.begin() + row * keep;
            std::sort(first, first + keep);
            for (int i = 0; i < keep - 1; ++i) {
                GGML_ASSERT(first[i] == i);
            }
            GGML_ASSERT(first[keep - 1] == (row % 2 ? high : low));
        }
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
}

int main() {
    auto * backend = ggml_backend_cuda_init(0);
    GGML_ASSERT(backend);
    for (int rows : {1, 2, 3, 4}) {
        check_rows(backend, rows);
    }
    ggml_backend_free(backend);
    std::puts("DS41 CUDA index selection passed");
}
