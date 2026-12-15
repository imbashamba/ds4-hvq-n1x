// Exercise the actual GGML adapter graph without loading a 129 GB base.
#include "qwen38fn_loop.hpp"
#include <fstream>
#include <iostream>
#include <vector>

int main(int argc, char ** argv) try {
    if (argc != 5 && argc != 6) return 2;
    const int depth = std::stoi(argv[2]);
    // The unified-memory N1X can register as IGPU.
    std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend(
        ggml_backend_init_by_name(argc == 6 ? "CUDA0" : "CPU", nullptr), ggml_backend_free);
    if (!backend) return 3;
    qfn_loop loop(argv[1], depth, 0.15f, ggml_backend_get_device(backend.get()));
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
        ggml_init({4 * 1024 * 1024, nullptr, true}), ggml_free);
    auto * c = ctx.get();
    auto * g = ggml_new_graph(c);
    std::ifstream input(argv[3], std::ios::binary);
    std::ofstream output(argv[4], std::ios::binary);
    std::vector<ggml_tensor *> inputs;
    auto read = [&](int streams) {
        auto * t = ggml_new_tensor_3d(c, GGML_TYPE_F32, 2560, streams, 2);
        inputs.push_back(t);
        return t;
    };
    auto * anchor = read(4);
    auto * first = read(4);
    auto * token = ggml_reshape_2d(c, read(1), 2560, 2);
    auto * prev = first;
    std::vector<ggml_tensor *> rows;
    for (int p = 1; p < depth; ++p) {
        qfn_ops op{c, &loop, 16 + p*16};
        auto * h = op.entry(anchor, prev);
        rows.push_back(h);
        for (int i = 16; i < 32; ++i, ++op.il) {
            if (op.pass_id() != p || op.physical() != i) return 4;
            h = op.mix(h, prev);
        }
        rows.push_back(h);
        prev = h;
    }
    qfn_ops op{c, &loop, 32};
    rows.push_back(op.exit_cd(prev, first));
    for (int lid : {5, 15, 25, 35, 45}) rows.push_back(op.draft(token, lid));
    // Check concatenation order on the final recurrent visit.
    op.il = 16 + op.extra();
    auto pair = [&](const char * a, const char * b, int width) {
        auto * base = ggml_repeat(c, ggml_mean(c, token), ggml_new_tensor_2d(c, GGML_TYPE_F32, width, 2));
        return op.adjust(ggml_scale(c, base, 0), token, a, b);
    };
    rows.push_back(pair("linear_attn.in_proj_qkv", "linear_attn.in_proj_z", 16384));
    rows.push_back(pair("linear_attn.in_proj_b", "linear_attn.in_proj_a", 96));
    op.il += 3;
    rows.push_back(op.delta(token, "self_attn.q_proj"));
    op.il = 32 + op.extra();
    if (op.pass_id() || op.physical() != 32) return 5;
    rows.push_back(op.delta(token, "mlp.gate.lora_proj"));
    op.il += 8;
    if (op.adapted() || op.physical() != 40 || op.adjust(token, token, "unused") != token) return 5;
    for (auto * t : rows) ggml_build_forward_expand(g, t);
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> data(
        ggml_backend_alloc_ctx_tensors(c, backend.get()), ggml_backend_buffer_free);
    if (!data) return 6;
    for (auto * t : inputs) {
        std::vector<char> bytes(ggml_nbytes(t));
        input.read(bytes.data(), bytes.size());
        if (!input) throw std::runtime_error("short loop input");
        ggml_backend_tensor_set(t, bytes.data(), 0, bytes.size());
    }
    if (ggml_backend_graph_compute(backend.get(), g) != GGML_STATUS_SUCCESS) return 6;
    for (auto * t : rows) {
        std::vector<char> bytes(ggml_nbytes(t));
        ggml_backend_tensor_get(t, bytes.data(), 0, bytes.size());
        output.write(bytes.data(), bytes.size());
    }
    return output.good() ? 0 : 7;
} catch (const std::exception & ex) {
    std::cerr << ex.what() << "\n";
    return 1;
}
