#pragma once
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "gguf.h"
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>

// Pre-folded v3.1 contract from jasontitus/loopedqwen-next 00fbcb87,
// src/looped_qwen_next/mlx_sidecar.py. Axes in the GGUF follow ggml order.
struct qfn_loop {
    using T = ggml_tensor *;
    using S = std::string;
    static constexpr int start = 16, end = 32, width = 2560, streams = 4;
    static constexpr int wide = width * streams;
    static constexpr float eps = 1e-6f;

    int passes;
    float omega;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx{nullptr, ggml_free};
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buf{nullptr, ggml_backend_buffer_free};
    std::unordered_map<S, T> weights;

    static S pass(int p) { return "pass." + std::to_string(p) + "."; }
    static S mixer(int lid) { return "mixer." + std::to_string(lid) + "."; }
    static S bridge(int lid) { return "dflash_bridges.layer_" + std::to_string(lid) + "."; }
    static S layer(int p, int lid) {
        return (p ? pass(p) : "coda.") + "layers." + std::to_string(lid) + ".";
    }

    qfn_loop(const char * path, int depth, float cd, ggml_backend_dev_t dev) : passes(depth), omega(cd) {
        ggml_context * src = nullptr;
        std::unique_ptr<gguf_context, decltype(&gguf_free)> file(
            gguf_init_from_file(path, {false, &src}), gguf_free);
        std::unique_ptr<ggml_context, decltype(&ggml_free)> tmp(src, ggml_free);
        if (!file || !src) throw std::runtime_error("cannot load Flash Next loop adapter");
        auto id = gguf_find_key(file.get(), "ds4.qfn.passes");
        // Shared workspace, mixers, coda and bridges plus 314 tensors per extra visit.
        if (depth < 2 || depth > 4) throw std::runtime_error("invalid Flash Next depth");
        const int count = 201 + (depth - 1) * 314;
        if (id < 0 || gguf_get_kv_type(file.get(), id) != GGUF_TYPE_UINT32 ||
            gguf_get_val_u32(file.get(), id) != (uint32_t) depth || gguf_get_n_tensors(file.get()) != count) {
            throw std::runtime_error("wrong Flash Next loop adapter depth or tensor count");
        }
        ctx.reset(ggml_init({ggml_tensor_overhead() * count, nullptr, true}));
        if (!ctx) throw std::runtime_error("loop tensor allocation failed");
        auto add = [&](const S & name, int x, int y = 1) {
            auto * t = ggml_get_tensor(src, name.c_str());
            if (!t || t->type != GGML_TYPE_F32 || t->ne[0] != x || t->ne[1] != y ||
                t->ne[2] != 1 || t->ne[3] != 1) throw std::runtime_error("invalid loop tensor " + name);
            auto * copy = ggml_dup_tensor(ctx.get(), t);
            ggml_set_name(copy, name.c_str());
            weights.emplace(name, copy);
        };
        add("workspace_entry.norm_s.weight", width, streams);
        add("workspace_entry.norm_a.weight", width, streams);
        add("workspace_entry.entry_a_t", 2*wide, 128);
        add("workspace_entry.entry_b_t", 128, wide);
        for (int i = start; i < end; ++i) {
            add(mixer(i)+"norm.weight", width, streams);
            add(mixer(i)+"mix_a_t", wide, 128);
            add(mixer(i)+"mix_b_t", 128, wide);
        }
        auto projections = [&](int p, int i) {
            auto proj = [&](const char * key, int x, int y) {
                const S base = layer(p, i) + key;
                add(base+".a_t", x, 16);
                add(base+".b_eff_t", 16, y);
            };
            proj("mlp.gate.lora_proj", width, 512);
            proj("mlp.shared_expert.gate_proj", width, 640);
            proj("mlp.shared_expert.up_proj", width, 640);
            proj("mlp.shared_expert.down_proj", 640, width);
            if (i % 4 == 3) {
                proj("self_attn.q_proj", width, 12288);
                proj("self_attn.k_proj", width, 512);
                proj("self_attn.v_proj", width, 512);
                proj("self_attn.o_proj", 6144, width);
            } else {
                proj("linear_attn.in_proj_qkv", width, 10240);
                proj("linear_attn.in_proj_z", width, 6144);
                proj("linear_attn.in_proj_a", width, 48);
                proj("linear_attn.in_proj_b", width, 48);
                proj("linear_attn.out_proj", 6144, width);
            }
        };
        for (int p = 1; p < depth; ++p) {
            add(pass(p)+"workspace_entry.gs_tanh", width, streams);
            add(pass(p)+"workspace_entry.gm", width, streams);
            for (int i = start; i < end; ++i) {
                add(pass(p)+mixer(i)+"one_plus_dkappa", width, streams);
                add(pass(p)+mixer(i)+"gamma", width, streams);
                projections(p, i);
            }
        }
        for (int i = end; i < 40; ++i) projections(0, i);
        for (int i : {25, 35, 45}) {
            add(bridge(i)+"norm.weight", width);
            add(bridge(i)+"proj_a", width, 64);
            add(bridge(i)+"proj_b", 64, width);
        }
        buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_dev_buffer_type(dev)));
        if (!buf) throw std::runtime_error("loop device allocation failed");
        ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for (auto & kv : weights) {
            ggml_backend_tensor_set(kv.second, ggml_get_tensor(src, kv.first.c_str())->data, 0, ggml_nbytes(kv.second));
        }
    }
};

// il is always the logical cache index. Only the adapter lookup uses physical ids.
struct qfn_ops {
    using T = ggml_tensor *;
    using S = std::string;
    ggml_context * c;
    const qfn_loop * loop;
    int il;

    int extra() const { return loop ? 16 * (loop->passes - 1) : 0; }
    int pass_id() const { return il >= 32 && il < 32 + extra() ? (il - 16)/16 : 0; }
    int physical() const { return pass_id() ? 16 + il%16 : il >= 32 ? il - extra() : il; }
    bool adapted() const { return loop && il >= 32 && physical() < 40; }
    T w(const S & k) const { return loop->weights.at(k); }
    T norm(T x, const S & k) const { return ggml_mul(c, ggml_rms_norm(c, x, qfn_loop::eps), w(k)); }
    T magnitude(T x) const {
        return ggml_sqrt(c, ggml_scale_bias(c, ggml_mean(c, ggml_sqr(c, x)), 1, qfn_loop::eps));
    }
    T flat(T x) const { return ggml_reshape_2d(c, x, qfn_loop::wide, x->ne[2]); }
    T split(T x) const { return ggml_reshape_3d(c, x, qfn_loop::width, 4, x->ne[1]); }
    T low(T x, const S & a, const S & b) const {
        return ggml_mul_mat(c, w(b), ggml_mul_mat(c, w(a), x));
    }
    T entry(T anchor, T prev) const {
        const S k = "workspace_entry.";
        const S gate = qfn_loop::pass(pass_id()) + k;
        T ns = norm(prev, k+"norm_s.weight");
        T na = norm(anchor, k+"norm_a.weight");
        T cat = ggml_concat(c, flat(ns), flat(na), 0);
        T delta = split(low(cat, k+"entry_a_t", k+"entry_b_t"));
        T diff = ggml_sub(c, ggml_mul(c, ns, magnitude(anchor)), anchor);
        T base = ggml_add(c, anchor, ggml_mul(c, diff, w(gate+"gs_tanh")));
        return ggml_add(c, base, ggml_mul(c, delta, w(gate+"gm")));
    }
    T mix(T x, T prev) const {
        const S k = qfn_loop::mixer(physical());
        const S gate = qfn_loop::pass(pass_id()) + k;
        T u = flat(norm(prev, k+"norm.weight"));
        T delta = split(low(u, k+"mix_a_t", k+"mix_b_t"));
        return ggml_add(c, ggml_mul(c, x, w(gate+"one_plus_dkappa")), ggml_mul(c, delta, w(gate+"gamma")));
    }
    T exit_cd(T x, T first) const {
        if (!loop->omega) return x;
        T last = flat(x);
        T ext = ggml_add(c, last, ggml_scale(c, ggml_sub(c, last, flat(first)), loop->omega));
        return split(ggml_mul(c, ggml_rms_norm(c, ext, qfn_loop::eps), magnitude(last)));
    }
    T delta(T x, const char * proj) const {
        const S k = qfn_loop::layer(pass_id(), physical()) + proj;
        return low(x, k+".a_t", k+".b_eff_t");
    }
    T adjust(T y, T x, const char * proj, const char * second = nullptr) const {
        if (!adapted()) return y;
        T d = delta(x, proj);
        if (second) d = ggml_concat(c, d, delta(x, second), 0);
        return ggml_add(c, y, d);
    }
    T draft(T h, int lid) const {
        if (lid != 25 && lid != 35 && lid != 45) return h;
        const S k = qfn_loop::bridge(lid);
        return ggml_add(c, h, low(norm(h, k+"norm.weight"), k+"proj_a", k+"proj_b"));
    }
};
