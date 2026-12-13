#pragma once

#include "ds41_expert_read.hpp"
#include "ggml-cpp.h"
#include "llama-model.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

extern "C" {
GGML_API bool ggml_n1x_launch(ggml_backend_t, ggml_cgraph *, int);
}

// Three pinned slots allow two disk reads alongside an outstanding CUDA copy.
class ds41_expert_upload {
    static constexpr size_t chunk = 16ULL << 20;
    static constexpr size_t alignment = 4096;
    static constexpr size_t stride = chunk + 2*alignment;
    static constexpr int slots = 3;

    struct slot {
        ds41_expert_read read;
        ggml_backend_event_ptr copied;
        bool copying = false;
        ggml_tensor *dst;
        const uint8_t *src;
        const void *staged;
        size_t offset, bytes;
    };

    ggml_backend_buffer_ptr buffer;
    slot ring[slots];
    // One extra pinned chunk holds gate, up and down until the real
    // router confirms their exact file ranges or the layer retires.
    static constexpr size_t projections = 3;
    slot early[projections]{};
    size_t used = 0, count = 0;
    bool enabled = false;
    bool reported = false;
    uint8_t *base = nullptr;
    int oldest = 0, next = 0, queued = 0, depth = 2;

    ggml_tensor *down = nullptr;
    ggml_cgraph *graph = nullptr;
    int prefix = 0;
    bool reported_gate = false;
    bool reported_overlap = false;

    void launch_gate(ggml_backend_t backend) {
        // At the first confirmed down read, every gate/up copy is already
        // on this stream. Run them while the host waits for the SSD.
        if (down && ring[oldest].dst == down) {
            down = nullptr;
            if (ggml_n1x_launch(backend, graph, prefix) && !reported_gate) {
                std::fprintf(stderr, "ds41: launched gate/up before down read completion\n");
                reported_gate = true;
            }
        }
    }

    void submit_oldest(ggml_backend_t backend) {
        launch_gate(backend);
        auto &s = ring[oldest];
        const void *data = s.staged && s.read.finish() ? s.staged : s.src;
        ggml_backend_tensor_set_async(backend, s.dst, data, s.offset, s.bytes);
        ggml_backend_event_record(s.copied.get(), backend);
        s.copying = true;
        oldest = (oldest + 1) % slots;
        --queued;
    }

public:
    explicit ds41_expert_upload(ggml_backend_dev_t device) {
        const char *setting = std::getenv("DS4_N1X_EXPERT_READ_DEPTH");
        if (setting && std::strcmp(setting, "1") == 0) depth = 1;
        ggml_backend_dev_props props{};
        ggml_backend_dev_get_props(device, &props);
        if (!props.caps.async || !props.caps.events || !props.caps.host_buffer) return;
        const auto type = ggml_backend_dev_host_buffer_type(device);
        if (!type) return;
        for (auto &s : ring) {
            s.copied.reset(ggml_backend_event_new(device));
            if (!s.copied) return;
        }
        const char *predict = std::getenv("DS4_N1X_PREDICT_EXPERTS");
        enabled = predict && !std::strcmp(predict, "1");
        if (enabled) {
            for (auto &s : early) {
                s.copied.reset(ggml_backend_event_new(device));
                if (!s.copied) enabled = false;
            }
        }
        const int chunks = enabled ? slots + 1 : slots;
        buffer.reset(ggml_backend_buft_alloc_buffer(type, chunks*stride + alignment));
        if (!buffer || ggml_backend_buffer_get_type(buffer.get()) != type) {
            buffer.reset();
            return;
        }
        const auto ptr = reinterpret_cast<uintptr_t>(ggml_backend_buffer_get_base(buffer.get()));
        base = reinterpret_cast<uint8_t *>((ptr + alignment - 1) & ~uintptr_t(alignment - 1));
    }

    ~ds41_expert_upload() {
        retire();
        for (auto &s : ring) {
            if (s.copying) ggml_backend_event_synchronize(s.copied.get());
        }
    }

    bool predicting() const { return base && enabled; }

    void arm_gate(ggml_tensor *bank, ggml_cgraph *split, int nodes) {
        down = bank;
        graph = split;
        prefix = nodes;
    }

    void predict(const llama_model &model, const uint8_t *src, size_t bytes) {
        if (!predicting() || count == projections || bytes > chunk) return;
        const size_t space = ((bytes + alignment - 1)/alignment + 2)*alignment;
        if (space > stride - used) return;

        auto &s = early[count];
        s.src = src;
        s.bytes = bytes;
        s.staged = model.read_mapped_block(src, bytes, base + slots*stride + used, space, &s.read);
        if (!s.staged) return;
        used += space;
        ++count;
    }

    void retire() {
        for (size_t i = 0; i < count; ++i) {
            auto &s = early[i];
            if (s.copying) ggml_backend_event_synchronize(s.copied.get());
            if (s.staged) s.read.finish();
            s.copying = false;
            s.staged = nullptr;
        }
        count = used = 0;
    }

    // The last confirmed read has its own ring slot. Start the next
    // prediction while it finishes, after all confirmed ranges are issued.
    template<class Predict>
    void finish_layer(ggml_backend_t backend, Predict predict) {
        static const bool overlap = [] {
            const char * v = std::getenv("DS4_N1X_OVERLAP_READS");
            return !v || !std::strcmp(v, "1");
        }();
        if (overlap && queued == 1 && predicting()) {
            launch_gate(backend);
        } else {
            flush(backend);
        }

        // Reuse the prediction buffer only after both its reads and its
        // CUDA copies have completed. The pending ring slot is independent.
        retire();
        predict();
        if (queued && count && !reported_overlap) {
            std::fprintf(stderr, "ds41: predicted reads before final confirmed upload\n");
            reported_overlap = true;
        }
        flush(backend);
        down = nullptr;
        graph = nullptr;
    }

    // Enqueue all remaining GPU copies before a consumer can use this batch.
    void flush(ggml_backend_t backend) {
        while (queued) submit_oldest(backend);
    }

    void send(const llama_model &model, ggml_backend_t backend, ggml_tensor *dst,
              const uint8_t *src, size_t offset, size_t bytes) {
        for (size_t i = 0; i < count; ++i) {
            auto &s = early[i];
            if (!s.staged || s.src != src || s.bytes != bytes) continue;
            const void *data = s.staged;
            s.staged = nullptr;
            if (!s.read.finish()) break; // retry as a confirmed read
            if (!reported) {
                std::fprintf(stderr, "ds41: reused predicted expert read\n");
                reported = true;
            }
            ggml_backend_tensor_set_async(backend, dst, data, offset, bytes);
            ggml_backend_event_record(s.copied.get(), backend);
            s.copying = true;
            return;
        }
        while (base && bytes >= 65536) {
            auto &s = ring[next];
            if (s.copying) {
                ggml_backend_event_synchronize(s.copied.get());
                s.copying = false;
            }
            s.src = src;
            s.dst = dst;
            s.offset = offset;
            s.bytes = std::min(bytes, chunk);
            s.staged = model.read_mapped_block(src, s.bytes, base + next*stride, stride, &s.read);
            next = (next + 1) % slots;
            ++queued;
            if (queued == depth) submit_oldest(backend);
            src += s.bytes;
            offset += s.bytes;
            bytes -= s.bytes;
        }
        if (bytes) {
            flush(backend);
            ggml_backend_tensor_set_async(backend, dst, src, offset, bytes);
        }
    }
};
