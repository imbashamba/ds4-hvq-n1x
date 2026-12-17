#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

// Source boundaries are monotonic. A staging chunk can split a payload
// anywhere, including exactly at the next payload's first byte.
struct ds41_vq_stream {
    struct span { uint64_t src, dst; };
    std::vector<span> spans{{0, 0}};
    std::size_t index = 0;

    template<class Emit>
    bool visit(uint64_t pos, uint64_t size, Emit emit) {
        const uint64_t end = pos + size;
        while (pos < end) {
            const span cur = spans[index];
            if (pos < cur.src) return false;
            uint64_t next = end;
            if (index + 1 < spans.size() && spans[index + 1].src < next)
                next = spans[index + 1].src;
            if (next <= pos) {
                if (next != pos) return false;
                ++index;
                continue;
            }
            const uint64_t dst = cur.dst + (pos - cur.src);
            uint64_t pad = 0;
            if (index && pos == cur.src) {
                const span prev = spans[index - 1];
                const uint64_t written = prev.dst + (pos - prev.src);
                if (written > dst || dst - written > 127) return false;
                pad = dst - written;
            }
            if (!emit(pos, dst, next - pos, pad)) return false;
            pos = next;
        }
        return true;
    }
};
