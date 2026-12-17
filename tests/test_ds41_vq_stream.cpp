#include "../cuda/ds41_vq_stream.h"
#include <cassert>
#include <cstring>

int main() {
    std::vector<unsigned char> input(2471);
    for (size_t i = 0; i < input.size(); ++i) input[i] = (i * 13) % 251;
    ds41_vq_stream plan;
    plan.spans.insert(plan.spans.end(), {{80, 96}, {512, 655}, {900, 1043}, {1500, 1647}});
    std::vector<unsigned char> expected(input.size() + 147);
    for (size_t i = 0; i < plan.spans.size(); ++i) {
        const auto s = plan.spans[i];
        const auto end = i+1 < plan.spans.size() ? plan.spans[i+1].src : input.size();
        memcpy(expected.data() + s.dst, input.data() + s.src, end - s.src);
    }
    for (size_t chunk = 1; chunk <= input.size() + 1; ++chunk) {
        auto walk = plan;
        std::vector<unsigned char> got(expected.size(), 0xff);
        for (size_t pos = 0; pos < input.size(); pos += chunk) {
            const size_t n = chunk < input.size() - pos ? chunk : input.size() - pos;
            assert(walk.visit(pos, n, [&](size_t src, size_t dst, size_t len, size_t pad) {
                assert(src >= pos && src + len <= pos + n && dst + len <= got.size());
                memset(got.data() + dst - pad, 0, pad);
                memcpy(got.data() + dst, input.data() + src, len);
                return true;
            }));
        }
        assert(got == expected);
    }
    assert(!plan.visit(0, input.size(), [](auto, auto, auto, auto) { return false; }));
    plan.spans[1].dst = 79;
    assert(!plan.visit(0, input.size(), [](auto, auto, auto, auto) { return true; }));
}
