"""Stage the busy-first BF16 experiment outside the serving sources."""

from pathlib import Path
import re


OUT = Path("target/hvq-order")
MMA = Path("cuda/ds41_vq_prefill_mma.cuh")
START = "    uint32_t k = 0;\n    for (uint32_t e = 0; e < n_total_expert; e++)\n"
END = "        for (uint32_t t0 = 0; t0 < cnt[e]; t0 += bn) {"
ORDER = """
// The pair offsets still use expert ID. Sort only the host work list.
// Equal counts preserve ID order. Fall back for larger models or chunks.
static bool vqm_busy_first = true;
static bool vqm_order(uint16_t *order, const uint32_t *cnt, uint32_t n) {
    if (n > 384) return false;
    uint16_t next[2049] = {};
    uint32_t max_count = 0;
    for (uint32_t e = 0; e < n; ++e) {
        if (cnt[e] > 2048) return false;
        if (cnt[e] > max_count) max_count = cnt[e];
        ++next[cnt[e]];
    }
    uint16_t base = 0;
    for (int c = (int)max_count; c >= 0; --c) {
        uint16_t count = next[c];
        next[c] = base;
        base += count;
    }
    for (uint32_t e = 0; e < n; ++e) order[next[cnt[e]]++] = (uint16_t)e;
    return true;
}

"""
LOOP = """    uint32_t k = 0;
    uint16_t order[384];
    const bool busy = flat && vqm_busy_first && vqm_order(order, cnt, n_total_expert);
    for (uint32_t j = 0; j < n_total_expert; ++j) {
        const uint32_t e = busy ? order[j] : j;
"""


def stage():
    src = MMA.read_text(encoding="utf8")
    if src.count(START + END) != 1:
        raise ValueError("BF16 work list changed")
    src = src.replace(START + END, LOOP + END)
    end = src.index("    /* Gather, gate", src.index(LOOP))
    src = src[:end] + "    }\n" + src[end:]
    (OUT / "cuda").mkdir(parents=True, exist_ok=True)
    (OUT / MMA).write_text(ORDER + src, encoding="utf8")
    for file in ("ds4_cuda.cu", "ds4_ds41_gpu.cuh"):
        # Avoid -I. on Windows, where VERSION shadows the standard <version>.
        def relative(match):
            prefix, name = match.groups()
            if name in ("ds4_ds41_gpu.cuh", MMA.as_posix()):
                return match[0]
            return prefix + "../../" + name + '"'

        source = Path(file).read_text(encoding="utf8")
        source = re.sub(r'^(\s*#\s*include\s*")([^"]+)"', relative, source, flags=re.M)
        (OUT / file).write_text(source, encoding="utf8")


if __name__ == "__main__":
    stage()
