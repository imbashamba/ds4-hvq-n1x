"""Single-sequence 1214 diagnostic. All keys fit the window and index top-k."""

import argparse
import math
import time
from pathlib import Path

import numpy as np
from gpu import available, guard, host, moe, mv, scalar, upload
from inputs import inputs
from weights import SIZE, Cache, Shard, root

CASES = [
    ("2+2=", "4"),
    ("Capital of France?", "Paris is the capital of France."),
    ("17+25=", "42"),
]


def norm(x):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-20)


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -80, 80)))


def mix(x, proj, scale, base):
    a = mv(proj, norm(x.ravel())) * scale + base
    pre = sigmoid(a[:4]) + 1e-6
    post = 2 * sigmoid(a[4:8])
    c = a[8:].reshape(4, 4)
    c = np.exp(c - c.max(1, keepdims=True))
    c = c / c.sum(1, keepdims=True) + 1e-6
    c /= c.sum(0, keepdims=True) + 1e-6
    for _ in range(19):
        c /= c.sum(1, keepdims=True) + 1e-6
        c /= c.sum(0, keepdims=True) + 1e-6
    return pre, post, c


def rope(pos, ratio):
    theta = 160000 if ratio else 10000
    freq = theta ** (-np.arange(32, dtype="f8") / 32)
    if ratio:

        def correction(n):
            return 32 * math.log(65536 / (2 * math.pi * n)) / math.log(theta)

        lo = math.floor(correction(32))
        hi = math.ceil(correction(1))
        ramp = np.clip((np.arange(32) - lo) / (hi - lo), 0, 1)
        freq *= 1 - ramp + ramp / 16
    return np.exp(1j * freq * pos).astype("c8")


def rotate(x, z):
    x[..., -64:].view("c8")[:] *= z
    return x


def engram_w(s, key):
    w = s[key + ".weight"]
    e = np.arange(256)
    lut = (
        (1 - 2 * (e >> 7))
        * np.exp2(np.maximum(1, ((e >> 3) & 15)) - 7)
        * (((e >> 3) & 15 != 0) + (e & 7) * 0.125)
    )
    assert not ((w & 127) == 127).any()
    scale = np.exp2(s[key + ".scale"].astype("f4") - 127)
    y = lut.astype("f4")[w].reshape(800, 32, 192, 32)
    y *= scale[:, None, :, None]
    return upload(y), 25600, 6144


class Layer:
    def __init__(self, i, cfg, metadata):
        self.metadata = metadata
        self.i = i
        self.sh = sh = Shard(3 + i)
        key = f"layers.{i}."
        self.r = cfg["compress_ratios"][i]
        self.src = i in cfg["kv_source_layer_ids"]
        self.w = {}
        for k in (
            "attn.wq_a",
            "attn.wq_b",
            "attn.wkv",
            "attn.wo_a",
            "attn.wo_b",
            "ffn.shared_experts.w1",
            "ffn.shared_experts.w2",
            "ffn.shared_experts.w3",
            "ffn.gate",
        ):
            self.w[k] = sh.linear(key + k)
        if self.src:
            for k in ["attn.compressor.wkv"] + (
                ["attn.compressor.wgate"] if self.r == 2 else []
            ):
                self.w[k] = sh.linear(key + k)
            self.cn = sh.plain(key + "attn.compressor.norm.weight")
        self.mix = []
        self.norm = []
        for name in ("attn", "ffn"):
            b = key + "hc_" + name
            t = sh.plain(b + "_fn")
            self.mix.append(
                (
                    (upload(t), *t.shape),
                    np.repeat(sh.plain(b + "_scale"), [4, 4, 16]),
                    sh.plain(b + "_base"),
                )
            )
            self.norm.append(sh.plain(key + name + "_norm.weight"))
        self.sink = sh.plain(key + "attn.attn_sink")
        self.qn = sh.plain(key + "attn.q_norm.weight")
        self.kn = sh.plain(key + "attn.kv_norm.weight")
        self.bias = sh.plain(key + "ffn.gate.bias")
        if i in (1, 14):
            self.lid = int(i == 14)
            self.eg = eg = Shard(47 + self.lid)
            self.pre = key + "engram."
            self.proj = engram_w(eg, self.pre + "wkv")
            self.qk = eg.plain(self.pre + "q_weight") * eg.plain(self.pre + "k_weight")
        # The direct reader only needs header offsets after dense upload.
        del sh.data
        self.kv = np.empty((128, 512), "f4")
        self.compress = np.empty((128, 512), "f4")

    def engram(self, x, ids):
        lookup, mult, primes = self.metadata
        tokens = lookup[(ids[::-1] + [2] * 3)[:4]]
        hashids = np.bitwise_xor.accumulate(tokens * mult[self.lid])[1:]
        p = primes[self.lid].ravel()
        idx = np.repeat(hashids, 8) % p + np.cumsum(p) - p
        key = self.pre + "embed.stc2_"
        a, b, s = (self.eg[key + k][idx] for k in ["m", "scale", "s0"])
        y = scalar(a, b, s)
        kv = mv(self.proj, y).reshape(5, 5120)
        dot = (norm(x) * norm(kv[:4]) * self.qk).sum(1) / math.sqrt(5120)
        gate = sigmoid(np.copysign(np.sqrt(np.maximum(abs(dot), 1e-6)), dot))
        return x + gate[:, None] * kv[4]

    def attn(self, x, pos, comp):
        def a(k, x, g=1):
            return mv(self.w["attn." + k], x, g)

        z = rope(pos, self.r)
        q = rotate(a("wq_b", norm(a("wq_a", x)) * self.qn).reshape(64, 512), z)
        self.kv[pos] = rotate(norm(a("wkv", x)) * self.kn, z)
        kv = self.kv[: pos + 1]
        if self.src:
            v = a("compressor.wkv", x)
            if self.r == 2:
                g = a("compressor.wgate", x)
                if pos % 2 == 0:
                    self.hold = (v, g)
                else:
                    u, h = self.hold
                    v = u * sigmoid(h - g) + v * sigmoid(g - h)
            if (pos + 1) % self.r == 0:
                self.compress[pos // self.r] = rotate(
                    norm(v) * self.cn, rope(pos + 1 - self.r, self.r)
                )
            comp = self.compress[: (pos + 1) // self.r]
        if self.r:
            assert len(comp) == (pos + 1) // self.r
            kv = np.concatenate([kv, comp])
        scores = q @ kv.T / math.sqrt(512)
        mx = np.maximum(self.sink, scores.max(1))
        zeta = np.exp(scores - mx[:, None])
        probs = zeta / (zeta.sum(1) + np.exp(self.sink - mx))[:, None]
        o = rotate(probs @ kv, z.conj())
        return a("wo_b", a("wo_a", o.ravel(), 8)), comp

    def ffn(self, x, cache):
        scores = np.sqrt(np.logaddexp(0, mv(self.w["ffn.gate"], x)))
        ids = np.argsort(-(scores + self.bias))[:6]
        weights = scores[ids]
        weights *= 1.5 / weights.sum()

        def shared(i, x):
            return mv(self.w[f"ffn.shared_experts.w{i}"], x)

        g = np.minimum(shared(1, x), 10)
        sh = shared(2, g * sigmoid(g) * np.clip(shared(3, x), -10, 10))
        return sh + moe(cache.fetch(self.sh, self.i, ids), x, weights)

    def forward(self, x, pre, ids, comp, cache):
        if self.i in (1, 14):
            x = self.engram(x, ids)
        for i in range(2):
            v = norm(pre @ x) * self.norm[i]
            pre, post, c = mix(x, *self.mix[i])
            if i == 0:
                y, comp = self.attn(v, len(ids) - 1, comp)
            else:
                y = self.ffn(v, cache)
            x = c.T @ x + post[:, None] * y
        return x, pre, comp


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--cache-gib", type=int, default=36)
    parser.add_argument(
        "--routes",
        type=Path,
        help="Add the median case and save selected layer/expert IDs",
    )
    args = parser.parse_args()
    cases = CASES.copy()
    if args.routes:
        cases.append(
            (
                (
                    "Review the following latency measurements from three runs of a storage benchmark. "
                    "Each run used the same drive, firmware version, temperature limit and queue depth. "
                    "All measurements include setup and completion time. The first run took 38 seconds. "
                    "The second took 47 seconds. The third took 42 seconds. To reduce the effect of "
                    "outliers the reviewer wants the median, rather than the arithmetic mean. What is "
                    "the median duration in seconds? Reply with just the integer."
                ),
                "42",
            )
        )
    if args.repeat < 1 or not 1 <= args.cache_gib <= 36:
        parser.error("use positive repeats and 1..36 GiB")
    guard()
    tokenizer, prompts, lookup, mult, primes, cfg = inputs(root, [q for q, _ in cases])
    assert cfg["kv_source_layer_ids"] == [2, 8, 14, 20] and cfg["index_topk"] >= 128
    assert len(lookup) == 129280 and lookup.max() == 99091
    start = time.perf_counter()
    print("available GiB", available(), host())
    cache = Cache(args.cache_gib)
    if args.routes:
        cache.routes = []
    emb = Shard(2)
    head = Shard(43)
    nw = head.plain("norm.weight")
    output = head.linear("head")
    layers = []
    for i in range(40):
        guard()
        layers.append(Layer(i, cfg, (lookup, mult, primes)))
        if i % 5 == 4:
            print(
                "loaded",
                i + 1,
                round(time.perf_counter() - start, 2),
                "free",
                round(available(), 2),
                round(host(), 2),
            )
    baseline = {}
    for repeat in range(args.repeat):
        start = time.perf_counter()
        before = (cache.hits, cache.miss, cache.elapsed, cache.read_seconds)
        for task, prompt in enumerate(prompts):
            # Reset KV logically. Every visible row is overwritten from position zero.
            ids = []
            generated = []
            for pos in range(min(len(prompt) + 11, 128)):
                guard()
                prev = (cache.miss, cache.elapsed, cache.read_seconds)
                t = time.perf_counter()
                ids.append(prompt[pos] if pos < len(prompt) else generated[-1])
                x = np.tile(
                    (emb["embed.weight"][ids[-1]].astype("u4") << 16).view("f4"), (4, 1)
                )
                pre = np.array([1, 0, 0, 0], "f4")
                comp = None
                for layer in layers:
                    x, pre, comp = layer.forward(x, pre, ids, comp, cache)
                logits = mv(output, norm(pre @ x) * nw)
                if not np.isfinite(logits).all():
                    raise ValueError("nonfinite logits")
                tok = int(logits.argmax())
                print(
                    "token",
                    pos,
                    "sec",
                    round(time.perf_counter() - t, 3),
                    "miss",
                    cache.miss - prev[0],
                    "stage",
                    round(cache.elapsed - prev[1], 3),
                    "read",
                    round(cache.read_seconds - prev[2], 4),
                    "free",
                    round(available(), 2),
                    "host",
                    round(host(), 2),
                    "top",
                    tok,
                )
                if pos >= len(prompt) - 1:
                    generated.append(tok)
                    if tok == 1:
                        break
            answer = tokenizer.decode(generated[:-1], skip_special_tokens=False)
            print(cases[task][0], repr(answer), generated)
            assert generated[-1] == 1 and answer == cases[task][1]
            assert baseline.setdefault(task, generated) == generated
        read = cache.read_seconds - before[3]
        gb = (cache.miss - before[1]) * SIZE / 1e9
        elapsed = time.perf_counter() - start
        print(
            "pass",
            repeat + 1,
            "seconds",
            round(elapsed, 3),
            "hits",
            cache.hits - before[0],
            "miss",
            cache.miss - before[1],
            "stage",
            round(cache.elapsed - before[2], 3),
            "read seconds",
            round(read, 3),
            "payload GB",
            round(gb, 3),
            "GB/s during reads",
            round(gb / read, 3) if read else None,
            "GB/s overall",
            round(gb / elapsed, 3),
        )

    if args.routes:
        np.save(
            args.routes, np.asarray(cache.routes, dtype=np.uint16), allow_pickle=False
        )


if __name__ == "__main__":
    run()
