"""Read original shards in place. Stage only expert misses into pinned memory."""

import collections
import ctypes as C
import hashlib
import json
import os
import time
import weakref
from pathlib import Path

import numpy as np
from gpu import (
    P,
    alloc,
    ck,
    cuda,
    free,
    get,
    guard,
    moe,
    mv,
    rust,
    scalar,
    unpack,
    upload,
)

root = Path(
    os.environ.get(
        "STC_ROOT", Path.home() / "models/OhRats/DeepSeek-V4.1-Flash-1214-STCQuant"
    )
)


class Shard:
    def __init__(self, i):
        p = (
            root
            / ("stc-1.5" if i < 47 else "stc2-2.19")
            / f"model-{i:05}-of-00048.safetensors"
        )
        with p.open("rb") as f:
            size = int.from_bytes(f.read(8), "little")
            if not 0 < size <= 100_000_000:
                raise ValueError(p)
            self.h = json.loads(f.read(size))
            self.start = f.tell()
        self.h.pop("__metadata__", None)
        self.file = None
        if 3 <= i <= 42:
            name = str(p)
            self.file = P(rust.stc_open(name, len(name.encode("utf-16-le")) // 2))
            if not self.file:
                raise OSError(name)
            weakref.finalize(self, rust.stc_close, self.file)
        self.data = np.memmap(p, "u1", "r")
        end = 0
        for t in sorted(self.h.values(), key=lambda a: a["data_offsets"][0]):
            begin, last = t["data_offsets"]
            if begin != end or last < begin:
                raise ValueError(p)
            end = last
        if self.start + end != len(self.data):
            raise ValueError(p)

    def __getitem__(self, k):
        t = self.h[k]
        typ = {
            "I32": "i4",
            "U8": "u1",
            "BF16": "u2",
            "F16": "f2",
            "F32": "f4",
            "F8_E4M3": "u1",
            "F8_E8M0": "u1",
        }[t["dtype"]]
        a, b = t["data_offsets"]
        return self.data[self.start + a : self.start + b].view(typ).reshape(t["shape"])

    def plain(self, k):
        t = self[k]
        if t.dtype == np.uint16:
            return (t.astype("u4") << 16).view("f4")
        return np.array(t, dtype="f4")

    def linear(self, k):
        if k + ".rans_slots" in self.h:
            rows, cols = map(int, self[k + ".shape"])
            a, b = self[k + ".rans_slots"], self[k + ".rans_scale"]
            if len(a) * 256 != rows * cols or a.shape[1] != 95:
                raise ValueError(k)
            return unpack(a, b), rows, cols
        w = self.plain(k + ".weight")
        return upload(w), *w.shape


BLOCKS = 5120 * 2304 // 256
SLOT_BYTES = 3 * BLOCKS * 57
SCALE_BYTES = 3 * BLOCKS * 2
SIZE = SLOT_BYTES + SCALE_BYTES


class Cache:
    def __init__(self, gb):
        self.limit = int(gb * 2**30 // SIZE)
        assert self.limit >= 6
        self.got = collections.OrderedDict()
        self.pinned = P()
        # Twelve spans, each rounded at both ends, plus alignment of the stage.
        self.cap = SIZE * 6 + (2 * 12 + 1) * 4096
        ck(cuda.cudaMallocHost(C.byref(self.pinned), self.cap))
        self.hits = self.miss = 0
        self.elapsed = 0
        self.read_seconds = 0.0
        self.routes = None

    def fetch(self, shard, i, ids):
        t0 = time.perf_counter()
        keys = [(i, int(j)) for j in ids]
        assert len(set(keys)) == 6
        if self.routes is not None:
            self.routes.append([i, *ids])
        for key in keys:
            if key in self.got:
                self.got.move_to_end(key)
        cold = [key for key in keys if key not in self.got]
        n = len(cold)
        self.miss += n
        self.hits += 6 - n
        if n:
            guard()
            offsets = []
            for _, j in cold:
                base = f"layers.{i}.ffn.experts.{j}.w"
                for suffix, width in [(".rans_slots", 57), (".rans_scale", 2)]:
                    for w in (1, 2, 3):
                        key = base + str(w) + suffix
                        lo, hi = shard.h[key]["data_offsets"]
                        if w == 1:
                            offsets.append(shard.start + lo)
                        expected = offsets[-1] + (w - 1) * BLOCKS * width
                        if hi - lo != BLOCKS * width or shard.start + lo != expected:
                            raise ValueError("noncontiguous expert data")
            ar = (C.c_uint64 * (n * 2))(*offsets)
            payload = (C.c_size_t * (n * 2))()
            issue = time.perf_counter()
            rc = rust.stc_read(
                shard.file,
                C.c_size_t(n),
                ar,
                self.pinned,
                C.c_size_t(self.cap),
                payload,
            )
            self.read_seconds += time.perf_counter() - issue
            if rc:
                raise OSError(f"overlapped expert read {rc}")
            for j, key in enumerate(cold):
                if len(self.got) >= self.limit:
                    _, a = self.got.popitem(last=False)
                else:
                    a = alloc(SIZE)
                self.got[key] = a
                ck(
                    cuda.cudaMemcpyAsync(
                        a, P(self.pinned.value + payload[2 * j]), SLOT_BYTES, 1, None
                    )
                )
                ck(
                    cuda.cudaMemcpyAsync(
                        P(a.value + SLOT_BYTES),
                        P(self.pinned.value + payload[2 * j + 1]),
                        SCALE_BYTES,
                        1,
                        None,
                    )
                )
            # Ensure the pinned stage is free before another layer writes to it.
            ck(cuda.cudaDeviceSynchronize())
        self.elapsed += time.perf_counter() - t0
        return [self.got[k] for k in keys]


def verify_decode(shard):
    # FP32 outputs of the publisher's Triton decoder on these exact slices.
    for key, digest in [
        (
            "layers.0.ffn.experts.0.w1",
            "114c381bb864e5d56acee7b8d370fcf256ae7ae709baea6c5834257b10e35b67",
        ),
        (
            "layers.0.attn.wq_a",
            "b45858a7a8b5c09747ce99a97f00ee7f431aaaa5ee5ae69e3bd8f776b7567f6d",
        ),
    ]:
        slot = shard[key + ".rans_slots"][:1024]
        scale = shard[key + ".rans_scale"][:1024]
        ref = scalar(slot, scale)
        assert hashlib.sha256(ref.tobytes()).hexdigest() == digest, key
        dev = unpack(slot, scale)
        np.testing.assert_allclose(get(dev, ref.size), ref, atol=1e-6, rtol=1e-5)
        free(dev)
    eg = Shard(47)
    data = [eg["layers.1.engram.embed.stc2_" + k][:128] for k in ("m", "scale", "s0")]
    np.testing.assert_allclose(
        scalar(*data)[::4096],
        [
            -0.6690595746,
            0.3973311484,
            -0.2714540958,
            0.77152282,
            0.107215956,
            -0.2493212521,
            1.231444955,
            0.4194006324,
        ],
        atol=1e-6,
    )


if __name__ == "__main__":
    guard()
    s = Shard(3)
    verify_decode(s)
    cache = Cache(6 * SIZE / 2**30)
    rng = np.random.default_rng(1234)
    x = rng.standard_normal(5120, dtype="f4")
    w = np.array([0.4, 0.35, 0.3, 0.2, 0.15, 0.1], dtype="f4")
    ids = [0, 1, 12, 95, 200, 383]
    p = cache.fetch(s, 0, ids)
    print("staged seconds", cache.elapsed)
    y = moe(p, x, w)
    t = time.perf_counter()
    for k in range(10):
        moe(p, x, w)
    print("fused ms", (time.perf_counter() - t) * 100, "rms", np.mean(y * y) ** 0.5)
    ref = np.zeros(5120, "f4")
    for j, weight in zip(ids, w):

        def dot(proj, z, j=j):
            key = f"layers.0.ffn.experts.{j}.w{proj}"
            a = unpack(s[key + ".rans_slots"], s[key + ".rans_scale"])
            res = mv((a, *map(int, s[key + ".shape"])), z)
            free(a)
            return res

        a = np.minimum(dot(1, x), 10)
        h = a / (1 + np.exp(-a)) * np.clip(dot(3, x), -10, 10)
        ref += dot(2, h * weight)
    print(
        "vs expanded max_abs",
        np.max(abs(ref - y)),
        "rel_rms",
        np.linalg.norm(ref - y) / np.linalg.norm(ref),
    )
    np.testing.assert_allclose(y, ref, atol=2e-5, rtol=2e-5)

    # Force mixed hits and misses with only six slots. Hits must survive
    # eviction even if the request uses them last.
    cache.fetch(s, 0, [2, 3, 4, 0, 1, 12])
    reloaded = moe(cache.fetch(s, 0, ids), x, w)
    assert (cache.hits, cache.miss) == (6, 12)
    np.testing.assert_array_equal(reloaded, y)
