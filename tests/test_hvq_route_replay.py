"""Offline tests for the hVQ expert page replay. No CUDA or model required."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "native/windows"))
import hvq_route_replay as replay


class ReplayTests(unittest.TestCase):
    def test_record_counts_and_layer_union(self):
        header = replay.HEADER.pack
        ids = np.tile(np.arange(6, dtype="<i4"), (40, 2, 1))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "routes.bin"
            start = header(b"RTE1", 0, 5, 1, 6, 384)
            block = header(b"RTE1", 1, 2, 20, 6, 384) + ids[:20].tobytes()
            last = header(b"RTE1", 1, 2, 40, 6, 384) + ids.tobytes()
            graph = header(b"RTE1", 3, 2, 40, 6, 384) + ids.tobytes()
            req = [dict(case="a", prompt=5, cached=1)]
            path.write_bytes(start + block + last + graph)
            counts = np.zeros((3, 40, 384), dtype=np.int64)
            batches = list(replay.records(path, req, counts))
            self.assertEqual([20, 40, 40], [len(b.layers) for b in batches])
            self.assertEqual(4, counts[0, 0, 0])
            self.assertEqual(2, counts[1, 39, 5])
            self.assertEqual(2, counts[2, 39, 5])
            self.assertEqual(3, replay.counts(batches)[0])
            self.assertEqual(2, replay.counts(batches)[39*384])
            for bad in (block, start + block, start + block + last + graph[:-1],
                        start + block + last + graph[:-4] + bytes(4)):
                path.write_bytes(bad)
                with self.assertRaises(ValueError):
                    list(replay.records(path, req))

    def test_pager_skips_pinned_zero_and_rounds_per_layer(self):
        base = 24*replay.EXPERTS
        sizes = {i: 2 for i in range(base, base + 2*replay.EXPERTS)}
        sizes[base+1] = sizes[base+2] = 3
        visit = [()] * 24 + [(base, base+1), (base+replay.EXPERTS,)]
        seq = [replay.Batch("a", 1, 1, visit), replay.Batch("a", 3, 1, visit)]
        stats = replay.pager_stats(seq, sizes, 2, 1)
        self.assertEqual(10, stats["released_mib"])
        self.assertEqual(6, stats["prefill_mib"])
        self.assertEqual(0, stats["decode_mib"])
        self.assertEqual(0, replay.pager_stats(seq, sizes, 2, 0)["prefill_mib"])

    def test_pager_preserves_first_occurrence_for_eviction(self):
        ids = np.tile(np.array([5, 3, 0, 1, 4, 2], dtype="<i4"), (40, 2, 1))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "routes.bin"
            hdr = replay.HEADER.pack
            path.write_bytes(hdr(b"RTE1", 0, 2, 0, 6, 384)
                             + hdr(b"RTE1", 1, 2, 40, 6, 384) + ids.tobytes())
            req = [dict(case="a", prompt=2, cached=0)]
            batch, = replay.records(path, req, preserve_order=True)
            self.assertEqual((5, 3, 0, 1, 4, 2), batch.layers[0])

    def test_slot_reuse_protects_entire_visit(self):
        pages = {0: 2, 1: 2, 2: 2, 3: 3}
        batches = [replay.Batch("a", 1, 1, [(0, 1)]),
                   replay.Batch("b", 3, 1, [(0, 1)]),
                   replay.Batch("b", 3, 1, [(2,)])]
        for policy in ("lru", "slots", "decay"):
            self.assertEqual(0, replay.simulate(batches, pages, list(pages), 0, policy)["prefill"]["read_mib"])
            stats = replay.simulate(batches, pages, list(pages), 2, policy)
            self.assertEqual(4, stats["prefill"]["read_mib"])
            self.assertEqual(4, stats["decode"]["read_mib"])
            self.assertEqual(1, stats["decode"]["batch_misses"])
            self.assertEqual(1, stats["decode"]["rounds_0_misses"])
            with self.assertRaises(ValueError):
                replay.simulate(batches, pages, list(pages), 6, policy)

    def test_decay_protects_often_used_expert(self):
        pages = {0: 2, 1: 2, 2: 2}
        # Expert 1 was used often, but 2 was used last. The new request
        # asks for 0 and then 1. LRU must reload both. Decay evicts 2.
        training = [replay.Batch("train", 2, 1, [(1,)])] * 8
        training.append(replay.Batch("train", 2, 1, [(2,)]))
        queries = [replay.Batch("a", 2, 1, [(0,)]), replay.Batch("b", 2, 1, [(1,)])]
        for policy, expected in (("slots", 2), ("decay", 1)):
            stats = replay.simulate(queries, pages, [0, 1, 2], 2, policy, training=training)
            self.assertEqual(expected, stats["decode"]["misses"])

    def test_late_only(self):
        mid = 20 * replay.EXPERTS
        pages = {0: 2, mid: 2, mid + 1: 2}
        batches = [replay.Batch("a", 1, 1, [(0,)]), replay.Batch("a", 3, 1, [(0,), (mid,)])]
        stats = replay.simulate(batches, pages, list(pages), 2, "late")
        self.assertEqual(0, stats["prefill"]["read_mib"])
        self.assertEqual(4, stats["decode"]["read_mib"])

    def test_size_classes_and_static_borrowing(self):
        pages = {0: 3, 1: 2, 2: 3}
        batches = [replay.Batch("a", 3, 1, [(0,)])] * 2
        fixed = replay.simulate(batches, pages, list(pages), 3, "static")
        self.assertEqual(12, fixed["decode"]["read_mib"])
        same = replay.simulate(batches, pages, list(pages), 3, "slots")
        self.assertEqual(6, same["decode"]["read_mib"])
        with self.assertRaises(ValueError):
            replay.cold_set(list(pages), pages, 9)


if __name__ == "__main__":
    unittest.main()
