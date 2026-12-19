"""Offline hVQ route replay. No model execution or residency changes."""

import argparse
import csv
from collections import Counter, OrderedDict
from dataclasses import dataclass
import heapq
import json
import math
from pathlib import Path
import struct
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/vq_calib"))
from ds41_vq_format import GGUFFile

PAGE = 2 << 20  # cuMemGetAllocationGranularity, N1X (both minimum and recommended)
LAYERS, EXPERTS, TOPK = 40, 384, 6
HEADER = struct.Struct("<4s5I")


def geometry(path):
    """Count only whole pages strictly owned by one expert in a page-aligned blob."""
    model = GGUFFile(str(path))
    pages = {}
    try:
        for layer in range(LAYERS):
            t = model.tensor(f"blk.{layer}.ffn_exps_vq.blob")
            head = model.vf.pread(t.abs_offset, 16 + 24 * EXPERTS)
            if struct.unpack_from("<4s3I", head) != (b"DQVL", 3, layer, EXPERTS):
                raise ValueError(f"Expected 1214 hVQ layer {layer}")
            slots = struct.unpack_from(f"<{3 * EXPERTS}Q", head, 16)
            if slots[0] < len(head) or slots[-1] >= t.nbytes or any(a >= b for a, b in zip(slots, slots[1:])):
                raise ValueError("Expected contiguous gate/up/down triplets")
            bounds = (*slots[::3], t.nbytes)
            for expert, (start, end) in enumerate(zip(bounds, bounds[1:])):
                first = (start + PAGE - 1) // PAGE
                count = end // PAGE - first
                if count <= 0:
                    raise ValueError("No private expert pages")
                pages[layer * EXPERTS + expert] = count
    finally:
        model.close()
    return pages


@dataclass
class Batch:
    request: str
    kind: int
    rows: int
    layers: list

    @property
    def phase(self):
        return "prefill" if self.kind == 1 else "decode"


def records(path, requests, selections=None, *, preserve_order=False):
    """Preserve verification batch boundaries, including rolled-back rows."""
    index = -1
    remaining = 0
    decoded = False
    with path.open("rb") as file:
        while raw := file.read(HEADER.size):
            if len(raw) != HEADER.size:
                raise ValueError("Truncated route header")
            magic, kind, n, layers, k, experts = HEADER.unpack(raw)
            if (magic, k, experts) != (b"RTE1", TOPK, EXPERTS) or kind > 3:
                raise ValueError("Wrong route trace format")
            if kind == 0:
                if remaining:
                    raise ValueError("Incomplete prefill")
                index += 1
                if index >= len(requests) or (n, layers) != (requests[index]["prompt"], requests[index]["cached"]):
                    raise ValueError(f"Request {index} does not match the trace")
                remaining, decoded = n - layers, False
                continue
            if index < 0 or not 0 < n <= 2048 or not 0 < layers <= LAYERS:
                raise ValueError("Invalid batch dimensions")
            if kind == 1:
                remaining -= n
                if decoded or remaining < 0 or (not remaining and layers != LAYERS):
                    raise ValueError("Invalid prefill boundary")
            else:
                decoded = True
                if remaining or layers != LAYERS:
                    raise ValueError("Incomplete model pass")
            ids = np.fromfile(file, dtype="<i4", count=layers*n*k)
            if ids.size != layers*n*k or ids.min() < 0 or ids.max() >= experts:
                raise ValueError("Truncated or invalid route IDs")
            ids = ids.reshape(layers, n, k)
            if (np.diff(np.sort(ids, axis=-1), axis=-1) == 0).any():
                raise ValueError("Router returned duplicate experts")
            if selections is not None:
                counter = selections[0 if kind == 1 else 1]
                for il, layer_rows in enumerate(ids):
                    hits = np.bincount(layer_rows.ravel(), minlength=EXPERTS)
                    counter[il] += hits
                    if kind > 1 and not requests[index]["case"].startswith("train-"):
                        selections[2, il] += hits
            if preserve_order:
                routes = [tuple(dict.fromkeys((row.ravel() + il*EXPERTS).tolist()))
                          for il, row in enumerate(ids)]
            else:
                routes = [tuple((np.unique(row) + il*EXPERTS).tolist()) for il, row in enumerate(ids)]
            yield Batch(requests[index]["case"], kind, n, routes)
    if remaining or index + 1 != len(requests):
        raise ValueError("Incomplete request trace")

def counts(batches):
    # One fetch per distinct expert in a layer visit, not per token.
    return Counter(i for batch in batches for visit in batch.layers for i in visit)


def cold_set(order, pages, target):
    cold = set()
    reclaimed = 0
    for i in order:
        if reclaimed >= target:
            break
        cold.add(i)
        reclaimed += pages[i]
    if reclaimed < target:
        raise ValueError("Target exceeds the private pages in all layers")
    return cold


class Slots:
    """Recycle a private span into another expert of the same size."""

    def __init__(self, pages, hot, policy, training, half_life):
        self.pages = pages
        self.policy = policy
        self.half_life = half_life
        self.time = 0
        self.scores = {}
        self.pools = {}
        for size in set(pages.values()):
            self.pools[size] = OrderedDict.fromkeys(i for i in hot if pages[i] == size)
        if policy == "decay":
            for batch in training:
                self.time += 1
                for visit in batch.layers:
                    self.touch(visit)
            self.heaps = {}
            for size, pool in self.pools.items():
                self.rebuild(size, pool)

    def touch(self, visit):
        # Log-domain scores share a clock. Discount one contribution per
        # distinct expert per batch, including speculative rows and prefill.
        for i in visit:
            old = self.scores.get(i, -math.inf)
            self.scores[i] = self.time + self.half_life * math.log2(
                1 + 2 ** ((old - self.time) / self.half_life))

    def rebuild(self, size, pool):
        heap = [(self.scores.get(i, -math.inf), i) for i in pool]
        heapq.heapify(heap)
        self.heaps[size] = heap

    def access(self, visit, missing, hot):
        if self.policy == "decay":
            # Remove all touched entries from contention until eviction ends.
            self.touch(visit)
            for i in missing:
                heap = self.heaps[self.pages[i]]
                while heap:
                    value, victim = heapq.heappop(heap)
                    if victim in hot and self.scores.get(victim, -math.inf) == value:
                        del hot[victim]
                        break
                else:
                    raise ValueError("Too few equal-sized slots for this layer")
            for i in visit:
                hot[i] = None
                heapq.heappush(self.heaps[self.pages[i]], (self.scores[i], i))
            for size, heap in self.heaps.items():
                if len(heap) > 3 * len(self.pools[size]):
                    self.rebuild(size, (i for i in hot if self.pages[i] == size))
            return
        for i in visit:
            pool = self.pools[self.pages[i]]
            pool[i] = None
            pool.move_to_end(i)
            hot[i] = None
        if missing:
            protected = set(visit)
            for i in missing:
                pool = self.pools[self.pages[i]]
                if not pool:
                    raise ValueError("Empty size class")
                victim, _ = pool.popitem(last=False)
                if victim in protected:
                    raise ValueError("Too few equal-sized slots for this layer")
                del hot[victim]


def pager_curve(run, targets, layers, model=None):
    """Replay the live flat-GGUF pager with a fixed budget and first-use order."""
    if not 2 <= layers <= 15 or any(not 0 <= t <= (layers - 1)*1024 for t in targets):
        raise ValueError("Expected 2..15 layers and at most 1024 MiB per layer after the first")
    meta = json.loads((run / "meta.json").read_text())
    sizes = geometry(model or Path(meta["command"][meta["command"].index("-m") + 1]))
    rows = [json.loads(line) for line in (run / "requests.jsonl").read_text().splitlines()]
    if not rows or rows[-1]["case"] != "complete":
        raise ValueError("Run did not complete")
    requests = [r for r in rows if "prompt" in r]
    tokens = sum(r["generated"] for r in requests)
    if not tokens:
        raise ValueError("Expected generated tokens")
    batches = list(records(run / "routes.bin", requests, preserve_order=True))
    for target in targets:
        result = pager_stats(batches, sizes, layers, target)
        yield dict(layers=layers, target_mib=target, **result, generated=tokens,
                   decode_mib_per_token=round(result["decode_mib"]/tokens, 4))


def pager_stats(batches, sizes, layers, target):
    first = 24
    hot = OrderedDict()
    freed = 0
    for il in range(first, first + layers):
        released = 0
        for expert in range(1, EXPERTS):  # persistent kernels always use expert zero
            key = il*EXPERTS + expert
            if released*layers < target:
                released += sizes[key]*2
            else:
                hot[key] = None
        freed += released
    slots = Slots(sizes, hot, "slots", (), 0)
    stats = Counter()
    for batch in batches:
        n = 0
        for visit in batch.layers[first:first+layers]:
            used = tuple(i for i in visit if i % EXPERTS)
            missing = [i for i in used if i not in hot]
            slots.access(used, missing, hot)
            stats[batch.phase+"_mib"] += 2*sum(sizes[i] for i in missing)
            n += len(missing)
        stats[batch.phase+"_misses"] += n
        if batch.phase == "decode":
            stats["decode_rounds"] += 1
            stats["rounds_with_reads"] += int(n > 0)
            stats["peak_misses"] = max(n, stats["peak_misses"])
    return dict(released_mib=freed, **stats)


def simulate(batches, pages, order, target, policy, cases=None, training=(), half_life=32):
    """Static borrows for one layer. LRU pins each layer's entire routed union."""
    if policy == "late":
        # Protect layers visited on every full prefill chunk. The remaining
        # cache is shared among layers 20..39 for this specific model.
        pages = {i: n for i, n in pages.items() if i >= 20 * EXPERTS}
        order = [i for i in order if i in pages]
    cold = cold_set(order, pages, target)
    hot = OrderedDict.fromkeys(i for i in order if i not in cold)
    slots = Slots(pages, hot, policy, training, half_life) if policy in ("slots", "decay", "late") else None
    capacity = sum(pages.values()) - target
    used = sum(pages[i] for i in hot)
    stats = {phase: Counter() for phase in ("prefill", "decode")}
    for batch in batches:
        if slots:
            slots.time += 1
        row = Counter()
        row["batches"] += 1
        row["rows"] += batch.rows
        demand = 0
        misses = 0
        for visit in batch.layers:
            if policy == "late" and visit[0] not in pages:
                continue
            missing = [i for i in visit if i not in hot]
            transfer = sum(pages[i] for i in missing)
            demand += transfer
            misses += len(missing)
            row["visits"] += 1
            row["layer_misses"] += int(bool(missing))
            row["requests"] += len(visit)
            row["misses"] += len(missing)
            row["peak_layer_mib"] = max(row["peak_layer_mib"], transfer * 2)
            if slots:
                slots.access(visit, missing, hot)
            elif policy == "lru":
                for i in visit:
                    hot[i] = None
                    hot.move_to_end(i)
                used += transfer
                while used > capacity:
                    if len(hot) <= len(visit):
                        raise ValueError("Target leaves too little space for a routed layer")
                    victim, _ = hot.popitem(last=False)
                    used -= pages[victim]
        row["batch_misses"] += int(bool(demand))
        row["read_mib"] += demand * 2
        row["peak_batch_mib"] = demand * 2
        row[f"rounds_{min(misses, 3)}_misses"] = 1  # 3 means three or more
        row["peak_misses"] = misses
        update(stats[batch.phase], row)
        if cases is not None:
            update(cases[batch.request][batch.phase], row)
    return stats


def update(total, row):
    for key, value in row.items():
        if key.startswith("peak_"):
            total[key] = max(total[key], value)
        else:
            total[key] += value


def replay(run, targets, model=None, per_case=False, counts_csv=None, half_life=32):
    if not math.isfinite(half_life) or half_life <= 0:
        raise ValueError("Expected a positive half-life")
    meta = json.loads((run / "meta.json").read_text())
    pages = geometry(model or Path(meta["command"][meta["command"].index("-m") + 1]))
    rows = [json.loads(line) for line in (run / "requests.jsonl").read_text().splitlines()]
    if not rows or rows[-1]["case"] != "complete":
        raise ValueError("Run did not complete")
    requests = [r for r in rows if "prompt" in r]
    selections = np.zeros((3, LAYERS, EXPERTS), dtype=np.int64) if counts_csv else None
    batches = list(records(run / "routes.bin", requests, selections))
    if counts_csv:
        with counts_csv.open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["layer", "expert", "private_mib", "prefill_selections", "decode_selections", "test_decode_selections"])
            for key, count in pages.items():
                il, expert = divmod(key, EXPERTS)
                writer.writerow([il, expert, count * 2, *selections[:, il, expert]])
    training = [b for b in batches if b.request.startswith("train-")]
    test = [b for b in batches if not b.request.startswith("train-")]
    if not training or not any(b.kind == 3 for b in test):
        raise ValueError("Missing calibration or graph replay")
    generated = sum(r["generated"] for r in requests if not r["case"].startswith("train-"))
    visits = counts(training)
    order = sorted(pages, key=lambda i: (visits[i], i))
    # Perfect hindsight is an optimistic bound for a fixed set, never
    # a deployable score. Prioritize avoiding decode-time reads.
    future = counts(b for b in test if b.phase == "decode")
    oracle = sorted(pages, key=lambda i: (future[i], i))
    info = dict(half_life=half_life, calibration_batches=len(training), test_batches=len(test),
                graph_batches=sum(b.kind == 3 for b in test), generated=generated,
                prefill_layers=sorted({len(b.layers) for b in test if b.kind == 1}),
                private_mib=sum(pages.values()) * 2,
                decode_untouched_mib=sum(pages[i] * 2 for i in pages if not future[i]))
    details = {r["case"]: r["generated"] for r in requests if not r["case"].startswith("train-")}
    if sum(details.values()) != generated or not generated:
        raise ValueError("Expected distinct cases and generated tokens")
    print(json.dumps(info))
    results = []
    for gib in targets:
        if not math.isfinite(gib) or gib < 0:
            raise ValueError("Expected a nonnegative GiB target")
        target = math.ceil(gib * 512)
        for policy in ("static", "lru", "slots", "decay", "late", "hindsight"):
            rank = oracle if policy == "hindsight" else order
            cases = {case: dict(generated=n, prefill=Counter(), decode=Counter()) for case, n in details.items()}
            stats = simulate(test, pages, rank, target, policy, cases, training, half_life)
            pre, dec = stats["prefill"], stats["decode"]
            result = dict(target_gib=gib, policy=policy,
                          prefill=pre, decode=dec, generated=generated, cases=cases)
            results.append(result)
            print(f"{gib:6.2f} GiB {policy:10} prefill {pre['read_mib']:6} MiB "
                  f"decode {dec['read_mib']:6} MiB ({dec['read_mib']/generated:6.2f} MiB/token) "
                  f"rounds with misses {dec['batch_misses']}/{dec['batches']}")
            if per_case and policy == "slots":
                for name, result in cases.items():
                    d = result["decode"]
                    print(f"  {name:18} {d['batch_misses']:4}/{d['batches']:4} decode rounds "
                          f"{d['read_mib']:5} MiB, {d['peak_misses']} peak misses/round")
    return dict(info=info, results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--reclaim-gib", type=float, nargs="+")
    parser.add_argument("--model", type=Path, help="Local flat hVQ GGUF if the capture path has moved")
    parser.add_argument("--json", type=Path)
    parser.add_argument("--per-case", action="store_true", help="Show equal-sized LRU slot misses for each request")
    parser.add_argument("--counts-csv", type=Path, help="All observed selections per expert, including calibration")
    parser.add_argument("--half-life", type=float, default=32, help="Popularity half-life in forward batches")
    parser.add_argument("--pager-layers", type=int, help="Replay the fixed-budget live pager from layer 24, including warmup")
    args = parser.parse_args()
    if args.reclaim_gib is None:
        args.reclaim_gib = [0, 0.5, 1, 2, 4, 5, 8] if args.pager_layers is None else range(args.pager_layers)
    if args.pager_layers is not None:
        if not 2 <= args.pager_layers <= 15:
            parser.error("Use 2..15 pager layers")
        if args.per_case or args.counts_csv or any(not math.isfinite(t) or t < 0 for t in args.reclaim_gib):
            parser.error("Pager mode needs nonnegative budgets and emits aggregate counters only")
        targets = [math.ceil(t*1024) for t in args.reclaim_gib]
        try:
            results = list(pager_curve(args.run, targets, args.pager_layers, args.model))
        except ValueError as error:
            parser.error(str(error))
        for result in results:
            print(json.dumps(result))
        if args.json:
            args.json.write_text(json.dumps(results, indent=2) + "\n")
        sys.exit(0)
    report = replay(args.run, args.reclaim_gib, args.model, args.per_case, args.counts_csv, args.half_life)
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n")
