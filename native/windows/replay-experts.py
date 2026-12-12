"""Replay N1X 1017 equal-seed logs. Train hot IDs on a separate conversation."""

import argparse
import csv
import math
import sys
from collections import Counter, defaultdict
from ctypes import c_float
from pathlib import Path


LAYERS = 40
EXPERTS = 384
FANOUT = 6
SEED_ROWS = 128
CLASSES = 8
HALF_LIFE = 128


def read_trace(path):
    layout = {}
    events = []
    with path.open(encoding="utf-8", errors="replace") as log:
        for line_no, line in enumerate(log, 1):
            if not line.startswith("n1x-routes "):
                continue
            fields = line.split()
            layer, bank, slots, stride, rows, misses = map(int, fields[1:7])
            shape = bank, slots, stride
            if layout.setdefault(layer, shape) != shape or min(slots, stride, rows) <= 0:
                raise ValueError(f"{path}:{line_no}: inconsistent cache layout")
            # Zero-output chunks omit the last FFN. Every batch still starts at layer zero.
            if not layer:
                valid = not events or events[-1][0] in (LAYERS - 1, LAYERS - 2)
            else:
                valid = events and (events[-1][0], events[-1][1]) == (layer - 1, rows)
            if not valid or len(fields) < 8:
                raise ValueError(f"{path}:{line_no}: incomplete batch")
            # Bypassed batches carry counts. Slot lookups preserve first-use order.
            wide = ":" in fields[7]
            ids = {}
            for entry in fields[7:]:
                expert, _, count = entry.partition(":")
                ids[int(expert)] = int(count or 1)
            if (len(ids) != len(fields) - 7 or min(ids) < 0 or max(ids) >= EXPERTS
                    or min(ids.values()) < 1 or (wide and sum(ids.values()) != FANOUT * rows)):
                raise ValueError(f"{path}:{line_no}: malformed routes")
            events.append((layer, rows, wide, ids, misses))
    if (set(layout) != set(range(LAYERS)) or not any(e[2] for e in events)
            or events[-1][0] != LAYERS - 1):
        raise ValueError(f"{path}: expected full 1017 routes including prefill")
    return layout, events


class Bank:
    """Mirror moe_cache_lru::plan for a shared GPU bank without CPU misses."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.clock = Counter()
        self.frequency = {}
        self.last = {}
        self.resident = {}
        self.queues = [dict() for _ in range(CLASSES)]

    def evict(self, protected):
        # Only the oldest non-selected member of each class is eligible.
        candidates = []
        for level, queue in enumerate(self.queues):
            for key in queue:
                if key not in protected:
                    age = self.clock[key[0]] - self.last[key]
                    candidates.append((age / (1 << level), key))
                    break
        _, victim = max(candidates, key=lambda pair: pair[0])
        del self.queues[self.resident.pop(victim)][victim]

    def plan(self, layer, ids, rows):
        now = self.clock[layer]
        misses = []
        selected = {(layer, e) for e in ids}
        for expert in ids:
            key = layer, expert
            age = now - self.last.get(key, -1)
            decay = c_float(2 ** (-age / HALF_LIFE)).value
            old = c_float(self.frequency.get(key, 0) * decay).value
            self.frequency[key] = c_float(old + 1).value
            self.last[key] = now
            if key not in self.resident:
                misses.append(key)
                continue
            del self.queues[self.resident[key]][key]
            self.insert(key)
        for key in sorted(misses):
            if len(self.resident) == self.capacity:
                self.evict(selected)
            self.insert(key)
        self.clock[layer] += rows
        return len(misses)

    def insert(self, key):
        level = min(CLASSES - 1, int(math.log2(self.frequency[key])))
        self.resident[key] = level
        self.queues[level][key] = None


def rank(events):
    # Score a single use per lookup, independent of the number of draft rows.
    counts = defaultdict(Counter)
    for layer, _, wide, ids, _ in events:
        if not wide:
            counts[layer].update(ids.keys())
    return {layer: sorted(freq, key=lambda e: (-freq[e], e)) for layer, freq in counts.items()}


def replay(layout, events, ranking, policy, limit):
    sizes = Counter(bank for bank, _, _ in layout.values())
    capacities = {bank: slots for bank, slots, _ in layout.values()}
    banks = {bank: Bank(slots) for bank, slots in capacities.items()}
    hot = {}
    traffic = Counter()
    seeded = set()
    for layer in sorted(layout):
        bank, slots, stride = layout[layer]
        hot[layer] = ranking[layer][:min(limit, slots // sizes[bank])]
        if policy == "startup":
            traffic["startup"] += banks[bank].plan(layer, hot[layer], 0) * stride

    for index, (layer, rows, wide, ids, observed) in enumerate(events):
        bank, slots, stride = layout[layer]
        pool = banks[bank]
        if wide:
            cold = [e for e in ids if (layer, e) not in pool.resident]
            misses = len(cold)
            if rows >= SEED_ROWS and layer not in seeded:
                seeded.add(layer)
                used = sum(key[0] == layer for key in pool.resident)
                vacant = min(slots // sizes[bank] - used, slots - len(pool.resident))
                # Prompt seeding reads the same bytes as serving each cold expert once.
                order = sorted(cold, key=lambda e: (-ids[e], e))
                if policy == "prompt":
                    priority = [e for e in hot[layer] if e in cold]
                    order = list(dict.fromkeys(priority + order))
                pool.plan(layer, order[:max(0, vacant)], 0)
        else:
            misses = pool.plan(layer, ids, rows)
        if policy == "equal" and misses != observed:
            raise ValueError(f"event {index}, layer {layer}: replay {misses}, server {observed}")
        traffic["bypass" if wide else "lookup"] += misses * stride
    return traffic


def compare(train, test, limits):
    train_layout, previous = read_trace(train)
    layout, events = read_trace(test)
    if any(train_layout[i][2] != layout[i][2] for i in layout):
        raise ValueError("training and test expert sizes differ")
    ranking = rank(previous)
    baseline = replay(layout, events, ranking, "equal", 0)
    yield "equal", 0, baseline, 0
    for limit in limits:
        for policy in ("startup", "prompt"):
            counts = replay(layout, events, ranking, policy, limit)
            yield policy, limit, counts, sum(baseline.values()) - sum(counts.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("test", type=Path)
    parser.add_argument("--limits", type=int, nargs="+", default=[4, 8, 16, 32, 64, 96, 128])
    args = parser.parse_args()
    if args.train.samefile(args.test) or min(args.limits) < 1:
        parser.error("use separate conversations and positive per-layer limits")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["policy", "limit", "startup_bytes", "bypass_bytes", "lookup_bytes", "total_bytes", "saved_bytes"])
    for mode, limit, counts, saved in compare(args.train, args.test, args.limits):
        writer.writerow([mode, limit, counts["startup"], counts["bypass"], counts["lookup"], sum(counts.values()), saved])
