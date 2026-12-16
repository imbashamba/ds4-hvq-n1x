"""Simulate the 48 GiB STC2 pool from campaign::workload traces."""
import argparse
from collections import Counter, OrderedDict
from pathlib import Path
from struct import iter_unpack

STRIDE = 384
LAYERS = 43
GROUP = 6
SLOTS = (48 << 30) // 9_676_816


def load(path):
    words = (v for v, in iter_unpack("<H", path.read_bytes()))
    calls = []
    phase = 0
    for n in words:
        if n == 65535:
            phase += 1
        elif n == 0:
            layer, rows = next(words), next(words)
            groups = []
            calls.append((phase, layer, rows, groups))
        else:
            missing = next(words)
            keys = [next(words) for _ in range(n)]
            assert 1 <= n <= GROUP and all(k // STRIDE == layer for k in keys)
            groups.append((keys, missing))
    assert phase and calls[-1][0] == phase and all(call[3] for call in calls)
    return calls


def budgets(calls):
    # Reuse distance n estimates the hits gained by an nth slot.
    stacks = [[] for _ in range(LAYERS)]
    saved = [Counter() for _ in stacks]
    for _, layer, _, groups in calls:
        order = stacks[layer]
        for keys, _ in groups:
            for key in keys:
                if key in order:
                    saved[layer][order.index(key) + 1] += 1
                    order.remove(key)
                order.insert(0, key)
    # Keep enough live slots for six verify rows of six routes each.
    limits = [36] * LAYERS
    remaining = SLOTS - sum(limits)
    def best(layer, available):
        hits = 0
        cap = STRIDE if layer < 40 else 128
        used = limits[layer]
        choice = (-1, layer, 0)
        for delta in range(1, min(cap - used, available) + 1):
            hits += saved[layer][used + delta]
            choice = max(choice, (hits / delta, layer, delta))
        return choice

    choices = [best(layer, remaining) for layer in range(LAYERS)]
    while remaining:
        _, layer, delta = max(choices)
        if delta > remaining:
            choices[layer] = best(layer, remaining)
            continue
        limits[layer] += delta
        remaining -= delta
        choices[layer] = best(layer, remaining)
    return limits


class Cache:
    def __init__(self, limit, reserve=0):
        self.limit = limit
        self.reserve = reserve
        self.recent = OrderedDict()
        self.protected = OrderedDict()

    def __contains__(self, key):
        return key in self.recent or key in self.protected

    def fetch(self, keys):
        cold = []
        # Touch hits before allocating this group's destinations.
        for key in keys:
            if key in self.protected:
                self.protected.move_to_end(key)
            elif key not in self.recent:
                cold.append(key)
            elif self.reserve:
                del self.recent[key]
                self.protected[key] = None
                if len(self.protected) > self.reserve:
                    old, _ = self.protected.popitem(last=False)
                    self.recent[old] = None
            else:
                self.recent.move_to_end(key)
        for key in cold:
            if len(self.protected) + len(self.recent) >= self.limit:
                self.recent.popitem(last=False)
            self.recent[key] = None
        return len(cold)


def replay(calls, limits=None, reserve=0):
    shared = Cache(SLOTS, reserve)
    caches = [Cache(n) for n in limits] if limits else [shared] * LAYERS
    assert not limits or sum(limits) == SLOTS
    baseline = not limits and not reserve
    results = [Counter(), Counter()]
    for phase, layer, rows, groups in calls:
        cache = caches[layer]
        stats = results[int(phase == calls[-1][0])]
        if rows >= 32:
            # Grouped prefill sorts hot experts first under each policy.
            used = sorted(k for keys, _ in groups for k in keys)
            used.sort(key=lambda k: k not in cache)
        misses = 0
        for keys, expected in groups:
            if rows >= 32:
                keys, used = used[:len(keys)], used[len(keys):]
            actual = cache.fetch(keys)
            if baseline:
                assert actual == expected, (layer, rows, actual, expected)
            misses += actual
            stats["batches"] += int(actual > 0)
        stats["misses"] += misses
        if rows <= 6:
            stats["minimum"] += (misses + GROUP - 1) // GROUP
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("heldout", type=Path, nargs="*")
    args = parser.parse_args()
    sizes = budgets(load(args.train))
    print("layer slots", sizes, sum(sizes))
    for path in [args.train, *args.heldout]:
        calls = load(path)
        print(path.name, "warmup and final decode")
        for name, limits, reserve in [
            ("shared", None, 0),
            ("by_layer", sizes, 0),
            ("protected", None, SLOTS // 2),
        ]:
            first, last = replay(calls, limits, reserve)
            print(name, first["misses"], last["misses"], "decode batches",
                  last["batches"], "lower bound", last["minimum"])


if __name__ == "__main__":
    main()
