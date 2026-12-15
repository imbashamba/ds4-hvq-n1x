"""Replay six-expert groups without loading the model or allocating GPU memory."""

import argparse
import heapq
from collections import OrderedDict

import numpy as np

# W1, W2, W3, each with a 57-byte slot and two scale bytes per 256 weights.
EXPERT_BYTES = 3 * 5120 * 2304 // 256 * 59
# STC2 stores 32 bytes of magnitudes, one state and one FP16 scale.
STC2_BYTES = 3 * 5120 * 2304 // 128 * 35


def lru(groups, capacity, protected):
    """Protect reused entries. A zero protected budget is ordinary LRU."""
    cold = OrderedDict()
    hot = OrderedDict()
    misses = 0
    for group in groups:
        # Keep the entire current route pinned until the six experts execute.
        incoming = []
        for k in group:
            if k in hot:
                hot.move_to_end(k)
            elif k in cold:
                del cold[k]
                hot[k] = None
            else:
                incoming.append(k)
        while len(hot) > protected:
            cold[hot.popitem(last=False)[0]] = None
        for k in incoming:
            if len(hot) + len(cold) >= capacity:
                cold.popitem(last=False)
            cold[k] = None
        assert all(k in hot or k in cold for k in group)
        misses += len(incoming)
    return misses


def oracle(groups, capacity):
    """Belady lower bound. Only evict experts outside the current route."""
    next_use = {}
    future = []
    for i in reversed(range(len(groups))):
        future.append([next_use.get(k, len(groups)) for k in groups[i]])
        for k in groups[i]:
            next_use[k] = i
    queue = []
    resident = set()
    misses = 0
    for i, group in enumerate(groups):
        # Prior heap entries for current hits expire now. Push this group
        # only after eviction, so it cannot be chosen as a victim.
        missing = [k for k in group if k not in resident]
        while len(resident) + len(missing) > capacity:
            neg, k = heapq.heappop(queue)
            assert -neg > i and k not in group
            resident.remove(k)
        resident.update(missing)
        misses += len(missing)
        for k, n in zip(group, future.pop(), strict=True):
            heapq.heappush(queue, (-n, k))
    return misses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("routes")
    parser.add_argument(
        "--estimate-stc2",
        action="store_true",
        help="Substitute 2.19 expert sizes while keeping all 1.5 routing decisions",
    )
    args = parser.parse_args()
    size = STC2_BYTES if args.estimate_stc2 else EXPERT_BYTES
    rows = np.load(args.routes, allow_pickle=False)
    if (
        rows.ndim != 2
        or rows.shape[1] != 7
        or len(rows) % 40
        or rows.dtype != np.uint16
    ):
        raise ValueError("expected a full 40-layer trace")
    groups = []
    for i, (layer, *ids) in enumerate(rows.tolist()):
        if layer != i % 40 or len(set(ids)) != 6 or max(ids) >= 384:
            raise ValueError("invalid route")
        groups.append([layer * 384 + j for j in ids])
    unique = len({k for g in groups for k in g})
    print(
        "tokens",
        len(groups) // 40,
        "unique",
        unique,
        "GiB",
        unique * size / 2**30,
    )
    print("GiB slots misses_LRU protected50 protected75 oracle LRU_payload_GB")
    for gb in (16, 24, 32, 36, 40, 48, 54, 60):
        slots = gb * 2**30 // size
        results = [lru(groups, slots, slots * p // 100) for p in (0, 50, 75)]
        lower = oracle(groups, slots)
        assert unique <= lower <= min(results)
        print(gb, slots, *results, lower, round(results[0] * size / 1e9, 3))


if __name__ == "__main__":
    main()
