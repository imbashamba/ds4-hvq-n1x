"""Compare hVQ BF16 weight layout, Engram prefetch or cached turns on Windows N1X."""

import argparse
import csv
from functools import partial
import hashlib
import json
from pathlib import Path
import re
from statistics import mean
import time

import hvq_benchmark as bench
from hvq_benchmark_report import gpu_samples, power_samples, trial_resources, write_csv
import hvq_serving
import hvq_session


SCRATCH_COST = ("query-cost", "output-cost", "release-cost")
COST_RUNS = ("append-cost", *SCRATCH_COST)
TRANSITIONS = ("transitions", *COST_RUNS)
APPENDS = {
    "suffix": (64, 65, 128, 129, 257, 1025, 2048),
    # Each full-sized pair follows a smaller append, twice per smaller size.
    **{name: (1025, 2048, 2048, 64, 2048, 2048) * 2 for name in TRANSITIONS},
}
ABBA = ("base-a", "next-a", "next-b", "base-b")
LAYER_ABBA = ("layer-0-a", "layer-1-a", "layer-1-b", "layer-0-b")
EXPERT_RUNS = {
    "query-tools": LAYER_ABBA,
    "output-tools": LAYER_ABBA,
    "output-corpus": LAYER_ABBA,
    "query-corpus": LAYER_ABBA,
    "pack-8k": ("trace-0-a", "trace-1-a", "trace-1-b", "trace-0-b"),
    "pack-corpus": ("layer-1-a", "layer-0-a", "layer-0-b", "layer-1-b"),
    "pack-tools": LAYER_ABBA,
    "experts": ("trace-0", "trace-1"),
    "flat-corpus": ("layer-0", "layer-1", "layer-1-b", "layer-0-b"),
    "flat-8k": ("trace-1-a", "trace-0-a", "trace-0-b", "trace-1-b"),
    **{f"flat-{bits}": ("layer-0-a", f"layer-{bits}-a", f"layer-{bits}-b", "layer-0-b")
       for bits in ("1", "12", "13")},
}
LAYER_RUNS = {"layers", *EXPERT_RUNS}
RUNS = {
    **EXPERT_RUNS,
    "layers": ("layer-a", "trace-a", "block-a", "block-b", "trace-b", "layer-b"),
    "layout": ("flat-a", "aligned-a", "aligned-b", "flat-b"),
    "prefetch": ABBA,
    "edits": ("base", "next"),
    **{name: ABBA for name in APPENDS},
    "release-cost": ("pass-a", "pass-b"),
    "long": ("next", "base"),
}


def workload(endpoint, record):
    hvq_session.ledger("readers", endpoint, bench.MODEL, record=record)
    hvq_serving.ask(endpoint, record, "recall", hvq_serving.ledger(), "72519", limit=16)
    bench.sweep(endpoint, record, [24576])


def edits(endpoint, record):
    hvq_session.ledger("prefix", endpoint, bench.MODEL, record=record)
    hvq_session.run(endpoint, bench.MODEL, record=record)


def layer_workload(endpoint, record, dump, *, trial):
    record = bench.with_first_logits(record, dump)
    if trial.endswith("-8k"):
        # The short arithmetic prompt before each retrieval replaces the
        # previous turn, so both ledger prompts get a full prefill.
        for cycle in (1, 2):
            hvq_session.ledger("readers", endpoint, bench.MODEL, record=partial(record, cycle=cycle))
        return
    if trial.endswith("-corpus"):
        return workload(endpoint, record)
    record(case="warmup", **bench.sample(endpoint, "Give me the first hundred digits of pi.", 24))
    hvq_serving.ask(endpoint, record, "recall", hvq_serving.ledger(), "72519", limit=16)
    hvq_session.run(endpoint, bench.MODEL, record=record)


def suffix(endpoint, record, dump, trial, idle=0):
    record = bench.with_first_logits(record, dump)
    hvq_session.ledger("prefix", endpoint, bench.MODEL, record=record, appends=APPENDS[trial])
    if trial == "suffix":
        hvq_session.run(endpoint, bench.MODEL, record=record)
    if idle:
        time.sleep(idle)


def long_context(endpoint, record):
    bench.sweep(endpoint, record, [65536])


def append_clocks(row, gpu, interval_ms):
    """Split the HTTP interval through first token. Driver counters may lag."""
    start = row["elapsed"] - row["seconds"]
    stop = start + row["ttft_ms"] / 1000
    samples = [g for g in gpu if start <= g[0] < stop]
    if interval_ms == 100 and row["case"] == "append-2048":
        times = [start, *(g[0] for g in samples), stop]
        if any(not 0 <= t1 - t0 <= .35 for t0, t1 in zip(times, times[1:])):
            raise ValueError("Missing high-frequency GPU samples")
    # Window means alone can hide dips during a fixed-clock comparison.
    clocks = [g[2] for g in samples]
    fields = dict(min_mhz=min(clocks, default=None), max_mhz=max(clocks, default=None))
    for label, group in (("early", [g for g in samples if g[0] < start + 1]),
                         ("late", [g for g in samples if g[0] >= start + 1])):
        fields[label + "_samples"] = len(group)
        for key, index in (("mhz", 2), ("util", 3), ("temp_c", 4)):
            fields[label + "_" + key] = round(mean(g[index] for g in group), 2) if group else None
    return fields


def layer_times(run, row, log):
    """Check all full and KV-only layers, including the shortened final block."""
    start, stop = row["cached"], row["prompt"]
    # The engine may shorten the penultimate block to leave a full attention
    # window for the last one. Check contiguous coverage from the cache hit.
    blocks = [tuple(map(int, m)) for m in re.findall(r"\[v41\] pos (\d+)\+(\d+) L00 ok", log)]
    cursor = start
    for p, n in blocks:
        if p != cursor or not 64 <= n <= 2048:
            raise ValueError(f"Unexpected prefill block in {run}, {row['case']}")
        cursor += n
    if (stop - start >= 64 and cursor != stop) or (stop - start < 64 and blocks):
        raise ValueError(f"Incomplete prefill in {run}, {row['case']}")
    full = [(p, n, i) for p, n in blocks for i in range(40 if p + n == stop else 20)]
    edge = [(p, n, 20) for p, n in blocks[:-1]]
    completed = [tuple(map(int, m)) for m in re.findall(r"\[v41\] pos (\d+)\+(\d+) L(\d+) ok", log)]
    checkpoints = [(p, n, 0) for p, n in blocks] if run.startswith("block") else full
    if completed != checkpoints:
        raise ValueError(f"Incorrect synchronization checkpoints in {run}, {row['case']}")
    prefix = r"\[v41-layer\] pos=(\d+) n=(\d+) layer=(\d+) "
    times = [tuple(map(int, m)) for m in re.findall(prefix + r"attn_us=(\d+) ffn_us=(\d+)", log)]
    kv = [tuple(map(int, m)) for m in re.findall(prefix + r"kv_us=(\d+)", log)]
    if not run.startswith("trace"):
        if times or kv:
            raise ValueError("Unexpected timing instrumentation")
        return []
    if ([m[:3] for m in times] != full or [m[:3] for m in kv] != edge
            or sum(a + b for *_, a, b in times) + sum(m[-1] for m in kv) > row["prefill_ms"] * 1000):
        raise ValueError(f"Incomplete or inconsistent timings in {run}, {row['case']}")
    if not times:
        return []
    results = []
    for i in range(40):
        visits = [m for m in times if m[2] == i]
        results.append(dict(run=run, case=row["case"], layer=i, visits=len(visits),
                            rows=sum(m[1] for m in visits), attn_us=sum(m[3] for m in visits),
                            ffn_us=sum(m[4] for m in visits),
                            kv_visits=len(kv) if i == 20 else 0, kv_us=sum(m[3] for m in kv) if i == 20 else 0))
    return results


def expert_options(trial, name):
    """Each A/B test holds the previously enabled kernels fixed."""
    if trial in COST_RUNS:
        mode = str(int(name.startswith("next")))
    elif trial in EXPERT_RUNS:
        mode = name.split("-")[1]
    else:
        return {}
    if trial == "release-cost":
        return dict(DS41_N1X_FLAT_MMA="1", DS41_N1X_PACK_MMA="1", DS41_N1X_PACK_Q="1")
    if trial.startswith("output-"):
        return dict(DS41_N1X_FLAT_MMA="1", DS41_N1X_PACK_MMA="1", DS41_N1X_PACK_Q="1", DS41_N1X_PACK_O=mode)
    if trial.startswith("query-"):
        return dict(DS41_N1X_FLAT_MMA="1", DS41_N1X_PACK_MMA="1", DS41_N1X_PACK_Q=mode)
    if trial == "append-cost":
        return dict(DS41_N1X_FLAT_MMA="1", DS41_N1X_PACK_MMA="1")
    if trial.startswith("pack-"):
        return dict(DS41_N1X_FLAT_MMA="1", DS41_N1X_PACK_MMA=mode)
    return dict(DS41_N1X_FLAT_MMA=mode)


def expert_paths(log, mode, *, fallback=(2,)):
    """Require the intended kernel on every eligible layer, including the fallback arm."""
    paths = re.findall(r"\[vq-mma\] L(\d+) bits=(\d+) alignment=(\d+) register=(\d)", log)
    bits = {int(i): int(b) for i, b, _, _ in paths}
    # The original N1X traces used the tile fallback only at layer 2.
    if (len(paths) != 40 or bits != {i: 13 if i < 14 else 12 for i in range(40)}
            or any(a != ("0" if int(i) in fallback else "8") or int(reg) != int(a == "8" and mode in ("1", b))
                   for i, b, a, reg in paths)):
        raise ValueError(f"Unexpected flat BF16 dispatch for mode {mode}: {paths}")
    return bits


def check_packing(log, mode):
    paths = re.findall(r"\[vq-pack\] L(\d+) packed=(\d)", log)
    if len(paths) != 40 or {int(i): value for i, value in paths} != dict.fromkeys(range(40), mode):
        raise ValueError(f"Expected packed workspace mode {mode} on all 40 layers")


def expert_times(log, detail, bits):
    stages = ("read", "sort", "setup", "gather", "gate", "up", "down", "reduce", "shared")
    prefix = r"L(\d+) n=(\d+)"
    timing = "".join(rf" {key}=(\d+)" for key in stages[:-1])
    routed = re.findall(r"\[vq-us\] " + prefix + timing, log)
    shared = re.findall(r"\[shared-us\] " + prefix + r" us=(\d+)", log)
    expected = re.findall(r"\[v41-layer\] pos=\d+ n=(\d+) layer=(\d+) attn_us=", log)
    if any([m[:2] for m in group] != [(i, n) for n, i in expected] for group in (routed, shared)):
        raise ValueError("Missing routed or shared expert timing")
    for row in detail:
        layer = row["layer"]
        samples = [(*r[2:], s[2]) for r, s in zip(routed, shared) if int(r[0]) == layer]
        totals = [sum(map(int, col)) for col in zip(*samples)]
        if len(samples) != row["visits"] or sum(totals) > row["ffn_us"]:
            raise ValueError(f"Expert timing mismatch on layer {layer}")
        row.update(bits=bits[layer], **{k + "_us": v for k, v in zip(stages, totals)})


def scratch_timing(log, row, packed):
    """Account for growth in the first 2,048-row block and verify the repeat reuses it."""
    first = log.split("[v41] pos 0+2048 L00 ok", 1)[0]
    growth = re.findall(r"\[vq-grow\] vq prefill (?:mma )?(\w+) bytes=(\d+) us=(\d+)", first)
    alloc = {name: (int(size), int(us)) for name, size, us in growth}
    fields = ("ys", "perm", "inv", "items", "xs16", "h16", "g32")
    for name in fields:
        row[name + "_bytes"], row[name + "_us"] = alloc.get(name, (0, 0))
    row["perm_inv_us"] = row["items_off_us"] = 0
    if row["case"] != "retrieve":
        return
    if len(alloc) != len(growth) or set(alloc) - set(fields):
        raise ValueError(f"Unexpected scratch growth in {row['run']}")
    if row["cycle"] == 1:
        mib = 1 << 20
        expected = dict(ys=(240 if packed else 280)*mib, h16=54*mib, perm=49152, inv=49152)
        if packed:
            expected["items"] = 768*12
        else:
            expected.update(xs16=120*mib, g32=108*mib)
        if any(row[k + "_bytes"] != size for k, size in expected.items()) or (packed and ("xs16" in alloc or "g32" in alloc)):
            raise ValueError(f"Unexpected first-block sizes in {row['run']}")
    elif alloc:
        raise ValueError(f"Unexpected repeat allocation in {row['run']}")
    perm = re.findall(r"\[vq-upload\] n=2048 perm_inv_us=(\d+)", first)
    items = re.findall(r"\[vq-upload\] pairs=12288 items_off_us=(\d+)", first)
    if len(perm) != 1 or len(items) != 1:
        raise ValueError(f"Missing first-block uploads in {row['run']}")
    row.update(perm_inv_us=int(perm[0]), items_off_us=int(items[0]))
    measured = sum(us for _, us in alloc.values()) + row["perm_inv_us"] + row["items_off_us"]
    if measured > int(row["first_setup_us"]) + len(alloc) + 2:
        raise ValueError(f"Inconsistent setup timing in {row['run']}")


def append_costs(log, row, previous, timings):
    """Match allocation and release to the same request, including uncached warmup."""
    feed = re.findall(r"\[v41-feed\] rows=(\d+) open_us=(\d+)", log)
    alloc = re.findall(r"\[v41-alloc\] rows=(\d+) device_us=(\d+) host_us=(\d+) pin_us=(\d+) clear_us=(\d+)", log)
    release = re.findall(r"\[v41-release\] save_us=(\d+) state_us=(\d+)", log)
    close = re.findall(r"\[v41-release\] feed_us=(\d+)", log)
    if (any(len(x) != 1 for x in (feed, alloc, release, close))
            or int(feed[0][0]) != (64 if row["case"] == "warmup" else 2048)
            or int(alloc[0][0]) != row["state_rows"]
            or sum(map(int, alloc[0][1:])) > row["alloc_ms"] * 1000 + 3):
        raise ValueError(f"Unexpected allocation or release in {row['run']}, request {row['request']}")
    device, host, pin, clear = map(int, alloc[0][1:])
    save, free = map(int, release[0])
    row.update(feed_open_us=int(feed[0][1]), device_us=device, host_us=host, pin_us=pin,
               clear_us=clear, save_us=save, state_free_us=free, feed_free_us=int(close[0]),
               teardown_us=save + free + int(close[0]),
               previous_teardown_us=previous["teardown_us"] if previous else None,
               layer0_us=None, later_us=None)
    if not row["case"].startswith("append-"):
        return
    layers = [tuple(map(int, m)) for m in re.findall(
        r"\[v41-cost\] pos=(\d+) n=(\d+) layer=(\d+) us=(\d+)", log)]
    n = row["prompt"] - row["cached"]
    if ([m[:3] for m in layers] != [(row["cached"], n, i) for i in range(40)]
            or sum(m[3] for m in layers) > row["prefill_ms"] * 1000 + 21):
        raise ValueError(f"Incorrect append layer timings in {row['run']}, request {row['request']}")
    row.update(layer0_us=layers[0][3], later_us=sum(m[3] for m in layers[1:]))
    if timings is not None:
        for pos, n, layer, us in layers:
            timings.append(dict(run=row["run"], request=row["request"], previous=row["previous"],
                                pos=pos, rows=n, layer=layer, us=us))


def release_costs(log, row):
    """Split the main state from draft, argmax, log closing and other cleanup."""
    parts = re.findall(r"\[v41-free\] graph_us=(\d+) dense_us=(\d+) attn_us=(\d+) "
                       r"aux_us=(\d+) layers_us=(\d+) pin_us=(\d+)", log)
    if len(parts) != 1 or sum(map(int, parts[0])) > row["state_free_us"] + 4:
        raise ValueError(f"Incorrect release timings for {row['run']}, request {row['request']}")
    names = ("graph", "dense", "attn", "aux", "layers", "pin")
    row.update({name + "_free_us": int(us) for name, us in zip(names, parts[0])})
    row["other_free_us"] = row["state_free_us"] - sum(map(int, parts[0]))


def read_run(path, trial, timings=None):
    meta = json.loads((path / "meta.json").read_text())
    events = [json.loads(line) for line in (path / "requests.jsonl").read_text().splitlines()]
    log = (path / "server.log").read_text(errors="replace")
    parts = log.split("engram rows: open cached")[1:]
    admission = trial == "release-cost" and "[v41-admit]" in log
    # The archived first experiment only reduced suffixes through 64 rows.
    prototype = meta["server_sha256"].startswith("60cc8a90c641")
    appends = (64, 65) if prototype else APPENDS.get(trial, ())
    tools = [] if trial in TRANSITIONS else ["read", "edit", "retry", "test", "summary"]
    ledger = ["warmup", "ledger-72519", "ledger-36942"]
    layer_run = trial in LAYER_RUNS
    cases = {
        "edits": [*ledger, "followup", *tools],
        "long": ["calibration", "sweep"],
    }.get(trial, ["warmup", "retrieve", "resend", "recall", "calibration", "sweep"])
    if trial.endswith("-8k"):
        cases = ["warmup", "retrieve", "resend"] * 2
    elif layer_run and not trial.endswith("-corpus"):
        cases = ["warmup", "recall", *tools]
    elif trial in APPENDS:
        cases = [*ledger, "resend", "followup", *(f"append-{n}" for n in appends), *tools]
    if ([r["case"] for r in events] != ["ready", *cases, "complete"]
            or len(parts) != len(cases) or "parallel Engram batch unavailable" in log):
        raise ValueError(f"Incomplete trial or serial fallback in {path}")
    ac_samples = power_samples(path, meta, events[-1]["elapsed"])
    gpu = gpu_samples(path, meta["started"])
    resources = trial_resources(path, meta, events[0]["elapsed"], events[-1]["elapsed"], samples=gpu)
    interval_ms = meta.get("gpu_interval_ms", 1000)
    if trial in TRANSITIONS:
        if interval_ms not in (100, 1000) or meta["settings"]["DS41_N1X_CHUNK"] != "2048":
            raise ValueError(f"Unexpected GPU interval or chunk size in {path}")

    settings = meta["settings"].copy()
    aligned = path.name.startswith("aligned")
    prefetch = trial in APPENDS or layer_run or path.name.startswith("next")
    layers = set(re.findall(r"\[vq-prefill\] L(\d+).*? fp8=(\d)", log))
    if (layers != {(str(i), "0") for i in range(40)}
            or settings["DS4_DS41_VQ_FP8"] != "0"
            or (settings.pop("DS41_N1X_STREAM_VQ", "0") == "1") != aligned
            or (settings.pop("DS4_CUDA_NO_VQ_ALIGN", None) == "1") == aligned
            or ("[vq-align] staged" in log) != aligned
            or (settings.pop("DS41_N1X_PREFETCH", "0") == "1") != prefetch
            or settings["DS41_N1X_READERS"] != "4" or settings["DS41_N1X_ASYNC"] != "1"):
        raise ValueError(f"Unexpected layout, precision or reader settings in {path}")

    rows = events[1:-1]
    compact = layer_run or trial in SCRATCH_COST or path.name.startswith("next")
    options = expert_options(trial, path.name)
    for key in ("DS41_N1X_FLAT_MMA", "DS41_N1X_PACK_MMA", "DS41_N1X_PACK_Q", "DS41_N1X_PACK_O"):
        if settings.pop(key, None) != options.get(key):
            raise ValueError(f"Unexpected {key} in {path}")
    if options:
        bits = expert_paths(log, options["DS41_N1X_FLAT_MMA"])
    if "DS41_N1X_PACK_MMA" in options:
        check_packing(log, options["DS41_N1X_PACK_MMA"])
    if trial in COST_RUNS and (
            settings["DS41_N1X_PREFILL_SYNC"] != "cost" or "[vq-us]" in log or "[v41-layer]" in log
            or settings["DS41_PHASE_LOG"] != "1" or settings["DS41_N1X_VQ_STAGE"] != "1"):
        raise ValueError(f"Unexpected append cost configuration in {path}")
    if layer_run:
        grants = re.findall(r"\[vq-stage\] nbit=(\d+) shared=(\d+) enabled=(\d)", log)
        expected_grants = [("12", "94208", "1")]
        if not trial.endswith("-8k"):
            expected_grants.append(("13", "96256", "1"))
        if (meta["action"] != trial or settings.pop("DS41_N1X_PREFILL_SYNC") != path.name.split("-")[0]
                or Path(settings.pop("DS41_GEN_LOGITS")).name != "logits.f32"
                or sorted(grants) != expected_grants
                or settings["DS41_N1X_CHUNK"] != "2048" or not ac_samples
                or any(settings[k] != "1" for k in ("DS41_N1X_GRAPH_REUSE", "DS41_N1X_SUFFIX", "DS41_N1X_VQ_STAGE"))
                or any(r["case"] == "recall" and (not r["passed"] or r["answer"] != "72519") for r in rows)):
            raise ValueError(f"Incorrect layer workload or settings in {path}")
    if trial.endswith("-8k"):
        if ([r["prompt"] for r in rows] != [16, 8291, 8291] * 2
                or [r["cached"] for r in rows] != [0, 0, 8291] * 2
                or [r["answer"] for r in rows] != ["4", "72519", "72519"] * 2
                or [r["cycle"] for r in rows] != [1, 1, 1, 2, 2, 2]):
            raise ValueError(f"Unexpected 8K retrieval in {path}")
    elif layer_run and not trial.endswith("-corpus"):
        if ([r["prompt"] for r in rows] != [13, 24027, 474, 17141, 17252, 17353, 17414]
                or [r["cached"] for r in rows] != [0, 0, 0, 517, 17228, 17339, 17393]):
            raise ValueError(f"Incorrect layer prompts or prefix hits in {path}")
    elif trial == "long":
        # December 16 synchronous 64K endpoint, BF16 with 1,024-row blocks.
        expected = "cbcd7de53445d67db3a0a2e38be84cfae936bab0eceedef40db56f07aab9be08"
        if (settings["DS41_N1X_CHUNK"] != "1024" or rows[-1]["prompt"] != 66608
                or rows[-1]["output"] != 128 or rows[-1]["cached"] or rows[-1]["sha256"] != expected):
            raise ValueError(f"Archived 64K continuation mismatch in {path}")
    elif trial in APPENDS:
        end = len(rows) - len(tools)
        if (meta["action"] != trial or settings.pop("DS41_N1X_SUFFIX", None) != str(int(compact))
                or Path(settings.pop("DS41_GEN_LOGITS", "")).name != "logits.f32"
                or settings.get("DS41_N1X_GRAPH_REUSE") != "1" or settings.get("DS41_N1X_PREFIX") != "1"
                or not 0 < rows[2]["cached"] < rows[2]["prompt"]
                or [r["answer"] for r in rows[:end]] != ["4", "72519"] + ["36942"] * (3 + len(appends))
                or [r["prompt"] - r["cached"] for r in rows[3:end]] != [0, 12, *appends]
                or (tools and [r["prompt"] - r["cached"] for r in rows[-3:]] != [24, 14, 21])):
            raise ValueError(f"Incorrect suffix workload or settings in {path}")
        with (path / "host.csv").open() as f:
            private = [(float(r["elapsed"]), int(r["private"])) for r in csv.DictReader(f)]
    elif trial == "edits":
        if (not 0 < rows[2]["cached"] < rows[2]["prompt"]
                or [r["answer"] for r in rows[:4]] != ["4", "72519", "36942", "36942"]
                or not all(r["cached"] for r in rows[6:])):
            raise ValueError(f"Missing prefix reuse or incorrect answer in {path}")
    elif ([r["prompt"] for r in rows] != [16, 8291, 8291, 24027, 2512, 24651]
          or [r["cached"] for r in rows] != [0, 0, 8291, 0, 0, 0]
          or [r["answer"] for r in rows[:4]] != ["4", "72519", "72519", "72519"]
          or not rows[3]["passed"] or rows[-1]["output"] != 128):
        raise ValueError(f"Unexpected prompt, answer or reuse in {path}")
    if trial.endswith("-corpus") and rows[-1]["sha256"] != (
            "879b42ee09bdc78a4c80aeea481822c6dfe2f585c81de7768abccb0a37bcafb4"):
        raise ValueError(f"Archived 24K novel continuation mismatch in {path}")
    results = []
    for row, part in zip(rows, parts):
        prompt = re.findall(r"\[ptok\] \d+ (\d+)", part)
        emitted = re.findall(r"\[emit\] \d+ (\d+)", part)
        hits = re.findall(r"engram prefetched pos=(\d+) n=(\d+)", part)
        waits = re.findall(r"engram slot=(\d+) n=(\d+) wait_us=(\d+)", part)
        host_us = sum(int(v) for v in re.findall(r"engram (?:prepare|declare)_us=(\d+)", part))
        host_us += sum(int(us) for _, n, us in waits if int(n) > 6)
        if len(prompt) != row["prompt"] or len(emitted) < row["output"]:
            raise ValueError(f"Missing token trace in {path}")
        if trial != "layout" and row["prompt"] - row["cached"] > int(settings["DS41_N1X_CHUNK"]):
            blocks = re.findall(r"\[v41\] pos (\d+)\+(\d+) L00 ok", part)
            if not blocks or not waits or hits != (blocks[1:] if prefetch else []):
                raise ValueError(f"Incomplete prefetch trace in {path}, {row['case']}")
        results.append(dict(run=path.name, case=row["case"], chunk=settings["DS41_N1X_CHUNK"],
                            ready_s=events[0]["elapsed"], ac_samples=ac_samples,
                            **resources,
                            prompt=row["prompt"], cached=row["cached"], output=row["output"],
                            seconds=row["seconds"], ttft_ms=row["ttft_ms"],
                            prefill_tps=row["prefill_tok_s"], decode_tps=row["decode_tok_s"],
                            prefetched=len(hits), feed_ms=host_us / 1000 if waits else None,
                            prompt_sha256=hashlib.sha256(json.dumps(prompt).encode()).hexdigest(),
                            token_sha256=hashlib.sha256(json.dumps(emitted).encode()).hexdigest(),
                            content_sha256=row.get("sha256", "")))
        if trial in APPENDS or layer_run:
            state = re.findall(r"\[state\] rows=(\d+) ctx=(\d+) bytes=(\d+) alloc_ms=([\d.]+) "
                               r"restore_ms=([\d.]+) prefill_ms=([\d.]+)", part)
            n = row["prompt"] - row["cached"]
            expected = min(row["prompt"], int(settings["DS41_N1X_CHUNK"]))
            if row["case"] == "warmup":
                expected = 64
            elif compact and row["cached"] and (not prototype or n <= 64):
                expected = min(expected, max(1, (n + 63) // 64) * 64)
            if (len(state) != 1 or int(state[0][0]) != expected or int(state[0][1]) < row["prompt"]
                    or not re.fullmatch("[0-9a-f]{64}", row["logits_sha256"])):
                raise ValueError(f"Unexpected state size or logits in {path}, {row['case']}")
            cap, ctx, size, alloc, restore, prefill = state[0]
            results[-1].update(state_rows=int(cap), ctx=int(ctx), state_bytes=int(size),
                               alloc_ms=float(alloc), restore_ms=float(restore), prefill_ms=float(prefill))
            if admission:
                match, = re.findall(r"\[v41-admit\] seeded=(\d+) full=(\d+) peak=(\d+) available=(\d+)"
                                    r"(?: text=([01]))?", part)
                seeded, full, peak, available = map(int, match[:4])
                feed, = re.findall(r"\[v41-feed\] rows=(\d+)", part)
                # Older traces bounded the KV estimate only after a prefix hit.
                bounded = int(feed) == 2048 if match[4] else bool(seeded)
                if (seeded != row["cached"] or int(feed) != (64 if row["case"] == "warmup" else 2048)
                        or match[4] == "0" or not 0 < peak <= full or available < 2 * peak or bounded != (peak < full)
                        or int(size) >= (peak + 1) * 2**20):
                    raise ValueError(f"Invalid admission or feed in {path}, {row['case']}")
                results[-1].update(feed_rows=int(feed), full_mib=full, peak_mib=peak,
                                   available_mib=available, old_refusal=int(available < 2 * full))
            if trial.startswith(("query-", "output-")):
                phase = trial.split("-")[0]
                output = phase == "output"
                width = 2 * 1280 + 6 * 512 + 128 + 32 * 128 + 32 if output else 5120 * 4 + 2304 * 3
                packed = options["DS41_N1X_PACK_O" if output else "DS41_N1X_PACK_Q"] == "1"
                shared = int(cap) * width * 4 if packed and int(cap) >= 64 else 0
                results[-1]["shared_bytes"] = shared
                if trial in SCRATCH_COST and re.findall(
                        rf"\[v41-{phase}\] rows=(\d+) shared_bytes=(\d+)", part) != [(cap, str(shared))]:
                    raise ValueError(f"Unexpected {phase} allocation in {path}, {row['case']}")
            if layer_run:
                results[-1].update(logits_sha256=row["logits_sha256"])
                detail = layer_times(path.name, results[-1], part)
                if trial in EXPERT_RUNS:
                    expert_times(part, detail, bits)
                if trial.endswith("-8k"):
                    results[-1]["cycle"] = row["cycle"]
                    first = re.findall(r"\[v41-layer\] pos=0 n=2048 layer=0 attn_us=(\d+) ffn_us=(\d+)", part)
                    if len(first) != int(row["case"] == "retrieve"):
                        raise ValueError(f"Unexpected first-block trace in {path}")
                    results[-1]["first_attn_us"], results[-1]["first_ffn_us"] = first[0] if first else ("", "")
                    setup = re.search(r"\[vq-us\] L0 n=2048 .*?setup=(\d+)", part)
                    results[-1]["first_setup_us"] = setup[1] if setup else ""
                    if trial == "pack-8k":
                        scratch_timing(part, results[-1], options["DS41_N1X_PACK_MMA"] == "1")
                    for layer in detail:
                        layer["cycle"] = row["cycle"]
                if timings is not None:
                    timings.extend(detail)
                continue
            end = row["elapsed"]
            observed = [b for t, b in private if end - row["seconds"] <= t <= end]
            results[-1].update(private_samples=len(observed), private_peak_bytes=max(observed, default=None),
                               logits_sha256=row["logits_sha256"])
            if trial in TRANSITIONS:
                results[-1].update(request=len(results), previous=results[-2]["case"] if len(results) > 1 else "",
                                   gpu_interval_ms=interval_ms,
                                   **append_clocks(row, gpu, interval_ms))
                if trial in COST_RUNS:
                    append_costs(part, results[-1], results[-2] if len(results) > 1 else None, timings)
                    if trial == "release-cost":
                        release_costs(part, results[-1])
                if settings.get("DS41_PHASE_LOG") == "1":
                    prelude = re.findall(r"host phase host prelude \(mount \+ open \+ seed\): ([\d.]+) ms", part)
                    if len(prelude) != 1:
                        raise ValueError(f"Missing host prelude in {path}, {row['case']}")
                    results[-1]["host_prelude_ms"] = float(prelude[0])
    signature = (meta["server_sha256"], meta["corpus_sha256"], meta["command"], settings, interval_ms,
                 [(r["prompt_sha256"], r["token_sha256"], r["content_sha256"], r.get("logits_sha256"),
                   r.get("ctx")) for r in results])
    return signature, results


def run_trial(args, name, out, *, overrides=None, idle=0):
    """Launch one fresh server with only the settings for this comparison."""
    trial = args.trial
    settings = dict(DS41_N1X_READERS="4", DS41_N1X_ASYNC="1", DS41_N1X_VQ_TRACE="1")
    probe = {"edits": edits, "long": long_context}.get(trial, workload)
    if trial == "layout":
        if name.startswith("aligned"):
            settings["DS41_N1X_STREAM_VQ"] = "1"
    else:
        settings.update(DS41_N1X_IO_TRACE="1", DS41_N1X_PREFETCH=str(int(name.startswith("next"))))
    if trial == "edits" or trial in APPENDS:
        settings["DS41_N1X_PREFIX"] = "1"
    if trial in APPENDS or trial in LAYER_RUNS:
        dump = out.resolve() / "logits.f32"
        settings.update(DS41_N1X_GRAPH_REUSE="1", DS41_N1X_PREFETCH="1", DS41_GEN_LOGITS=str(dump))
        probe = partial(suffix if trial in APPENDS else layer_workload, dump=dump, trial=trial)
        settings["DS41_N1X_SUFFIX"] = str(int(trial in LAYER_RUNS or trial in SCRATCH_COST or name.startswith("next")))
    if trial in LAYER_RUNS or trial in COST_RUNS:
        sync = "cost" if trial in COST_RUNS else name.split("-")[0]
        settings.update(DS41_N1X_VQ_STAGE="1", DS41_N1X_PREFILL_SYNC=sync, **expert_options(trial, name))
    if trial in TRANSITIONS:
        settings["DS41_PHASE_LOG"] = "1"
    if idle:
        probe = partial(probe, idle=idle)
    settings.update(overrides or {})
    config = argparse.Namespace(action=trial, port=args.port, model_dir=args.model_dir,
                                output=out, minutes=0, chunk=args.chunk)
    bench.run(config, workload=probe, overrides=settings, trace=True, track_power=True,
              gpu_interval_ms=args.gpu_interval_ms)


def compare(args):
    reference = None
    rows = []
    timings = []
    for name in RUNS[args.trial]:
        out = args.root / name
        if not args.report_only:
            run_trial(args, name, out)
        signature, result = read_run(out, args.trial, timings)
        if reference is None:
            reference = signature
        if signature != reference:
            raise ValueError(f"Server, input or greedy output changed in {name}")
        if args.trial.startswith(("query-", "output-")) and rows:
            for baseline, current in zip(rows, result):
                if current["state_bytes"] + current["shared_bytes"] != baseline["state_bytes"]:
                    raise ValueError(f"State byte count mismatch in {name}, {current['case']}")
        rows.extend(result)
    write_csv(args.root / f"{args.trial}.csv", rows)
    if timings:
        output = {"experts": "expert-times.csv", "flat-8k": "flat-8k-times.csv",
                  **{trial: f"{trial}-layers.csv" for trial in COST_RUNS},
                  "pack-8k": "pack-8k-times.csv"}.get(args.trial, "layer-times.csv")
        write_csv(args.root / output, timings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", choices=RUNS)
    parser.add_argument("root", type=Path)
    parser.add_argument("--chunk", type=int, choices=(512, 1024, 2048))
    parser.add_argument("--gpu-interval-ms", type=int, choices=(100, 1000), default=1000)
    parser.add_argument("--model-dir", type=Path, default=bench.DEFAULT_DIR)
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--server", type=Path, default=bench.SERVER)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.trial == "long" and args.chunk not in (None, 1024):
        parser.error("The 64K reference requires --chunk 1024")
    if (args.trial in TRANSITIONS or args.trial in LAYER_RUNS) and args.chunk not in (None, 2048):
        parser.error("This comparison requires --chunk 2048")
    args.chunk = args.chunk or (1024 if args.trial in ("long", "edits") else 2048)
    bench.SERVER = args.server.resolve()
    compare(args)
