"""Compare 1214 hVQ verification schedules, workspace reuse and launcher defaults."""

import argparse
from functools import partial
import hashlib
import json
from pathlib import Path
import re

import hvq_benchmark as bench
from hvq_benchmark_report import power_samples, trial_resources, write_csv
import hvq_serving
import hvq_session


TRIALS = {
    "widths": ("auto-a", "three-a", "bins-a", "bins-b", "three-b", "auto-b"),
    "workspace": ("fresh-a", "park-a", "park-b", "fresh-b"),
    "prototype": ("stable-a", "reuse-a", "reuse-b", "stable-b"),
    "persistent": ("auto-a", "retain-a", "retain-b", "auto-b"),
    "bounds": ("fresh-a", "park-a"),
    "query-bounds": ("park-0", "park-1"),
    "output-bounds": ("park-o0", "park-o1"),
    "rollback-bounds": ("park-check0", "park-check1"),
    "index-bounds": ("park-index0-a", "park-index1-a", "park-index1-b", "park-index0-b"),
    "index-limits": ("three-index0-a", "three-index1-a"),
    "index-mixed": ("auto-index0-a", "auto-index1-a"),
    "defaults": ("old-a", "default-a", "default-b", "old-b"),
    "staging": ("global-a", "shared-a", "shared-b", "global-b"),
}


def solve(number):
    return (f"Write a Python function named solve that returns the input plus {number}. "
            "Include four assert-based examples. Output only the code.")


# Alternate the workspace limits, then leave and re-enter through either
# prompt boundary and through the 512-position generation budget.
BOUNDS = (64, 9, 8, 9, 65, 64, 9, 29, 64, 9)
INDEX_LIMITS = (511, 512, 513, 1023, 1024, 1025)
SCRATCH_BOUNDS = ("query-bounds", "output-bounds", "rollback-bounds", "index-bounds", "index-limits")
BOUND_TRIALS = ("bounds", *SCRATCH_BOUNDS)
MIXED_LOGITS = ("staging", "index-mixed")
PROFILED = ("defaults", *MIXED_LOGITS, "index-bounds", "index-limits")
FULL_CHUNK = {*PROFILED, *SCRATCH_BOUNDS}
LOGIT_TRIALS = {*BOUND_TRIALS, *MIXED_LOGITS}


def generation_limit(n):
    if n in INDEX_LIMITS:
        return 24
    return 512 if n == 29 else 48


def bounds(endpoint, record, dump, sizes):
    record = bench.with_first_logits(record, dump)
    prompts = {8: "Write a function.", 9: "Write a Python function.", 29: solve(17),
               64: solve(21) + " a" * 35, 65: solve(34) + " b" * 36}
    for n in sizes:
        limit = generation_limit(n)
        text = solve(17) + " a" * (n - 29) if n in INDEX_LIMITS else prompts[n]
        row = bench.sample(endpoint, text, limit)
        record(case=f"bounds-{n}", limit=limit, **row)


def mixed(endpoint, record):
    hvq_session.run(endpoint, bench.MODEL, record=partial(record, topic="tools"))
    for topic in ("sliding window maximum", "stable binary insertion sort"):
        hvq_session.mixed(endpoint, bench.MODEL, topic, record=partial(record, topic=topic))


def workspace(endpoint, record):
    def send(name, text, limit):
        row = bench.sample(endpoint, text, limit)
        if name.startswith("alt") and row["cached"]:
            raise ValueError("Unexpected prefix reuse")
        record(case=name, **row)

    for limit in (16, 96):
        for i in (17, 21, 34, 47, 17, 21):
            text = solve(i)
            send(f"alt-{limit}-{i}", text, limit)
    send("resend", text, 96)
    send("resize", text, 32)
    for i in (32, 27, 42, 35):
        numbers = "Reply with the following numbers in reverse order, separated by spaces. "
        numbers += " ".join(str(i + j) for j in range(10))
        send(f"copy-{i}", numbers, 32)
    hvq_serving.ask(endpoint, record, *next(hvq_serving.cases()), seed=1215)
    send("after", text, 96)
    send("after-copy", numbers, 32)


def options(name):
    opts = dict(DS41_N1X_ASYNC="1", DS41_N1X_READERS="4")
    if any(name in TRIALS[t] for t in (*SCRATCH_BOUNDS, "index-mixed")):
        opts.update(DS41_N1X_PREFETCH="1", DS41_N1X_SUFFIX="1", DS41_N1X_VQ_STAGE="1",
                    DS41_N1X_FLAT_MMA="1", DS41_N1X_PACK_MMA="1", DS41_N1X_PACK_Q="1",
                    DS41_N1X_PREFILL_SYNC="cost")
        if name in TRIALS["query-bounds"]:
            opts["DS41_N1X_PACK_Q"] = name[-1]
        if name in TRIALS["output-bounds"]:
            opts["DS41_N1X_PACK_O"] = name[-1]
        if name in TRIALS["rollback-bounds"]:
            opts["DS41_ROLLBACK_CHECK"] = name[-1]
        if "-index" in name:
            opts["DS41_N1X_SHORT_INDEX"] = str(int("-index1-" in name))
        if name in TRIALS["index-mixed"]:
            opts.update(DS41_N1X_GRAPH_REUSE="1", DS41_N1X_IO_TRACE="1")
        if name in TRIALS["index-limits"]:
            opts["DS41_ROLLBACK_CHECK"] = "1"
    if name in TRIALS["staging"]:
        opts.update(DS41_N1X_GRAPH_REUSE="1", DS41_N1X_PREFETCH="1", DS41_N1X_SUFFIX="1",
                    DS41_N1X_IO_TRACE="1", DS41_N1X_VQ_TRACE="1",
                    DS41_N1X_VQ_STAGE=str(int(name.startswith("shared"))))
    if name in TRIALS["defaults"]:
        enabled = "1" if name.startswith("default") else "0"
        opts.update(DS41_N1X_IO_TRACE="1", DS41_N1X_PREFETCH=enabled, DS41_N1X_GRAPH_REUSE=enabled)
    if name.startswith("bins"):
        opts["DS41_N1X_VERIFY_BINS"] = "1"
    if name.startswith(("stable", "reuse")):
        opts["DS41_N1X_STABLE"] = "1"
    if name.startswith(("park", "reuse", "retain")):
        opts["DS41_N1X_GRAPH_REUSE"] = "1"
    return opts, 3 if name.startswith(("three", "fresh", "park")) else None


def measure(args, name):
    def probe(endpoint, record):
        if args.trial in MIXED_LOGITS:
            record = bench.with_first_logits(record, dump)
        record(case="warmup", **bench.sample(endpoint, "Give me the first hundred digits of pi.", 24))
        if args.trial == "defaults":
            hvq_serving.ask(endpoint, record, "recall", hvq_serving.ledger(), "72519", limit=16)
        if args.trial in BOUND_TRIALS:
            bounds(endpoint, record, dump, INDEX_LIMITS if args.trial == "index-limits" else BOUNDS)
        else:
            (workspace if args.trial == "workspace" else mixed)(endpoint, record)

    opts, width = options(name)
    config = argparse.Namespace(action=args.trial, port=args.port, model_dir=args.model_dir,
                                output=args.root / name, minutes=0, chunk=2048 if args.trial in FULL_CHUNK else 1024)
    if args.trial in LOGIT_TRIALS:
        dump = config.output.resolve() / "logits.f32"
        opts["DS41_GEN_LOGITS"] = str(dump)
    bench.run(config, workload=probe, overrides=opts, trace=True, verify_width=width, track_power=True)


def replay_draft_stops(row, log, costs):
    """Price a switch to single-token decode after one or two consecutive misses."""
    rounds = [tuple(map(int, m)) for m in re.findall(
        r"\[dspark\] pos (\d+) k (\d+) val \S+ acc (\d+)", log)]
    extra = re.search(r"one round [\d.]+ ms = draft ([\d.]+) \+ snapshot/rollback ([\d.]+) "
                      r"\+ verify [\d.]+ \+ argmax ([\d.]+)", log)
    positions = [int(p) for p in re.findall(r"\[emit\] (\d+) ", log)]
    if (not rounds or not extra or not positions or rounds[0][0] != row["prompt"]
            or positions != list(range(row["prompt"], row["prompt"] + len(positions)))
            or not rounds[-1][0] < positions[-1] <= rounds[-1][0] + 1 + rounds[-1][2]
            or any(a > k for _, k, a in rounds)
            or any(pos + a + 1 != nxt[0] for (pos, _, a), nxt in zip(rounds, rounds[1:]))
            or [k for _, k, _ in rounds if k] != [int(k) for k, _, _ in costs]):
        raise ValueError(f"Inconsistent draft replay in {row['run']}, request {row['request']}")
    # The summary averages these three costs over positive-width rounds.
    overhead = sum(map(float, extra.groups()))
    for threshold in (1, 2):
        misses = used = 0
        for i, (pos, k, accepted) in enumerate(rounds):
            if misses == threshold:
                break
            misses = misses + 1 if k and not accepted else 0
            used += int(k > 0)
        else:
            i, pos = len(rounds), positions[-1]
        remaining = costs[used:]
        # A zero-width round already paid for one single step. Cancel it
        # on both sides and give no credit for the unmeasured draft.
        zero = len(rounds) - i - len(remaining)
        steps = positions[-1] - pos - zero
        verify = sum(int(us) for _, us, _ in remaining) / 1000
        yield dict(run=row["run"], request=row["request"], case=row["case"], misses=threshold,
                   rounds=len(remaining), zero_width=zero, steps=steps, verify_ms=verify,
                   estimated_ms=round(verify + overhead * len(remaining), 3))


def read_run(path, trial, replay=None):
    meta = json.loads((path / "meta.json").read_text())
    opts, width = options(path.name)
    settings = meta["settings"].copy()
    cmd = meta["command"].copy()
    if trial in LOGIT_TRIALS and Path(settings.pop("DS41_GEN_LOGITS", "")).name != "logits.f32":
        raise ValueError(f"Missing logit dump setting in {path}")
    if width:
        if cmd[-2:] != ["--dspark-verify", str(width)]:
            raise ValueError(f"Incorrect width in {path}")
        del cmd[-2:]
    if ("--dspark-verify" in cmd or any(settings.pop(k, None) != v for k, v in opts.items())
            or {"DS41_N1X_STABLE", "DS41_N1X_GRAPH_REUSE", "DS41_N1X_VERIFY_BINS"} & settings.keys()):
        raise ValueError(f"Incorrect configuration in {path}")
    signature = (meta["server_sha256"], meta["corpus_sha256"], cmd, settings)
    events = [json.loads(line) for line in (path / "requests.jsonl").read_text().splitlines()]
    ac = power_samples(path, meta, events[-1]["elapsed"]) if "power_available" in meta else None
    reuse = opts.get("DS41_N1X_GRAPH_REUSE") == "1"
    trace = (path / "server.log").read_text(errors="replace")
    parts = trace.split("engram rows: open cached")[2:]
    if trial == "staging":
        grants = re.findall(r"\[vq-stage\] nbit=(\d+) shared=(\d+) enabled=(\d)", trace)
        expected = [("12", "94208", "1"), ("13", "96256", "1")] if opts["DS41_N1X_VQ_STAGE"] == "1" else []
        if (sorted(grants) != expected or settings.get("DS41_N1X_CHUNK") != "2048" or not ac
                or "parallel Engram batch unavailable" in trace):
            raise ValueError(f"Invalid VQ staging configuration in {path}")
    rows = events[2:-1]
    sizes = INDEX_LIMITS if trial == "index-limits" else BOUNDS
    if trial in FULL_CHUNK and (not ac or meta["action"] != trial or settings["DS41_N1X_CHUNK"] != "2048"):
        raise ValueError(f"Incorrect trial configuration or power trace in {path}")
    if trial in SCRATCH_BOUNDS:
        # Warmup creates the slot. The 8, 65 and long-budget 29 prompts
        # leave it, then the next eligible prompt creates it again.
        for phase, key, width in (("query", "DS41_N1X_PACK_Q", 27392), ("output", "DS41_N1X_PACK_O", 9888)):
            if key not in opts:
                if key in settings:
                    raise ValueError(f"Unexpected {key} in {path}")
                continue
            per_row = width * 4 if opts[key] == "1" else 0
            allocations = (events[1]["prompt"], *INDEX_LIMITS) if trial == "index-limits" else (64, 8, 64, 65, 64, 29, 64)
            expected = [(n, per_row * n if n >= 64 else 0) for n in allocations]
            found = re.findall(rf"\[v41-{phase}\] rows=(\d+) shared_bytes=(\d+)", trace)
            if [tuple(map(int, m)) for m in found] != expected:
                raise ValueError(f"Incorrect {phase} storage in {path}")
    count = len(sizes) if trial in BOUND_TRIALS else {"workspace": 21, "defaults": 18}.get(trial, 17)
    if ([r["case"] for r in events[:2]] != ["ready", "warmup"] or events[-1]["case"] != "complete"
            or len(parts) != len(rows) or len(rows) != count):
        raise ValueError(f"Incomplete trial in {path}")
    if trial == "defaults" and (settings.get("DS41_N1X_CHUNK") != "2048" or not ac
                                or rows[0]["case"] != "recall" or not rows[0]["passed"]
                                or rows[0]["prompt"] != 24027 or rows[0]["answer"] != "72519"):
        raise ValueError(f"Invalid defaults comparison in {path}")
    if trial in PROFILED:
        resources = trial_resources(path, meta, events[1]["elapsed"], events[-1]["elapsed"])
    result = []
    for i, (r, log) in enumerate(zip(rows, parts), 1):
        tokens = [int(t) for t in re.findall(r"\[emit\] \d+ (\d+)", log)]
        costs = re.findall(r"\[dspark-cost\] k=(\d+) verify_us=(\d+) graph=(\d)", log)
        ks = [int(k) for k, _, _ in costs]
        graphs = re.findall(
            r"\[graph-cost\] pos=\d+ n=([2-6]) capture=(\w+) prep_us=\d+ check_us=(\d+) launch_us=(\d+)", log)
        states = [state for _, state, _, _ in graphs]
        setup = sum(int(check) + int(launch) for _, state, check, launch in graphs if state != "reuse")
        restored = "restored verification workspace" in log
        summary = re.search(r"DSpark: (\d+) rounds", log)
        if (not summary or len(tokens) < r["output"] or "capture failed" in log
                or [int(n) - 1 for n, _, _, _ in graphs] != [int(k) for k, _, g in costs if g == "1"]
                or len(ks) != int(summary[1])):
            raise ValueError(f"Unexpected response or trace in {path}, request {i}")
        if (restored and (not reuse or r["case"] == "math"
                          or not 9 <= r["prompt"] <= 64)):
            raise ValueError(f"Unexpected workspace restore in {path}, request {i}")
        if r["case"] == "math" and not r["passed"]:
            raise ValueError("Sampled arithmetic check failed")
        result.append(dict(run=path.name, request=i, topic=r.get("topic", "workspace"), case=r["case"],
                           prompt=r["prompt"], cached=r["cached"], output=r["output"],
                           wall_s=r["seconds"], ttft_ms=r["ttft_ms"], decode_tps=r["decode_tok_s"],
                           rounds=len(ks), changes=sum(a != b for a, b in zip(ks, ks[1:])),
                           direct=len(ks) - len(states), captures=len(states) - states.count("reuse"),
                           invalidated=states.count("invalidated"), bucket=states.count("bucket"),
                           first_check_launch_ms=setup / 1000,
                           replays=states.count("reuse"), restored=int(restored),
                           token_sha256=hashlib.sha256(json.dumps(tokens).encode()).hexdigest()))
        if trial in BOUND_TRIALS:
            n = sizes[i - 1]
            eligible = n in (9, 64)
            expect_restore = (path.name.startswith("park") and eligible
                              and (i == 1 or sizes[i - 2] in (9, 64)))
            if (r["prompt"] != n or r["limit"] != generation_limit(n)
                    or not re.fullmatch("[0-9a-f]{64}", r["logits_sha256"])
                    or restored != expect_restore or ("(parked)" in log) != (eligible and path.name.startswith("park"))
                    or (restored and "reuse" not in states)):
                raise ValueError(f"Boundary mismatch in {path}, request {i}, prompt {r['prompt']}")
            result[-1].update(limit=r["limit"], logits_sha256=r["logits_sha256"], content_sha256=r["sha256"])
            if trial in ("rollback-bounds", "index-limits"):
                accepted = [int(x) for x in re.findall(r"\[dspark\] pos \d+ k [1-5] val \S+ acc (\d+)", log)]
                checks = re.findall(r"rollback check PASS: pos \d+ keep (\d+)/(\d+)", log)
                expected = [(str(a + 1), str(k + 1)) for a, k in zip(accepted, ks)]
                if (len(accepted) != len(ks) or "rollback check FAIL" in log
                        or checks != (expected if opts["DS41_ROLLBACK_CHECK"] == "1" else [])):
                    raise ValueError(f"Rollback mismatch in {path}, request {i}")
                result[-1].update(checks=len(checks), rejected=accepted.count(0),
                                  partial=sum(0 < a < k for a, k in zip(accepted, ks)),
                                  full=sum(a == k for a, k in zip(accepted, ks)))
        if "DS41_N1X_SHORT_INDEX" in opts:
            hits = [tuple(map(int, m)) for m in re.findall(
                r"\[v41-visible\] L(\d+) pos=(\d+) rows=(\d+) ratio=(\d+) graph=(\d)", log)]
            enabled = opts["DS41_N1X_SHORT_INDEX"] == "1"
            prefill = {layer for layer, pos, count, _, g in hits if not g and pos == 0 and count == r["prompt"]}
            expected = {layer for layer, ratio in ((2, 2), (20, 1))
                        if enabled and not r["cached"] and r["prompt"] <= ratio * 512}
            if (prefill != expected or any(not enabled or pos + count > ratio * 512 or
                    (layer, ratio) not in ((2, 2), (20, 1)) for layer, pos, count, ratio, _ in hits)):
                raise ValueError(f"Incorrect visible index dispatch in {path}, request {i}")
            result[-1].update(visible_direct=sum(g == 0 for *_, g in hits),
                              visible_capture=sum(g == 1 for *_, g in hits))
        if trial in MIXED_LOGITS:
            if not re.fullmatch("[0-9a-f]{64}", r.get("logits_sha256", "")):
                raise ValueError(f"Missing first-token logits in {path}")
            result[-1].update(logits_sha256=r["logits_sha256"])
            if trial == "staging" and replay is not None:
                replay.extend(replay_draft_stops(result[-1], log, costs))
        if trial in PROFILED:
            hits = re.findall(r"engram prefetched pos=(\d+) n=(\d+)", log)
            blocks = re.findall(r"\[v41\] pos (\d+)\+(\d+) L00 ok", log)
            expected = blocks[1:] if opts["DS41_N1X_PREFETCH"] == "1" else []
            if (hits != expected or (r["prompt"] - r["cached"] > 2048 and len(blocks) < 2)
                    or "parallel Engram batch unavailable" in log):
                raise ValueError(f"Unexpected prefetch in {path}, request {i}")
            result[-1].update(ready_s=events[0]["elapsed"], warmup_s=events[1]["seconds"],
                              ac_samples=ac, prefetched=len(hits), **resources,
                              verify_ms=sum(int(us) for _, us, _ in costs) / 1000,
                              verify_2_3_rows=sum(k <= 2 for k in ks),
                              verify_2_3_ms=sum(int(us) for k, us, _ in costs if int(k) <= 2) / 1000)
        if trial in ("persistent", *BOUND_TRIALS, *PROFILED):
            prompt = re.findall(r"\[ptok\] (\d+) (\d+)", log)
            decisions = re.findall(r"\[dspark\] pos \d+ k (\d+) val (\S+)", log)
            widths = [int(k) for k, _ in decisions]
            if (len(prompt) != r["prompt"] or (r.get("topic") != "tools" and r["cached"])
                    or [k for k in widths if k] != ks):
                raise ValueError(f"Unexpected prompt, prefix reuse or width trace in {path}, request {i}")
            result[-1].update(prompt_sha256=hashlib.sha256(json.dumps(prompt).encode()).hexdigest(),
                              initial_widths=" ".join(map(str, widths[:4])), zero_width=widths.count(0))
            if trial == "defaults":
                result[-1]["below_break_even"] = sum(float(v) < 1 for _, v in decisions)
    if reuse and not any(r["restored"] for r in result):
        raise ValueError(f"No workspace restored in {path}")
    if trial == "index-bounds" and opts["DS41_N1X_SHORT_INDEX"] == "1" and not all(
            re.search(rf"\[v41-visible\] L{layer} .+ graph=1", trace) for layer in (2, 20)):
        raise ValueError(f"Missing visible index capture in {path}")
    return signature, result


def compare(args):
    reference = None
    all_rows = []
    replay = []
    for name in TRIALS[args.trial]:
        if not args.report_only:
            measure(args, name)
        signature, rows = read_run(args.root / name, args.trial, replay)
        # The sampled fallback has a separate numerical answer check.
        # The edit turn can reuse one more token depending on where verification ended.
        outputs = [(r["topic"], r["case"], r["prompt"], r.get("prompt_sha256"),
                    bool(r["cached"]) if r["case"] == "edit" else r["cached"],
                    None if r["case"] == "math" else (r["output"], r["token_sha256"]),
                    r.get("logits_sha256"), r.get("content_sha256")) for r in rows]
        if reference is None:
            reference = signature, outputs
        if reference != (signature, outputs):
            raise ValueError(f"Build, request, cache or greedy output mismatch in {name}")
        all_rows.extend(rows)
    write_csv(args.root / f"{args.trial}.csv", all_rows)
    if replay:
        write_csv(args.root / "draft-replay.csv", replay)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", choices=TRIALS)
    parser.add_argument("root", type=Path)
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--model-dir", type=Path, default=bench.DEFAULT_DIR)
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--server", type=Path, help="Use an isolated build for both arms")
    args = parser.parse_args()
    if args.server:
        bench.SERVER = args.server.resolve()
    elif args.trial == "bounds":
        bench.SERVER = bench.ROOT / "target/n1x/hv-slot.exe"
    elif args.trial != "widths" and args.trial not in FULL_CHUNK:
        bench.SERVER = bench.ROOT / "target/n1x/hv-replay.exe"
    compare(args)
