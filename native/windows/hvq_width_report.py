"""Validate hVQ width runs and export timing summaries without exposing raw token IDs."""

import argparse
import csv
import hashlib
import itertools
import json
import re
import sqlite3
import statistics as st
import struct
from collections import defaultdict
from datetime import datetime
from pathlib import Path


def require(test, message):
    if not test:
        raise ValueError(message)


def digest(ids):
    return hashlib.sha256(struct.pack(f"<{len(ids)}i", *ids)).hexdigest()


def native_times(text, mode, steps):
    if mode == "off":
        require(steps == 128, "Unexpected plain decode step count")
        return {}
    rounds = re.search(r"DSpark: (\d+) rounds \(scheduler skipped (\d+)\).*?histogram (.*)", text)
    cost = re.search(
        r"one round ([\d.]+) ms = draft ([\d.]+) \+ snapshot/rollback ([\d.]+) \+ verify ([\d.]+)", text
    )
    cap = re.search(r"verify graphs (\d+) for (\d+) ms, draft graphs (\d+) for (\d+) ms", text)
    graph = re.search(r"verify batches walked (\d+) rounds", text)
    require(rounds and cost and cap and graph, "Missing native DSpark timings")
    verified, skipped = int(rounds[1]), int(rounds[2])
    hist = [int(x.split(":")[1]) for x in rounds[3].split()]
    require(sum(hist) == verified and 0 <= steps - verified - skipped <= 1, "Inconsistent round counts")
    if mode in ("3", "5"):
        require(skipped == 0 and not any(hist[int(mode) + 1 :]), "Unexpected fixed width")
    return {
        "verified": verified,
        "skips": skipped,
        "direct": verified - int(graph[1]),
        "replays": int(graph[1]) - int(cap[1]),
        "verify_cap": int(cap[1]),
        "draft_cap": int(cap[3]),
        "capture_ms": int(cap[2]) + int(cap[4]),
        "round_ms": float(cost[1]),
        "draft_ms": float(cost[2]),
        "rollback_ms": float(cost[3]),
        "verify_ms": float(cost[4]),
        "accepted": sum(i * v for i, v in enumerate(hist)),
        "hist": " ".join(map(str, hist)),
    }


def read_run(folder, baseline):
    mode = folder.name.split("-")[-1]
    raw = (folder / "run.log").read_text(errors="replace")
    data = [json.loads(s) for s in (folder / "tokens.jsonl").read_text().splitlines()]
    with (folder / "results.csv").open() as f:
        rates = list(csv.DictReader(f))
    with (folder / "gpu.csv").open() as f:
        gpu = list(csv.reader(f, skipinitialspace=True))[1:]
    with (folder / "host.csv").open() as f:
        host = list(csv.reader(f))
    require(len(data) == len(rates) == 2, folder)
    require(host and all(int(r[1]) >= 2**31 and r[2] == "True" for r in host), folder)
    for ids, row, ctx in zip(data, rates, (2048, 8192)):
        first, last = (ids[k] for k in ("first_unix_us", "last_unix_us"))
        require(
            len(ids["prompt"]) == int(row["prefill_tokens"]) == ctx and int(row["ctx_tokens"]) == ctx, folder
        )
        require(len(ids["output"]) == int(row["gen_tokens"]) == 128 and row["kvcache_bytes"] == "0", folder)
        require(ids["prompt"] == baseline[ctx]["prompt"], f"{folder} prompt {ctx}")
        for index, (x, y) in enumerate(zip(ids["output"], baseline[ctx]["output"], strict=True)):
            require(x == y, f"{folder} output {ctx} differs at {index}")
        ms = (last - first) / 1000
        require(ms > 0 and abs(127000 / ms - float(row["gen_tps_ss"])) < 0.01, folder)
        samples = [
            r
            for r in gpu
            if first <= datetime.strptime(r[0], "%Y/%m/%d %H:%M:%S.%f").timestamp() * 1e6 <= last
        ]
        require(samples, f"{folder} no matching clock samples")
        stats = {
            "run": folder.name,
            "mode": mode,
            "ctx": ctx,
            "steps": ids["steps"],
            "decode_ms": ms,
            "ms_per_token": round(ms / 127, 4),
            "decode_tok_s": row["gen_tps_ss"],
            "prefill_tok_s": row["prefill_tps"],
            "sm_mhz": round(st.mean(int(r[3]) for r in samples)),
            "power_w": round(st.mean(float(r[2]) for r in samples), 2),
            "samples": len(samples),
            "power_cap": sum(r[5] == "Active" for r in samples),
            "thermal": sum(r[6] == "Active" for r in samples),
            "peak_c": max(float(r[4]) for r in samples),
            "min_free_gib": round(min(int(r[1]) for r in host) / 2**30, 3),
            "prompt_hash": digest(ids["prompt"]),
            "output_hash": digest(ids["output"]),
        }
        if not folder.name.startswith("trace-"):
            chunk, sep, raw = raw.partition(f"ds4-bench V4.1: ctx={ctx} ")
            require(sep, folder)
            stats.update(native_times(chunk, mode, ids["steps"]))
            if folder.name.startswith("io-"):
                stats.update(io_times(chunk, ctx, mode))
                expected = ids["steps"] - 1 if mode == "off" else stats["verified"] + stats["skips"]
                require(stats["blocks"] == expected, f"{folder} incomplete Engram demand trace at {ctx}")
        yield stats


def io_times(chunk, ctx, mode):
    # The first request follows a one-token warmup, each with its own open.
    section = chunk.rsplit("engram rows: open cached", 1)[-1]
    jobs = re.findall(
        r"engram demand pos=(\d+) n=(\d+) first=\d+ at_us=(\d+) queue_us=(\d+) work_us=(\d+)", section
    )
    waits = [re.findall(rf"engram slot={i} n=(\d+) wait_us=(\d+)", section) for i in range(2)]
    blocks = []
    for job, w0, w1 in zip(jobs, *waits, strict=True):
        pos, n, start, queue, work = map(int, job)
        require(n == int(w0[0]) == int(w1[0]), job)
        if pos >= ctx:
            require(1 <= n <= 6 and (mode != "off" or n == 1), job)
            if mode in ("3", "5"):
                require(n == int(mode) + 1, job)
            blocks.append((n, queue, work, int(w0[1]) + int(w1[1]), start))
    require(blocks, "No decode demand records")
    lengths, queues, works, delays, starts = zip(*blocks)
    intervals = [y - x for x, y in itertools.pairwise(starts)]
    slow = intervals.index(max(intervals))
    p95 = sorted(delays)[(95 * len(delays) - 1) // 100]
    return {
        "blocks": len(blocks),
        "positions": sum(lengths),
        "queue_ms": sum(queues) / 1000,
        "work_ms": sum(works) / 1000,
        "wait_ms": sum(delays) / 1000,
        "wait_p95_ms": p95 / 1000,
        "wait_max_ms": max(delays) / 1000,
        "block_rows": " ".join(map(str, lengths)),
        "longest_interval_ms": intervals[slow] / 1000,
        "interval_block": slow + 1,
        "interval_wait_ms": delays[slow] / 1000,
    }


def union_ms(rows, first, last):
    """Length of the union of intervals clipped to the emission window."""
    end = first
    ns = 0
    for a, b in sorted(rows):
        ns += max(0, min(last, b) - max(a, end))
        end = max(end, b)
    return ns / 1e6


def gpu_times(folder):
    db = sqlite3.connect((folder / "trace.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
    try:
        q = db.execute
        start = q("SELECT * FROM TARGET_INFO_SESSION_START_TIME").fetchone()[0]
        diag = q("SELECT * FROM DIAGNOSTIC_EVENT WHERE severity>1").fetchall()
        require(not diag, diag)
        picks = [
            r[0]
            for r in q("""SELECT end FROM CUPTI_ACTIVITY_KIND_KERNEL
            JOIN StringIds ON id=shortName WHERE value='argmax_kernel' ORDER BY end""")
        ]
        for log in (folder / "tokens.jsonl").read_text().splitlines():
            yield gpu_window(folder, q, start, picks, json.loads(log))
    finally:
        db.close()


def gpu_window(folder, q, start, picks, ids):
    ctx = len(ids["prompt"])
    # Match the CSV interval to the GPU clock using the session epoch.
    a, b = [ids[key] * 1000 - start for key in ("first_unix_us", "last_unix_us")]
    skew = [min(abs(t - epoch) for t in picks) / 1e6 for epoch in (a, b)]
    require(max(skew) < 10, (folder, ctx, skew))
    kernels = list(
        q(
            """SELECT start,end,correlationId,graphId,value
        FROM CUPTI_ACTIVITY_KIND_KERNEL JOIN StringIds ON id=shortName
        WHERE end>? AND start<? ORDER BY start""",
            (a, b),
        )
    )
    ranges = [(x, y) for x, y, *_ in kernels]
    groups = defaultdict(list)
    for x, y, c, g, n in kernels:
        if g is not None:
            groups[(g, c)].append((x, y, n))
    gpu = ranges.copy()
    for table in ("MEMCPY", "MEMSET"):
        gpu.extend(q(f"SELECT start,end FROM CUPTI_ACTIVITY_KIND_{table} WHERE end>? AND start<?", (a, b)))
    dur = (b - a) / 1e6
    busy = union_ms(gpu, a, b)
    calls = list(
        q(
            """SELECT start,end,value FROM CUPTI_ACTIVITY_KIND_RUNTIME
        JOIN StringIds ON id=nameId WHERE end>? AND start<? ORDER BY start""",
            (a, b),
        )
    )

    def exposed(api):
        times = [(x, y) for x, y, n in calls if api in n]
        return union_ms(gpu + times, a, b) - busy

    # These two fixed widths have distinct target and draft graph sizes.
    # Some drafts use four argmax kernels, just like a width-three target.
    verify = []
    k = int(folder.name.split("-")[-1])
    by_type = defaultdict(list)
    for batch in groups.values():
        n = sum(n == "argmax_kernel" for x, y, n in batch)
        if len(batch) > 1000:
            require(n == k + 1, (folder, ctx, n))
            verify.extend(batch)
            kind = "verify"
        else:
            require(len(batch) < 300 and 1 <= n <= 5, (folder, ctx, n))
            kind = "draft"
        by_type[kind].append((min(x for x, y, n in batch), max(y for x, y, n in batch)))
    require(len(by_type["verify"]) == ids["steps"] - 1, (folder, ctx))
    record = {
        "mode": k,
        "ctx": ctx,
        "steps": ids["steps"],
        "decode_ms": dur,
        "gpu_ms": busy,
        "kernel_ms": union_ms(ranges, a, b),
        "uncovered_ms": dur - busy,
        "instantiate_ms": exposed("GraphInstantiate"),
        "launch_ms": exposed("GraphLaunch"),
        "max_skew_ms": max(skew),
    }
    for group in ("verify", "draft"):
        times = [max(0, min(b, y) - max(a, x)) / 1e6 for x, y in by_type[group]]
        record[group + "_launches"] = len(times)
        record[group + "_median_ms"] = st.median(times)
        record[group + "_sum_ms"] = sum(times)

    # Subtract the union of all other target kernels to isolate time
    # exclusively covered by the named families in these graphs.
    def occupied(exclude=()):
        return union_ms([(x, y) for x, y, n in verify if not n.startswith(exclude)], a, b)

    vq = "v41_vq_"
    q4 = "v41_q4k_"
    total = occupied()
    record.update(
        target_kernel_ms=total,
        vq_only_ms=total - occupied(vq),
        q4k_only_ms=total - occupied(q4),
        vq_or_q4k_only_ms=total - occupied((vq, q4)),
    )
    # Individual durations overlap. Use these to compare the same kernels
    # across widths, never to calculate total GPU time.
    for kernel in ("vq_gu_persist_n", "vq_dn_persist_n", "q4k_gemv1_stage", "q4k_gemv1_pipe"):
        durations = [(y - x) / 1000 for x, y, n in verify if n == f"v41_{kernel}_kernel"]
        record[kernel + "_per_graph"] = len(durations) / record["verify_launches"]
        record[kernel + "_median_us"] = st.median(durations)
    return {key: round(value, 4) for key, value in record.items()}


def write_csv(path, rows):
    with path.open("x", newline="") as f:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Run directory from hvq_width.py")
    parser.add_argument("out", type=Path, help="Destination for new CSV files")
    parser.add_argument("--blocks", type=int, default=3)
    args = parser.parse_args()
    require(args.blocks > 0, "Need at least one block")
    root = args.root
    control = root / "1f-off"
    reference = json.loads((control / "meta.json").read_text())
    baseline = {
        len(r["prompt"]): r for r in map(json.loads, (control / "tokens.jsonl").read_text().splitlines())
    }
    modes = ("off", "3", "5", "auto")
    names = [
        f"{block}{d}-{m}"
        for block in range(1, args.blocks + 1)
        for d in ("f", "r")
        for m in (modes if d == "f" else modes[::-1])
    ]
    if any(root.glob("trace-*")):
        names.extend(["trace-5", "trace-3"])
    if any(root.glob("io-*")):
        names.extend("io-" + m for m in modes)
        if (root / "io-repeat-auto").is_dir():
            names.append("io-repeat-auto")
    rows, traces = [], []
    for name in names:
        folder = root / name
        meta = json.loads((folder / "meta.json").read_text())
        settings = reference["settings"].copy()
        if name.startswith("io-"):
            settings["DS41_N1X_IO_TRACE"] = "1"
        require(meta["binary"] == reference["binary"] and meta["settings"] == settings, folder)
        cmd = meta["cmd"]
        base = reference["cmd"]
        mode = name.split("-")[-1]
        flags = {"auto": [], "off": ["--no-dspark"]}.get(mode, ["--dspark-verify", mode])
        expected = base[:-1] + flags
        for flag in ("--token-log", "--csv"):
            i = expected.index(flag) + 1
            expected[i] = str(Path(expected[i]).parent.with_name(name) / Path(expected[i]).name)
        require(cmd[cmd.index("--cuda") - 1 :] == expected, folder)
        rows.extend(read_run(folder, baseline))
        if name.startswith("trace-"):
            traces.extend(gpu_times(folder))
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "width.csv", rows)
    if traces:
        write_csv(args.out / "width-traces.csv", traces)
    print(len(rows), "matching requests,", len(traces), "traced windows")


if __name__ == "__main__":
    main()
