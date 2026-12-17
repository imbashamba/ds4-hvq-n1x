"""Compare 1214 hVQ verification schedules and the experimental serial workspace."""

import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path
import re

import psutil

import hvq_benchmark as bench
from hvq_benchmark_report import write_csv
import hvq_serving
import hvq_session


TRIALS = {
    "widths": ("auto-a", "three-a", "bins-a", "bins-b", "three-b", "auto-b"),
    "workspace": ("fresh-a", "park-a", "park-b", "fresh-b"),
    "prototype": ("stable-a", "reuse-a", "reuse-b", "stable-b"),
}


def mixed(endpoint, record):
    for topic in ("tools", "sliding window maximum", "stable binary insertion sort"):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            if topic == "tools":
                hvq_session.run(endpoint, bench.MODEL)
            else:
                hvq_session.mixed(endpoint, bench.MODEL, topic)
        for line in buf.getvalue().splitlines():
            record(topic=topic, **json.loads(line))


def workspace(endpoint, record):
    def send(name, text, limit):
        row = bench.sample(endpoint, text, limit)
        if name.startswith("alt") and row["cached"]:
            raise ValueError("Unexpected prefix reuse")
        record(case=name, **row)

    for limit in (16, 96):
        for i in (17, 21, 34, 47, 17, 21):
            text = (f"Write a Python function named solve that returns the input plus {i}. "
                    "Include four assert-based examples. Output only the code.")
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
    if name.startswith("bins"):
        opts["DS41_N1X_VERIFY_BINS"] = "1"
    if name.startswith(("stable", "reuse")):
        opts["DS41_N1X_STABLE"] = "1"
    if name.startswith(("park", "reuse")):
        opts["DS41_N1X_GRAPH_REUSE"] = "1"
    return opts, 3 if name.startswith(("three", "fresh", "park")) else None


def measure(args, name):
    def probe(endpoint, record):
        record(case="warmup", **bench.sample(endpoint, "Give me the first hundred digits of pi.", 24))
        (workspace if args.trial == "workspace" else mixed)(endpoint, record)

    if any((p.info["name"] or "").lower() == "hv-replay.exe" for p in psutil.process_iter(["name"])):
        raise RuntimeError("Another prototype is running")
    opts, width = options(name)
    config = argparse.Namespace(action=args.trial, port=args.port, model_dir=args.model_dir,
                                output=args.root / name, minutes=0, chunk=1024)
    bench.run(config, workload=probe, overrides=opts, trace=True, verify_width=width)


def read_run(path, trial):
    meta = json.loads((path / "meta.json").read_text())
    opts, width = options(path.name)
    settings = meta["settings"].copy()
    cmd = meta["command"].copy()
    if width:
        if cmd[-2:] != ["--dspark-verify", str(width)]:
            raise ValueError(f"Incorrect width in {path}")
        del cmd[-2:]
    if ("--dspark-verify" in cmd or any(settings.pop(k, None) != v for k, v in opts.items())
            or {"DS41_N1X_STABLE", "DS41_N1X_GRAPH_REUSE", "DS41_N1X_VERIFY_BINS"} & settings.keys()):
        raise ValueError(f"Incorrect configuration in {path}")
    signature = (meta["server_sha256"], meta["corpus_sha256"], cmd, settings)
    events = [json.loads(line) for line in (path / "requests.jsonl").read_text().splitlines()]
    parts = (path / "server.log").read_text(errors="replace").split("engram rows: open cached")[2:]
    rows = events[2:-1]
    if ([r["case"] for r in events[:2]] != ["ready", "warmup"] or events[-1]["case"] != "complete"
            or len(parts) != len(rows) or len(rows) != (21 if trial == "workspace" else 17)):
        raise ValueError(f"Incomplete trial in {path}")
    result = []
    for i, (r, log) in enumerate(zip(rows, parts), 1):
        tokens = [int(t) for t in re.findall(r"\[emit\] \d+ (\d+)", log)]
        costs = re.findall(r"\[dspark-cost\] k=(\d+) verify_us=\d+ graph=(\d)", log)
        ks = [int(k) for k, _ in costs]
        graphs = re.findall(
            r"\[graph-cost\] pos=\d+ n=([2-6]) capture=(\w+) prep_us=\d+ check_us=(\d+) launch_us=(\d+)", log)
        states = [state for _, state, _, _ in graphs]
        setup = sum(int(check) + int(launch) for _, state, check, launch in graphs if state != "reuse")
        restored = "restored verification workspace" in log
        summary = re.search(r"DSpark: (\d+) rounds", log)
        if (not summary or len(tokens) < r["output"] or "capture failed" in log
                or [int(n) - 1 for n, _, _, _ in graphs] != [int(k) for k, g in costs if g == "1"]
                or len(ks) != int(summary[1])):
            raise ValueError(f"Unexpected response or trace in {path}, request {i}")
        if (restored and ("DS41_N1X_GRAPH_REUSE" not in opts or r["case"] == "math"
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
    if "DS41_N1X_GRAPH_REUSE" in opts and not any(r["restored"] for r in result):
        raise ValueError(f"No workspace restored in {path}")
    return signature, result


def compare(args):
    reference = None
    all_rows = []
    for name in TRIALS[args.trial]:
        if not args.report_only:
            measure(args, name)
        signature, rows = read_run(args.root / name, args.trial)
        # The sampled fallback has a separate numerical answer check.
        # The edit turn can reuse one more token depending on where verification ended.
        outputs = [(r["topic"], r["case"], r["prompt"],
                    bool(r["cached"]) if r["case"] == "edit" else r["cached"],
                    None if r["case"] == "math" else (r["output"], r["token_sha256"])) for r in rows]
        if reference is None:
            reference = signature, outputs
        if reference != (signature, outputs):
            raise ValueError(f"Build, request, cache or greedy output mismatch in {name}")
        all_rows.extend(rows)
    write_csv(args.root / f"{args.trial}.csv", all_rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", choices=TRIALS)
    parser.add_argument("root", type=Path)
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--model-dir", type=Path, default=bench.DEFAULT_DIR)
    parser.add_argument("--port", type=int, default=8081)
    args = parser.parse_args()
    if args.trial != "widths":
        bench.SERVER = bench.ROOT / "target/n1x/hv-replay.exe"
    compare(args)
