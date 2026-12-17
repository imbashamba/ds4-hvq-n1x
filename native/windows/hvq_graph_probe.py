"""Trace repeated 1214 hVQ requests with normal CUDA graphs and direct dispatch."""

import argparse
import json
from pathlib import Path
import re

import hvq_benchmark as bench
from hvq_benchmark_report import write_csv
import hvq_serving


RUNS = ("graphs-a", "direct-a", "direct-b", "graphs-b")
CASES = ("math", "code-16", "tool", "code-128")


def probe(endpoint, record):
    examples = list(hvq_serving.cases())
    prompt = ("Implement a sliding window maximum in pure Python. Include type annotations, "
              "a docstring, and example assertions. Output only the code.")
    record(case="warmup", **bench.sample(endpoint, "Give me the first hundred digits of pi.", 24))
    for cycle in range(1, 5):
        def emit(**row):
            if row["cached"] or not row.get("passed", True):
                raise ValueError(row)
            record(cycle=cycle, **row)

        # Alternate independent prompts so KV reuse cannot mask graph setup.
        for idx, cap in [(0, 16), (24, 128)]:
            hvq_serving.ask(endpoint, emit, *examples[idx], seed=1215 + idx)
            emit(case=f"code-{cap}", **bench.sample(endpoint, prompt, cap))


def timings(log, enabled):
    # k=0 single-token graphs are outside the DSpark verification count.
    rounds = int(re.search(r"DSpark: (\d+) rounds", log)[1])
    costs = re.findall(r"\[dspark-cost\] k=(\d+) verify_us=(\d+) graph=(\d)", log)
    launches = [(int(n) - 1, state, int(us)) for n, state, us in re.findall(
        r"\[graph-cost\] pos=\d+ n=(\d+) capture=(\w+) prep_us=\d+ check_us=\d+ launch_us=(\d+)",
        log) if int(n) > 1]
    if len(costs) != rounds or [int(k) for k, _, g in costs if g == "1"] != [k for k, _, _ in launches]:
        raise ValueError("Incomplete verification trace")
    if (enabled != bool(launches) or "capture failed" in log or
            (not enabled and ("[graph-cost]" in log or "draft graph (top-up" in log))):
        raise ValueError("Unexpected graph mode")
    v, d = map(int, re.search(r"verify graphs \d+ for (\d+) ms, draft graphs \d+ for (\d+) ms", log).groups())
    first = [us for _, state, us in launches if state != "reuse"]
    return dict(rounds=rounds, direct=rounds - len(launches),
                first_launch=len(first), replay=len(launches) - len(first),
                first_launch_ms=sum(first) / 1000,
                verify_capture_ms=v, draft_capture_ms=d)


def summarize(root):
    result = []
    configurations = set()
    for name in RUNS:
        source = root / name
        meta = json.loads((source / "meta.json").read_text())
        settings = meta["settings"].copy()
        disabled = settings.pop("DS41_NO_GRAPH", None)
        if disabled != ("1" if name.startswith("direct") else None):
            raise ValueError(f"Incorrect graph setting in {name}")
        configurations.add((meta["server_sha256"], tuple(meta["command"]), tuple(sorted(settings.items()))))
        log = (source / "server.log").read_text(errors="replace")
        parts = log.split("engram rows: open cached")[2:]  # omit boot and warmup
        events = [json.loads(line) for line in (source / "requests.jsonl").read_text().splitlines()]
        rows = events[2:-1]
        if ([r["case"] for r in events[:2]] != ["ready", "warmup"] or events[-1]["case"] != "complete"
                or [r["case"] for r in rows] != list(CASES) * 4 or len(parts) != len(rows)):
            raise ValueError(f"Incomplete run {name}")
        for r, part in zip(rows, parts):
            if r["cached"] or not r.get("passed", True):
                raise ValueError(r)
            if r["case"].startswith("code-") and r["case"] != f"code-{r['output']}":
                raise ValueError("Truncated code comparison")
            result.append(dict(run=name, cycle=r["cycle"], case=r["case"], prompt=r["prompt"],
                               output=r["output"], wall_ms=round(1000 * r["seconds"], 1),
                               ttft_ms=r["ttft_ms"], decode_tps=r["decode_tok_s"],
                               sha256=r.get("sha256", ""), **timings(part, name.startswith("graphs"))))
    if len(configurations) != 1:
        raise ValueError("Server, command or other settings changed between modes")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--verify-width", type=int, choices=range(1, 6),
                        help="Pin the DSpark verification width for a scheduling control")
    parser.add_argument("--model-dir", type=Path, default=bench.DEFAULT_DIR)
    parser.set_defaults(action="graphs", port=8081, minutes=0, chunk=2048)
    args = parser.parse_args()
    if not args.report_only:
        for run in RUNS:
            args.output = args.root / run
            settings = dict(DS41_N1X_ASYNC="1", DS41_N1X_READERS="4")
            if run.startswith("direct"):
                settings["DS41_NO_GRAPH"] = "1"
            bench.run(args, workload=probe, overrides=settings, trace=True, verify_width=args.verify_width)
    write_csv(args.root / "graphs.csv", summarize(args.root))
