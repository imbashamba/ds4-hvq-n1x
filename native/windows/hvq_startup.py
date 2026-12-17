"""Measure N1X startup through first useful token, with no KV reuse."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import hvq_benchmark as bench
import hvq_compare
from hvq_benchmark_report import write_csv
from hvq_prefill import expert_paths


SIZES = (8192, 24576)
PROMPTS = (8449, 24651)


def measure(args, path, options, prime):
    dump = path.resolve() / "logits.f32"

    def workload(endpoint, record):
        emit = bench.with_first_logits(record, dump)
        if prime:
            emit(case="prime", **bench.sample(endpoint, "Reply with just the number four.", 1))
        # Freeze the 1214 corpus calibration so a real request reaches the cold server first.
        for size in SIZES:
            n = int(size * round(8192 / 2512, 4))
            block = bench.CORPUS[262144:262144 + n]
            emit(case="sweep", target=size, **bench.sample(endpoint, block.decode(errors="replace"), 128))

    config = argparse.Namespace(action="first", output=path, port=args.port,
                                model_dir=args.model_dir, minutes=0, chunk=2048)
    bench.run(config, workload=workload, overrides=dict(options, DS41_GEN_LOGITS=str(dump)),
              trace=True, no_kv_reuse=True, track_power=True, gpu_interval_ms=100)


def verify_steps(section, event):
    """Reconstruct output groups from target positions, independently of server counters."""
    decisions = re.findall(r"\[dspark\] pos (\d+) k (\d+) val \S+ acc (\d+)", section)
    prices = re.findall(r"\[verify-trial\] pos=(\d+) rows=(\d+) graph=\d steady=\d draft_us=([\d.]+)", section)
    cursor = event["prompt"]
    end = cursor + event["output"]
    singles = 0
    unused_us = 0.0
    for decision, price in zip(decisions, prices, strict=True):
        pos, k, accepted = map(int, decision)
        if (int(price[0]) != pos or int(price[1]) != k + 1 or pos != cursor
                or pos + 1 >= end or accepted > k):
            raise ValueError(f"Invalid verification trace at position {pos}")
        cursor += 1 + accepted
        if k == 0:
            singles += 1
            unused_us += float(price[2])
    # A final main token may need no further draft. A matching suffix may
    # also extend past the client's output budget. Count only output groups.
    steps = len(decisions) + int(cursor < end)
    summary = re.search(r"DSpark: (\d+) rounds \(scheduler skipped (\d+)\)", section)
    if (event["finish"] != "length" or cursor < end - 1 or not steps
            or not summary or tuple(map(int, summary.groups())) != (len(decisions) - singles, singles)
            or abs(event["output"] / steps - event["tok_per_step"]) > 0.005001):
        raise ValueError(f"Inconsistent step counts for {event['prompt']} tokens")
    return dict(steps=steps, tok_per_step=event["tok_per_step"], single_rounds=singles,
                verify_rounds=len(decisions) - singles, unused_draft_ms=round(unused_us / 1000, 2),
                decode_s=round(event["seconds"] - event["ttft_ms"] / 1000, 4))


def compare(args):
    bench.SERVER = args.server.resolve()
    reference = None
    results = []
    for index, candidate in enumerate((False, True, True, False), 1):
        prime = candidate and args.mode == "primed"
        schedule = args.mode == "schedule"
        mode = ("discount" if candidate else "auto") if schedule else (args.mode if candidate else "direct")
        path = args.root / f"{index}-{mode}"
        depth = "2" if schedule or (candidate and not prime) else "1"
        options = dict(hvq_compare.OPTIONS, DS41_N1X_VQ_TRACE="1", DS4_N1X_DIRECT_WEIGHTS=depth)
        if schedule:
            options["DS41_N1X_VERIFY_TRIAL"] = mode
        if not args.report_only:
            measure(args, path, options, prime)
        config, rows = hvq_compare.checked(path, SIZES, options, action="first", prelude=("prime",) if prime else ())
        config[1].pop("DS4_N1X_DIRECT_WEIGHTS")
        if schedule:
            config[1].pop("DS41_N1X_VERIFY_TRIAL")
        events = [json.loads(s) for s in (path / "requests.jsonl").read_text().splitlines()]
        if prime and events[1]["sha256"] != hashlib.sha256(b"4").hexdigest():
            raise ValueError(f"Unexpected warmup answer in {path}")
        log = (path / "server.log").read_text(errors="replace")
        tiled = tuple(map(int, re.findall(r"\[vq-mma\] L(\d+) bits=\d+ alignment=0 register=0", log)))
        if "Windows weight reads: unbuffered" not in log or tiled not in ((1, 2), (2,)):
            raise ValueError(f"Unexpected loader or BF16 fallback in {path}")
        expert_paths(log, "1", fallback=tiled)
        keys = ("server_sha256", "prompt_sha256", "token_sha256", "logits_sha256", "text_sha256")
        signature = config, [[r[k] for k in keys] for r in rows]
        if reference is None:
            reference = signature
        if signature != reference:
            raise ValueError(f"Settings, server or output changed in {path}")
        sections = log.split("engram rows: open cached")[-2:]
        for row, event, count, section in zip(rows, events[-3:-1], PROMPTS, sections, strict=True):
            if row["prompt"] != count or row["output"] != 128:
                raise ValueError(f"Unexpected token count in {path}")
            if schedule:
                row.update(verify_steps(section, event))
            row.update(depth=depth, ready_s=events[0]["elapsed"], prime_s=events[1]["seconds"] if prime else 0,
                       tile_layers=" ".join(map(str, tiled)), end_s=event["elapsed"],
                       first_from_start_s=round(event["elapsed"] - event["seconds"] + event["ttft_ms"]/1000, 4))
        print(path.name, "ready", rows[0]["ready_s"], "first 8K token", rows[0]["first_from_start_s"],
              "both finished", rows[-1]["end_s"], flush=True)
        results.extend(rows)
    write_csv(args.root / "startup.csv", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("primed", "queued", "schedule"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--model-dir", type=Path, default=bench.DEFAULT_DIR)
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--server", type=Path, default=bench.SERVER)
    parser.add_argument("--report-only", action="store_true")
    compare(parser.parse_args())
