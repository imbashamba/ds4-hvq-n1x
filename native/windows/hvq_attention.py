"""Compare bounded attention storage with fresh allocations on the same hVQ server."""
import argparse
import csv
import json
from pathlib import Path
import re
from statistics import median

import hvq_prefill as prefill


def run(args):
    prefill.bench.SERVER = args.server.resolve()
    reference = None
    all_rows = []
    for name in ("fresh-a", "reuse-a", "reuse-b", "fresh-b", "reserve"):
        path = args.root / name
        enabled = name.startswith("reuse")
        overrides = dict(DS41_N1X_ATTN_REUSE=str(int(enabled or name == "reserve")), DS41_N1X_VQ_GROUPS="1")
        if name == "reserve":
            overrides["DS41_N1X_GRAPH_RESERVE_MB"] = "32768"
        if not args.report_only:
            prefill.run_trial(args, name, path, overrides=overrides, idle=7)
        signature, rows = prefill.read_run(path, args.trial, [])
        settings = signature[3]
        if any(settings.pop(k, None) != v for k, v in overrides.items()):
            raise ValueError(f"Wrong settings in {name}")
        states = [(r["state_rows"], r["state_bytes"], r["cached"], r["peak_mib"]) for r in rows]
        if reference is None:
            reference = signature, states
        if (signature, states) != reference:
            raise ValueError(f"Server, input, output, logits or state changed in {name}")
        log = (path / "server.log").read_text(errors="replace")
        parts = log.split("engram rows: open cached")[1:]
        events = [json.loads(line) for line in (path / "requests.jsonl").read_text().splitlines()]
        last = events[-2]["elapsed"]
        if events[-1]["elapsed"] - last < 6.5:
            raise ValueError("Missing idle period")
        with (path / "host.csv").open() as f:
            samples = [(float(r["elapsed"]) - last, int(r["private"]) / 2**20) for r in csv.DictReader(f)]
        parked = False
        hits = 0
        for r, part in zip(rows, parts, strict=True):
            r["server_sha256"] = signature[0]
            actual = re.findall(r"\[v41-attn\] (\w+)", part)
            expected = []
            if enabled and r["state_rows"] == 2048:
                if parked:
                    expected.append("reused")
                    hits += 1
                expected.append("parked")
                parked = True
            elif name == "reserve" and r["state_rows"] == 2048:
                expected.append("below")
            elif parked and args.release_on_suffix:
                expected.append("released")
                parked = False
            if parked and r is rows[-1]:
                expected.append("released")
                if part.rfind("[v41-attn] released") < part.rfind("[v41-release] feed_us="):
                    raise ValueError(f"Missing idle eviction in {name}")
            if actual != expected:
                raise ValueError(f"Unexpected lifecycle in {name} request {r['request']}: {actual} vs {expected}")
            r["attention"] = " ".join(actual)
        for before, after, key in ((2, 4, "idle_early_mib"), (5.8, 6.8, "idle_late_mib")):
            rows[-1][key] = round(median(m for t, m in samples if before < t < after), 2)
        all_rows.extend(rows)
        print(name, hits, "hits, append time", round(sum(r["seconds"] for r in rows[5:]), 3), flush=True)
    fields = ("run request case prompt cached output state_rows state_bytes ctx peak_mib available_mib free_gib "
              "attention alloc_ms attn_free_us teardown_us prefill_ms ttft_ms seconds early_mhz late_mhz "
              "idle_early_mib idle_late_mib prompt_sha256 token_sha256 logits_sha256 server_sha256").split()
    prefill.write_csv(args.root / "attention.csv", [{k: r.get(k) for k in fields} for r in all_rows])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--model-dir", type=Path, default=prefill.bench.DEFAULT_DIR)
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--server", type=Path, default=prefill.bench.SERVER)
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--release-on-suffix", action="store_true", help="Read the early prototype traces")
    parser.set_defaults(trial="release-cost", chunk=2048, gpu_interval_ms=100)
    run(parser.parse_args())
