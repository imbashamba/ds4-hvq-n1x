"""Reproduce the Windows 1214 hVQ decode trial from the repository root."""

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

import psutil

REPORT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPORT.parents[2] / "native/windows"))
import hvq_serving as serving


def workload(endpoint, record):
    with (REPORT / "serving.csv").open() as f:
        fixtures = {int(r["seed"]): r["request_hash"] for r in csv.DictReader(f) if r["run"] == "serving"}

    def checked(**row):
        record(**row)
        battery = psutil.sensors_battery()
        if battery and not battery.power_plugged:
            raise RuntimeError("AC disconnected")
        if "passed" in row:
            if not row["passed"] or row["request_hash"] != fixtures[row["seed"]] or row["cached"]:
                raise ValueError(f"Unexpected result for seed {row['seed']}")

    serving.serving(endpoint, checked)
    prompts = (
        "Write the first 80 positive integers in order separated by commas. No other text.",
        "Write a detailed implementation guide for the LRU cache in Python with eviction and tests.",
    )
    for i, text in enumerate(prompts):
        data = serving.bench.sample(endpoint, text, 128, token_hash=True)
        checked(case=f"greedy{i}", **data)
        if data["output"] != 128:
            raise ValueError("Incomplete greedy continuation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for the eight trials")
    parser.add_argument("--server", type=Path, required=True, help="Rebuilt server with both experimental flags")
    parser.add_argument("--model-dir", type=Path, default=serving.bench.DEFAULT_DIR)
    args = parser.parse_args()
    serving.bench.SERVER = args.server.resolve()
    binary = serving.bench.SERVER.read_bytes()
    for flag in (b"DS41_N1X_Q4K_PIPE", b"DS41_N1X_FP8_PAIR"):
        if flag not in binary:
            parser.error(f"Missing {flag.decode()} in server binary")
    options = json.loads((REPORT / "windows-settings.json").read_text())
    options["DS41_N1X_GRAPH_IDLE_SEC"] = "60"
    params = argparse.Namespace(model_dir=args.model_dir, port=8081, action="serving", chunk=2048, minutes=0)
    order = [(0, None), (1, None), (1, 3), (1, 2)]
    first = None
    args.output.mkdir(parents=True)
    for tag, seq in (("f", order), ("r", order[::-1])):
        for enabled, width in seq:
            if psutil.virtual_memory().available < 12 * 2**30:
                raise RuntimeError("Need 12 GiB available at start")
            params.output = args.output / f"{tag}-{enabled}-{width or 'auto'}"
            settings = dict(options, DS41_N1X_Q4K_PIPE=str(enabled), DS41_N1X_FP8_PAIR=str(enabled))
            serving.bench.run(params, workload=workload, overrides=settings, track_power=True,
                              gpu_interval_ms=250, verify_width=width)
            with (params.output / "power.csv").open() as f:
                if any(not int(r["plugged"]) for r in csv.DictReader(f)):
                    raise RuntimeError("AC disconnected")
            rows = [json.loads(line) for line in (params.output / "requests.jsonl").read_text().splitlines()]
            greedy = [r["token_sha256"] for r in rows if r["case"].startswith("greedy")]
            if first is None:
                first = greedy
            if len(greedy) != 2 or greedy != first:
                raise ValueError("Greedy token mismatch")
            scored = [r for r in rows if r["case"] in ("math", "tool", "chat")]
            if len(scored) != 44:
                raise ValueError("Incomplete fixture")
            print(params.output, statistics.median(r["decode_tok_s"] for r in scored))


if __name__ == "__main__":
    main()
