"""Compare Windows automatic verification policies with the decode trial's HTTP workload."""

import argparse
import csv
import json
import runpy
import statistics
from pathlib import Path

REPORT = Path(__file__).resolve().parent
trial = runpy.run_path(str(REPORT / "decode-serving.py"))
bench = trial["serving"].bench


def run(args):
    bench.SERVER = args.server.resolve()
    if b"DS41_N1X_ADAPTIVE" not in bench.SERVER.read_bytes():
        raise RuntimeError("Rebuild the server with adaptive verification")
    settings = json.loads((REPORT / "windows-settings.json").read_text())
    settings.update(DS41_N1X_GRAPH_IDLE_SEC="60", DS41_N1X_Q4K_PIPE="1", DS41_N1X_FP8_PAIR="1")
    reference = None
    for tag in args.order:
        params = argparse.Namespace(model_dir=args.model_dir, port=8081, action="serving",
                                    chunk=2048, minutes=0, output=args.output / tag)
        settings["DS41_N1X_ADAPTIVE"] = "1" if tag.startswith("new") else "0"
        bench.run(params, workload=trial["workload"], overrides=settings,
                  track_power=True, gpu_interval_ms=250)
        with (params.output / "power.csv").open() as power:
            if any(not int(row["plugged"]) for row in csv.DictReader(power)):
                raise RuntimeError("AC disconnected")
        log = (params.output / "server.log").read_text(errors="replace")
        if log.count("[v41] adaptive widths") != (44 if tag.startswith("new") else 0):
            raise RuntimeError("Unexpected number of adaptive requests")
        rows = [json.loads(line) for line in (params.output / "requests.jsonl").read_text().splitlines()]
        greedy = [r["token_sha256"] for r in rows if r["case"].startswith("greedy")]
        if reference is None:
            reference = greedy
        scored = [r for r in rows if r["case"] in ("math", "tool", "chat")]
        if len(greedy) != 2 or greedy != reference or len(scored) != 44:
            raise ValueError("Greedy mismatch or incomplete fixture")
        print(tag, statistics.median(r["decode_tok_s"] for r in scored), sum(r["seconds"] for r in scored))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--server", type=Path, default=bench.SERVER)
    parser.add_argument("--model-dir", type=Path, default=bench.DEFAULT_DIR)
    parser.add_argument("--order", nargs="+", choices=["old-a", "new-a", "new-b", "old-b"],
                        default=["old-a", "new-a", "new-b", "old-b"])
    run(parser.parse_args())
