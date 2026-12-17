"""Compare two Windows 1214 hVQ builds on the same uncached sweep prompts."""

import argparse
import hashlib
import json
from pathlib import Path
import re

import hvq_benchmark as bench
from hvq_benchmark_report import gpu_samples, power_samples, trial_resources, write_csv
from hvq_stream import SETTINGS


ORDER = ("base", "trial", "trial", "base")
SIZES = (8192, 32768, 65536)
OPTIONS = dict(SETTINGS, DS41_N1X_VQ_GROUPS="1")


def measure(path, server, args, sizes, options):
    bench.SERVER = server.resolve()
    dump = path.resolve() / "logits.f32"

    def workload(endpoint, record):
        bench.sweep(endpoint, bench.with_first_logits(record, dump), sizes)

    config = argparse.Namespace(output=path, model_dir=args.model_dir, port=args.port,
                                action="compare", minutes=0, chunk=2048)
    bench.run(config, workload=workload, overrides=dict(options, DS41_GEN_LOGITS=str(dump)),
              trace=True, no_kv_reuse=True, track_power=True, gpu_interval_ms=100)


def checked(path, sizes=SIZES, options=OPTIONS, *, action="compare", prelude=("calibration",)):
    meta = json.loads((path / "meta.json").read_text())
    events = [json.loads(line) for line in (path / "requests.jsonl").read_text().splitlines()]
    log = (path / "server.log").read_text(errors="replace")
    settings = meta["settings"].copy()
    command = meta["command"]
    if (meta["action"] != action or "--no-kv-reuse" not in command or "--emit-trace" not in command
            or "--dspark-verify" in command or settings["DS4_DS41_VQ_FP8"] != "0"
            or settings["DS41_N1X_CHUNK"] != "2048" or any(settings[k] != v for k, v in options.items())
            or Path(settings.pop("DS41_GEN_LOGITS")).name != "logits.f32"
            or [e["case"] for e in events] != ["ready", *prelude, *["sweep"] * len(sizes), "complete"]
            or events[-1]["failed_cycles"] or "capture failed" in log
            or not power_samples(path, meta, events[-1]["elapsed"])):
        raise ValueError(f"Invalid configuration, run or telemetry in {path}")
    samples = gpu_samples(path, meta["started"])
    results = []
    start = 1 + len(prelude)
    for target, event, section in zip(sizes, events[start:-1], log.split("engram rows: open cached")[start:], strict=True):
        ids = re.findall(r"\[ptok\] (\d+) (\d+)", section)
        tokens = re.findall(r"\[emit\] (\d+) (\d+)", section)
        if (event["target"] != target or event["cached"] or len(ids) != event["prompt"]
                or not tokens or len(tokens) != event["output"] + int(event["finish"] == "stop" and tokens[-1][1] == "1")
                or [int(pos) for pos, _ in tokens] != list(range(len(ids), len(ids) + len(tokens)))
                or not re.fullmatch("[0-9a-f]{64}", event["logits_sha256"])):
            raise ValueError(f"Invalid trace in {path} at {target}")
        end = event["elapsed"]
        resources = trial_resources(path, meta, end - event["seconds"], end, samples=samples)
        results.append(dict(run=path.name, target=target, prompt=len(ids), output=event["output"],
                            wall_s=event["seconds"], ttft_ms=event["ttft_ms"],
                            prefill_tps=event["prefill_tok_s"], decode_tps=event["decode_tok_s"],
                            **resources, server_sha256=meta["server_sha256"],
                            prompt_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                            token_sha256=hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
                            logits_sha256=event["logits_sha256"], text_sha256=event["sha256"]))
    return (meta["corpus_sha256"], settings, command[1:]), results


def compare(args, *, sizes=SIZES, options=OPTIONS):
    reference, binaries, rows = {}, {}, []
    for i, label in enumerate(ORDER, 1):
        path = args.root / f"{i}-{label}"
        if not args.report_only:
            measure(path, getattr(args, label), args, sizes, options)
        config, batch = checked(path, sizes, options)
        for row in batch:
            if binaries.setdefault(label, row["server_sha256"]) != row["server_sha256"]:
                raise ValueError(f"Binary changed between {label} passes")
            keys = ("prompt_sha256", "token_sha256", "logits_sha256", "text_sha256", "output")
            values = (config, *(row[k] for k in keys))
            if reference.setdefault(row["target"], values) != values:
                raise ValueError(f"Configuration or output mismatch in {path} at {row['target']}")
        rows.extend(batch)
        print(path.name, "wall seconds", round(sum(r["wall_s"] for r in batch), 3), flush=True)
    write_csv(args.root / "compare.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--base", type=Path, default=bench.SERVER)
    parser.add_argument("--trial", type=Path)
    parser.add_argument("--model-dir", type=Path, default=bench.DEFAULT_DIR)
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if not args.report_only and (not args.trial or not args.trial.is_file() or not args.base.is_file()):
        parser.error("Provide both builds or use --report-only")
    compare(args)
