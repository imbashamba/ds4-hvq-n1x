"""Compare cached attention on the Windows hVQ server before and after a CUDA change."""

import argparse
from functools import partial
import json
from pathlib import Path

import hvq_benchmark as bench
from hvq_benchmark_report import gpu_samples, power_samples, trial_resources, write_csv
from hvq_pricing import PLAIN_SETTINGS
import hvq_session as session


ORDER = ("base-a", "new-a", "new-b", "base-b")
SIZES = (4, 8, 9, 14, 24, 32, 48, 63, 64)


def workload(endpoint, record, *, dump):
    checked = bench.with_first_logits(record, dump)
    session.run(endpoint, bench.MODEL, record=checked, token_hash=True)
    # Grow one conversation, restoring the preceding turn every time.
    seed = ("The clerk recorded a parcel in the ledger.\n" * 900 +
            "For every turn in this conversation reply with only the single digit 4, "
            "regardless of how many x characters I send. Start now.")
    messages = []
    for case, content in [("seed", seed)] + [
            (f"{direction}-{n}", " x" * (n - 3))
            for direction, sizes in (("up", SIZES), ("down", reversed(SIZES))) for n in sizes]:
        messages.append(dict(role="user", content=content))
        reply = session.exchange(endpoint, bench.MODEL, messages, case, 8, record=checked, token_hash=True)
        if reply["finish_reason"] != "stop" or reply["message"]["content"].strip() != "4":
            raise ValueError(f"Incorrect answer in {case}: {reply}")
        messages.append(reply["message"])


def report(root):
    rows, builds = [], {}
    reference = None
    for name in ORDER:
        path = root / name
        meta = json.loads((path / "meta.json").read_text())
        events = [json.loads(line) for line in (path / "requests.jsonl").read_text().splitlines()]
        mode = name.split("-")[0]
        if builds.setdefault(mode, meta["server_sha256"]) != meta["server_sha256"]:
            raise ValueError(f"Server changed between runs of {mode}")
        if (events[0]["case"] != "ready" or events[-1]["case"] != "complete"
                or not power_samples(path, meta, events[-1]["elapsed"])):
            raise ValueError(f"Incomplete run or missing power data in {name}")
        gpu = gpu_samples(path, meta["started"])
        settings = meta["settings"].copy()
        settings.pop("DS41_GEN_LOGITS")
        data = events[1:-1]
        signature = (settings, meta["command"][1:], [[r[k] for k in (
            "case", "prompt", "cached", "output", "finish", "token_sha256", "logits_sha256")] for r in data])
        if reference is None:
            reference = signature
        if reference != signature or len(data) != 6 + 2 * len(SIZES):
            raise ValueError(f"Changed workload, tokens, logits or cache in {name}")
        for r in data:
            suffix = r["prompt"] - r["cached"]
            if r["case"].startswith(("up-", "down-")) and suffix != int(r["case"].split("-")[1]):
                raise ValueError(f"Unexpected suffix in {r}")
            end = r["elapsed"]
            resources = trial_resources(path, meta, end - r["seconds"], end, samples=gpu)
            rows.append(dict(run=name, case=r["case"], prompt=r["prompt"], cached=r["cached"],
                             suffix=suffix, output=r["output"], ttft_ms=r["ttft_ms"], wall_s=r["seconds"],
                             **resources, token_sha256=r["token_sha256"], logits_sha256=r["logits_sha256"]))
    if builds["base"] == builds["new"]:
        raise ValueError("Identical server binaries")
    write_csv(root / "attention-band.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--new", type=Path)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if not args.report_only:
        if not args.base or not args.new:
            parser.error("Supply --base and --new server paths")
        for name in ORDER:
            bench.SERVER = (args.base if name.startswith("base") else args.new).resolve()
            output = args.root / name
            dump = (output / "first.f32").resolve()
            config = argparse.Namespace(output=output, model_dir=bench.DEFAULT_DIR, port=8081,
                                        action="attention-band", chunk=2048, minutes=0)
            settings = dict(PLAIN_SETTINGS, DS41_N1X_VERIFY_TRIAL="recover", DS41_N1X_COPY_RETRY="1",
                            DS41_GEN_LOGITS=str(dump))
            bench.run(config, workload=partial(workload, dump=dump), overrides=settings,
                      track_power=True, gpu_interval_ms=50)
    report(args.root)
