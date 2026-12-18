"""Check target-verified retries against ordinary DSpark on the Windows N1X."""

import argparse
from functools import partial
import json
from pathlib import Path
import re

import hvq_benchmark as bench
from hvq_benchmark_report import gpu_samples, power_samples, trial_resources, write_csv
from hvq_pricing import PLAIN_SETTINGS
import hvq_session as session
from hvq_stream import PAYLOAD, PROMPT, TOOLS


ORDER = ("off-a", "on-a", "on-b", "off-b")


def workload(endpoint, record, *, changes=False):
    session.run(endpoint, bench.MODEL, record=record, token_hash=True)
    user = dict(role="user", content=PROMPT)

    def note(case, messages, expected):
        choice = session.exchange(endpoint, bench.MODEL, messages, case, tools=TOOLS,
                                  record=record, token_hash=True)
        msg = choice["message"]
        call, = msg["tool_calls"]
        fn = call["function"]
        if (choice["finish_reason"] != "tool_calls" or not call["id"] or
                fn["name"] != "save_note" or json.loads(fn["arguments"]) != {"text": expected}):
            raise ValueError(f"Incorrect {case} call {choice}")
        return msg

    previous = note("note", [user], PAYLOAD)
    retries = [("identical",), ("middle", ("item17", "item97")), ("late", ("item32", "item92"))]
    if changes:
        retries.extend([("early", ("item00", "item90")), ("quarter", ("item08", "item98")),
                        ("later", ("item26", "item96")), ("insert", ("item15", "item15 item95")),
                        ("delete", ("item23 item24", "item24")),
                        ("double", ("item20", "item90"), ("item31", "item91"))])
    for case, *edits in retries:
        expected = PAYLOAD
        instruction = "The note failed because of a temporary lock. Retry exactly the same save_note call now."
        if edits:
            for old, new in edits:
                expected = expected.replace(old, new)
            steps = " and ".join(f"replace {old} with {new}" for old, new in edits)
            instruction = (f"The note was not saved. Retry save_note with the same text except {steps}. "
                           "Preserve every other item and all spaces.")
        result = dict(role="tool", tool_call_id=previous["tool_calls"][0]["id"], content=instruction)
        note(case, [user, previous, result], expected)


def report(root, *, changes=False):
    rows = []
    reference = None
    for name in ORDER:
        path = root / name
        meta = json.loads((path / "meta.json").read_text())
        events = [json.loads(line) for line in (path / "requests.jsonl").read_text().splitlines()]
        if events[0]["case"] != "ready" or events[-1]["case"] != "complete":
            raise ValueError(f"Incomplete trial {name}")
        power_samples(path, meta, events[-1]["elapsed"])
        gpu = gpu_samples(path, meta["started"])
        settings = meta["settings"].copy()
        enabled = settings.pop("DS41_N1X_COPY_RETRY") == "1"
        data = events[1:-1]
        key = (meta["server_sha256"], settings, [[r[k] for k in
               ("case", "prompt", "cached", "output", "finish", "token_sha256")] for r in data])
        if reference is None:
            reference = key
        if reference != key or len(data) != (15 if changes else 9) or enabled != name.startswith("on"):
            raise ValueError(f"Different build, settings, cache or output in {name}")
        log = (path / "server.log").read_text(errors="replace")
        stats = re.findall(r"\[retry\] source=\d+ rounds=\d+ offered=(\d+) accepted=(\d+)", log)
        if not enabled:
            if stats:
                raise ValueError("Copying in control")
            stats = [(0, 0)] * len(data)
        for row, counts in zip(data, stats, strict=True):
            offered, accepted = map(int, counts)
            if enabled:
                if row["case"] in ("retry", "identical"):
                    valid = offered == accepted > 0
                elif row["case"] in ("middle", "late", "early", "quarter", "later", "insert", "delete", "double"):
                    valid = 0 < accepted < offered
                else:
                    valid = offered == accepted == 0
                if not valid:
                    raise ValueError(f"Unexpected copy activity in {name}: {row} {counts}")
            end = row["elapsed"]
            resources = trial_resources(path, meta, end - row["seconds"], end, samples=gpu)
            rows.append(dict(run=name, case=row["case"], prompt=row["prompt"], cached=row["cached"],
                             output=row["output"], finish=row["finish"], wall_s=row["seconds"],
                             ttft_ms=row["ttft_ms"], decode_ms=round(row["seconds"] * 1000 - row["ttft_ms"], 1),
                             offered=offered, accepted=accepted, **resources, token_sha256=row["token_sha256"]))
    write_csv(root / "retry.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--server", type=Path, default=bench.SERVER)
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--changes", action="store_true", help="also test shifts and multiple corrections")
    args = parser.parse_args()
    bench.SERVER = args.server.resolve()
    if not args.report_only:
        for name in ORDER:
            config = argparse.Namespace(output=args.root / name, model_dir=bench.DEFAULT_DIR, port=8081,
                                        action="retry", chunk=2048, minutes=0)
            settings = dict(PLAIN_SETTINGS, DS41_N1X_VERIFY_TRIAL="recover",
                            DS41_N1X_COPY_RETRY=str(int(name.startswith("on"))))
            bench.run(config, workload=partial(workload, changes=args.changes), overrides=settings,
                      track_power=True, gpu_interval_ms=100)
    report(args.root, changes=args.changes)
