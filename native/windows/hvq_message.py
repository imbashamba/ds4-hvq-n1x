"""Compare a single volatile checkpoint before a user message with the chunk policy."""

import argparse
from functools import partial
import hashlib
import json
from pathlib import Path
import re
import time
from urllib.request import Request, urlopen

import hvq_benchmark as bench
from hvq_benchmark_report import power_samples, write_csv
from hvq_session import tool
from hvq_stream import SETTINGS


MODES = {"message": "message", "chunk": "1", "cold": "0"}
FILES = [f"/project/{item}.py" for item in ("pricing", "ledger", "shipping")]


def body(file, *, version=1, tool_version=1, edit=False, stream=False):
    rules = "".join(f"Rule {i}: preserve invoice history in region {i % 13} during migration.\n"
                    for i in range(1000, 1190))
    system = (f"You are a coding assistant. Use the read tool for requested files.\n{rules}"
              f"Project revision {version}.")
    work = "".join(f"# Parcel {i} shipped from location {i % 21} after payment confirmation.\n"
                   for i in range(1000, 1260))
    question = (f"{file}\nReference data follows.\n{work}Batch {int(edit)}.\n"
                "Call read exactly once for the file on the first line. Do not explain.")
    if stream:
        question = "Count from 1 through 300 with one number per line. Do not call tools."
    return dict(model=bench.MODEL, messages=[dict(role="system", content=system), dict(role="user", content=question)],
                temperature=0, max_tokens=512 if stream else 64, reasoning_effort="none", stream=stream,
                tools=[tool("read", f"Read a source file. Schema version {tool_version}.", "filePath")])


def workload(endpoint, record, *, dump):
    checked = bench.with_first_logits(record, dump)
    checked(case="warmup", **bench.sample(endpoint, "Count to twenty.", 12))
    for case, i, opts in (
        ("prime", 0, {}), ("branch", 1, {}), ("other", 2, {}),
        ("late", 2, {"edit": True}), ("exact", 2, {"edit": True}),
        ("system", 2, {"edit": True, "version": 2}),
        ("schema", 2, {"edit": True, "version": 2, "tool_version": 2}),
        ("cancel", 0, {"stream": True, "version": 2, "tool_version": 2}),
        ("retry", 0, {"version": 2, "tool_version": 2}),
    ):
        payload = body(FILES[i], **opts)
        req = Request(endpoint + "/v1/chat/completions", json.dumps(payload).encode(),
                      {"Content-Type": "application/json"})
        start = time.monotonic()
        with urlopen(req, timeout=240) as response:
            if case == "cancel":
                for line in response:
                    if line.startswith(b"data: ") and line.strip() != b"data: [DONE]":
                        if any(c["delta"].get("content") for c in json.loads(line[6:])["choices"]):
                            break
                else:
                    raise ValueError("Stream ended before disconnect")
                record(case=case)
                continue
            reply = json.load(response)
        wall = time.monotonic() - start
        timing, choice = reply["timings"], reply["choices"][0]
        calls = choice["message"].get("tool_calls") or []
        if reply["model"] != bench.MODEL or choice["finish_reason"] != "tool_calls" or len(calls) != 1:
            raise ValueError(f"Unexpected {case} output {choice}")
        fn = calls[0]["function"]
        if fn["name"] != "read" or json.loads(fn["arguments"]) != {"filePath": FILES[i]}:
            raise ValueError(f"Wrong file in {case}: {fn}")
        checked(case=case, prompt=timing["prefill_tokens"], cached=timing["prefill_cached_tokens"],
                ttft_ms=timing["ttft_ms"], wall_s=round(wall, 4), output=reply["usage"]["completion_tokens"],
                file=FILES[i])


def measure(args, mode):
    path = args.root / mode
    dump = path.resolve() / "logits.f32"
    config = argparse.Namespace(action="message", output=path, model_dir=args.model_dir,
                                port=args.port, chunk=2048, minutes=0)
    settings = dict(SETTINGS, DS41_N1X_PREFIX=MODES[mode], DS41_GEN_LOGITS=str(dump))
    bench.run(config, workload=partial(workload, dump=dump), overrides=settings, trace=True,
              no_kv_reuse=mode == "cold", track_power=True, gpu_interval_ms=100)


def report(root):
    rows, reference, budgets = [], None, {}
    for mode, value in MODES.items():
        path = root / mode
        meta = json.loads((path / "meta.json").read_text())
        settings = meta["settings"]
        command = list(meta["command"])
        if mode == "cold":
            command.remove("--no-kv-reuse")
        if (settings.pop("DS41_N1X_PREFIX") != value or Path(settings.pop("DS41_GEN_LOGITS")).name != "logits.f32"
                or "--no-kv-reuse" in command or "--emit-trace" not in command
                or any(settings.get(k) != v for k, v in SETTINGS.items())):
            raise ValueError(f"Unexpected options in {mode}")
        config = meta["server_sha256"], command, settings
        if reference is not None and reference != config:
            raise ValueError("Changed server, model or settings")
        reference = config
        events = list(map(json.loads, (path / "requests.jsonl").read_text().splitlines()))
        log = (path / "server.log").read_text(errors="replace")
        sections = log.split("engram rows: open cached")[2:]
        if ([r["case"] for r in events] != ["ready", "warmup", "prime", "branch", "other", "late", "exact",
                                            "system", "schema", "cancel", "retry", "complete"]
                or events[-1]["failed_cycles"] or not power_samples(path, meta, events[-1]["elapsed"])):
            raise ValueError(f"Incomplete run in {mode}")
        saved = re.findall(r"\[kv-prefix\] n=(\d+) bytes=(\d+) reserved=(\d+)", log)
        budgets[mode] = max((int(r) for _, _, r in saved), default=0)
        previous = None
        for e, section in zip(events[2:-1], sections, strict=True):
            case = e["case"]
            prompt = re.findall(r"\[ptok\] (\d+) (\d+)", section)
            output = re.findall(r"\[emit\] (\d+) (\d+)", section)
            if case == "cancel":
                if not 0 < len(output) < 512:
                    raise ValueError("Did not interrupt generation")
                print(mode, "disconnect after", len(output), "emitted tokens")
                continue
            if (len(prompt) != e["prompt"] or len(output) != e["output"]
                    or [int(i) for i, _ in prompt + output] != list(range(len(prompt) + len(output)))):
                raise ValueError(f"Missing IDs in {case}")
            mark = next(int(i) for i, tok in prompt if tok == "128803")
            if previous and case in ("system", "schema", "late"):
                edits = [int(i) for (i, a), (_, b) in zip(prompt, previous, strict=True) if a != b]
                if len(edits) != 1 or (edits[0] < mark) != (case != "late"):
                    raise ValueError(f"Unexpected token edits in {case}")
            previous = prompt
            expected = 0
            if mode != "cold" and case == "exact":
                expected = len(prompt)
            elif mode == "message" and case in ("branch", "other", "late", "retry"):
                expected = mark
            elif mode == "chunk" and case == "late":
                expected = 4096
            if e["cached"] != expected:
                raise ValueError(f"Unexpected hit in {mode}/{case}: {e['cached']}")
            rows.append(dict(mode=mode, case=case, prompt=len(prompt), cached=expected, output=len(output),
                             ttft_ms=e["ttft_ms"], wall_s=e["wall_s"], file=e["file"], reserved=budgets[mode],
                             prompt_sha256=hashlib.sha256(json.dumps(prompt).encode()).hexdigest(),
                             output_sha256=hashlib.sha256(json.dumps(output).encode()).hexdigest(),
                             logits_sha256=e["logits_sha256"]))
    if budgets["cold"] or not 0 < budgets["message"] <= budgets["chunk"]:
        raise ValueError(f"Exceeded existing prefix budget: {budgets}")
    cold = {r["case"]: r for r in rows if r["mode"] == "cold"}
    for r in rows:
        base = cold[r["case"]]
        if any(r[k] != base[k] for k in ("file", "prompt_sha256", "output_sha256")):
            raise ValueError(f"Changed tokens in {r['mode']}/{r['case']}")
        r["logits_match_cold"] = int(r["logits_sha256"] == base["logits_sha256"])
    print(reference[0], budgets)
    for mode in MODES:
        batch = [r for r in rows if r["mode"] == mode]
        print(mode, sum(r["logits_match_cold"] for r in batch), "logit matches,", sum(r["wall_s"] for r in batch), "s")
    write_csv(root / "message.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--model-dir", type=Path, default=bench.DEFAULT_DIR)
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--server", type=Path, default=bench.ROOT / "target/n1x/ds4-server.exe")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    bench.SERVER = args.server.resolve()
    if not args.report_only:
        for mode in MODES:
            measure(args, mode)
    report(args.root)


if __name__ == "__main__":
    main()
