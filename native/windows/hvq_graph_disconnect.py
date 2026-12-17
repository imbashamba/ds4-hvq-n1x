"""Probe idle memory and graph reuse after a disconnect during prefill or decode."""

import argparse
import csv
from functools import partial
import hashlib
import json
from pathlib import Path
import re
from statistics import median
import time
from urllib.request import Request, urlopen

import hvq_benchmark as bench
from hvq_benchmark_report import gpu_samples, power_samples, write_csv
import hvq_serving


COUNT = "Write all integers from 1 through 500 in ascending order, one number per line, with no introduction."
CHECK = ("Write a Python function named solve that returns the input plus 17. "
         "Include four assert-based examples. Output only the code.")
LIMIT = 192
CUTS = (12, 40, 80)
RETENTION = {
    "park": {},
    "expire": {"DS41_N1X_GRAPH_IDLE_SEC": "4"},
    "reserve": {"DS41_N1X_GRAPH_RESERVE_MB": "131072"},
    "off": {"DS41_N1X_GRAPH_REUSE": "0"},
    "no-kv": {},
    "long": {"DS41_N1X_GRAPH_IDLE_SEC": "60"},
}


def retention_options(mode, path):
    settings = dict(DS41_N1X_ASYNC="1", DS41_N1X_READERS="4", DS41_N1X_GRAPH_REUSE="1",
                    DS41_N1X_PREFETCH="1", DS41_N1X_SUFFIX="1", DS41_N1X_VQ_STAGE="1",
                    DS41_N1X_FLAT_MMA="1", DS41_N1X_PACK_MMA="1", DS41_N1X_PACK_Q="1",
                    DS41_GEN_LOGITS=str(path.resolve() / "logits.f32"))
    settings.update(RETENTION[mode])
    return settings


def retention_probe(endpoint, record, *, path):
    checked = bench.with_first_logits(record, path / "logits.f32")
    other = CHECK.replace("plus 17", "plus 91")

    def send(case, user, prompt):
        checked(case=case, user=user, **bench.sample(endpoint, prompt, 96, user=user))

    send("first", "alpha", CHECK)
    send("different", "beta", other)
    # Check the log before making another request so a lazy checkout
    # eviction cannot accidentally pass as an idle release.
    if path.name == "long":
        time.sleep(50)
        if "released idle verification workspace" in (path / "server.log").read_text(errors="replace"):
            raise ValueError("Workspace released before the one-minute deadline")
        time.sleep(70)
    else:
        time.sleep(9)
    log = (path / "server.log").read_text(errors="replace")
    record(case="idle", releases=log.count("released idle verification workspace"))
    send("identical", "alpha", other)
    send("return", "beta", CHECK)
    hvq_serving.ask(endpoint, checked, "recall", hvq_serving.ledger(), "72519", limit=16)
    send("after", "alpha", CHECK)


def measure_retention(args, modes=RETENTION):
    root = args.output
    for mode in modes:
        args.output = root / mode
        args.action, args.minutes, args.chunk = "retention", 0, 2048
        bench.run(args, workload=partial(retention_probe, path=args.output), trace=True,
                  overrides=retention_options(mode, args.output), track_power=True, no_kv_reuse=mode == "no-kv")
    args.output = root


def idle_memory(host, gpu, start, seconds):
    stop = start + seconds
    private = [int(r["private"]) for r in host if start <= float(r["elapsed"]) < stop]
    usage = [m for t, m, *_ in gpu if start <= t < stop]
    if len(private) < 3 * seconds or len(usage) < seconds - 1:
        raise ValueError("Incomplete idle telemetry")
    return round(median(private) / 2**20, 1), median(usage)


def retention_rows(path):
    mode = path.name
    meta = json.loads((path / "meta.json").read_text())
    settings = meta["settings"].copy()
    command = meta["command"].copy()
    if mode == "no-kv" and command.pop() != "--no-kv-reuse":
        raise ValueError(f"Missing KV opt-out in {path}")
    expected = retention_options(mode, path)
    # A saved trace may have moved since the logits were hashed.
    if (Path(settings.pop("DS41_GEN_LOGITS")).name != Path(expected.pop("DS41_GEN_LOGITS")).name
            or any(settings.pop(k, None) != v for k, v in expected.items())
            or "--no-kv-reuse" in command or settings["DS4_DS41_VQ_FP8"] != "0"
            or settings["DS41_N1X_CHUNK"] != "2048" or meta["action"] != "retention"):
        raise ValueError(f"Incorrect configuration in {path}")
    events = [json.loads(line) for line in (path / "requests.jsonl").read_text().splitlines()]
    log = (path / "server.log").read_text(errors="replace")
    parts = log.split("engram rows: open cached")[1:]
    cases = ["ready", "first", "different", "idle", "identical", "return", "recall", "after", "complete"]
    expires = "DS41_N1X_GRAPH_IDLE_SEC" in RETENTION[mode]
    pause = 120 if mode == "long" else 9
    if ([e["case"] for e in events] != cases or events[-1]["failed_cycles"]
            or len(parts) != 6 or "capture failed" in log
            or "parallel Engram batch unavailable" in log or events[3]["releases"] != int(expires)
            or events[3]["elapsed"] - events[2]["elapsed"] < pause):
        raise ValueError(f"Missing requests or incorrect idle release in {path}")
    ac = power_samples(path, meta, events[-1]["elapsed"])
    if not ac:
        raise ValueError(f"Missing power samples in {path}")
    gpu = gpu_samples(path, meta["started"])
    with (path / "host.csv").open() as f:
        host = list(csv.DictReader(f))
    rows, signatures = [], []
    for i, (event, part) in enumerate(zip(events[1:3] + events[4:-1], parts)):
        parked = mode not in ("off", "reserve") and i != 4
        restored = parked and i in (1, 2, 3) and not (expires and i == 2)
        release = expires and i == 1
        prompt = re.findall(r"\[ptok\] \d+ (\d+)", part)
        tokens = re.findall(r"\[emit\] \d+ (\d+)", part)
        if (part.count("(parked)") != int(parked)
                or part.count("restored verification workspace") != int(restored)
                or part.count("released idle verification workspace (timeout)") != int(release)
                or ("discarded verification workspace below" in part) != (mode == "reserve" and i != 4)
                or event.get("user") != ["alpha", "beta", "alpha", "beta", None, "alpha"][i]
                or event["cached"] != (29 if i == 2 and mode != "no-kv" else 0)
                or len(prompt) != event["prompt"] or len(prompt) != (24027 if i == 4 else 29)
                # The native trace includes the hVQ stop token, HTTP usage excludes it.
                or event["finish"] != "stop" or not 0 < event["output"] == len(tokens) - 1
                or tokens[-1] != "1"
                or not re.fullmatch("[0-9a-f]{64}", event["logits_sha256"])
                or (i == 4 and (not event["passed"] or event["answer"] != "72519"))):
            raise ValueError(f"Unexpected reuse, output or trace in {path}, {event['case']}")
        hashes = dict(prompt_sha256=hashlib.sha256(json.dumps(prompt).encode()).hexdigest(),
                      token_sha256=hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
                      logits_sha256=event["logits_sha256"],
                      content_sha256=event.get("sha256") or event["response_hash"])
        signatures.append(hashes)
        row = dict(mode=mode, case=event["case"], user=event.get("user"), prompt=len(prompt),
                   cached=event["cached"], output=event["output"], parked=int(parked),
                   restored=int(restored), expired=int(release), seconds=event["seconds"],
                   ttft_ms=event["ttft_ms"], ac_samples=ac, idle_s=pause if i == 1 else None, **hashes)
        windows = ((45, 55), (100, 110)) if mode == "long" else ((1, 3), (6, 8))
        for label, (lo, hi) in zip(("before", "after"), windows):
            values = idle_memory(host, gpu, event["elapsed"] + lo, hi - lo) if i == 1 else (None, None)
            row[label + "_private_mib"], row[label + "_gpu_mib"] = values
        rows.append(row)
    if (signatures[0] != signatures[3] or signatures[0] != signatures[5] or signatures[1] != signatures[2]
            or signatures[0]["token_sha256"] == signatures[1]["token_sha256"]):
        raise ValueError(f"Unexpected response across clients in {path}")
    return (meta["server_sha256"], command, settings, signatures), rows


def retention_report(root):
    rows, reference = [], None
    for mode in RETENTION:
        signature, results = retention_rows(root / mode)
        if reference is not None and reference != signature:
            raise ValueError(f"Configuration, tokens or logits changed in {mode}")
        reference = signature
        rows.extend(results)
    write_csv(root / "retention.csv", rows)


def stream(endpoint, text, limit):
    body = dict(model=bench.MODEL, messages=[dict(role="user", content=text)],
                max_tokens=limit, temperature=0, reasoning_effort="none", stream=True)
    request = Request(endpoint + "/v1/chat/completions", json.dumps(body).encode(),
                      {"Content-Type": "application/json"})
    return urlopen(request, timeout=120)


def interrupt(endpoint, cut):
    with stream(endpoint, COUNT, LIMIT) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                break
            for choice in json.loads(payload)["choices"]:
                if choice.get("delta", {}).get("content"):
                    cut -= 1
                    if cut == 0:
                        return  # close the socket without draining the stream
    raise ValueError("Generation ended before the requested disconnect")


def probe(endpoint, record):
    record(case="reference", **bench.sample(endpoint, COUNT, LIMIT))
    record(case="check", **bench.sample(endpoint, CHECK, 96))
    for cut in CUTS:
        interrupt(endpoint, cut)
        record(case="disconnect", cut=cut)
        record(case="check", **bench.sample(endpoint, CHECK, 96))


def idle_probe(endpoint, record):
    # Use an ineligible prompt between eligible ones to force a release.
    large = CHECK + " a" * 36
    for case, prompt in (("before", large), ("first", CHECK), ("evict", large), ("second", CHECK)):
        record(case=case, **bench.sample(endpoint, prompt, 96))
        time.sleep(7)
    with stream(endpoint, hvq_serving.ledger(), 16) as response:
        for line in response:
            if line.startswith(b": prefill"):
                break
            if line.startswith(b"data:") and b'"content":' in line:
                raise ValueError("Reached decode before prefill heartbeat")
        else:
            raise ValueError("No prefill heartbeat")
    record(case="abort")
    record(case="after", **bench.sample(endpoint, CHECK, 96))


def idle_report(path, enabled):
    meta = json.loads((path / "meta.json").read_text())
    events = [json.loads(line) for line in (path / "requests.jsonl").read_text().splitlines()]
    parts = (path / "server.log").read_text(errors="replace").split("engram rows: open cached")[1:]
    if ([r["case"] for r in events] != ["ready", "before", "first", "evict", "second", "abort", "after", "complete"]
            or len(parts) != 6 or meta["settings"]["DS41_N1X_GRAPH_REUSE"] != str(enabled)):
        raise ValueError(f"Incomplete idle test in {path}")
    power_samples(path, meta, events[-1]["elapsed"])
    abort = re.search(r"prefill aborted by the caller at (\d+)/24027", parts[4])
    if not abort or not 0 < int(abort[1]) < 24027 or "[emit]" in parts[4]:
        raise ValueError("Expected cancellation before completing the prompt")
    gpu = gpu_samples(path, meta["started"])
    with (path / "host.csv").open() as f:
        host = list(csv.DictReader(f))
    rows = []
    for i, (r, part) in enumerate(zip(events[1:-1], parts)):
        parked = "(parked)" in part
        if parked != (enabled and i in (1, 3, 5)) or "restored verification workspace" in part:
            raise ValueError(f"Unexpected retention or restore after {r['case']}")
        if i == 4:
            continue
        tokens = re.findall(r"\[emit\] \d+ (\d+)", part)
        if r["cached"] != (29 if i == 5 else 0) or r["prompt"] != (65 if i in (0, 2) else 29) or len(tokens) < r["output"]:
            raise ValueError(f"Unexpected prompt, cache hit or missing output in {r['case']}")
        row = dict(enabled=enabled, case=r["case"], prompt=r["prompt"], cached=r["cached"], parked=int(parked),
                   abort_at=int(abort[1]) if i == 5 else None, private_mib=None, gpu_mib=None,
                   token_sha256=hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
                   content_sha256=r["sha256"])
        if i < 4:
            row["private_mib"], row["gpu_mib"] = idle_memory(host, gpu, r["elapsed"] + 1, 5)
        rows.append(row)
    return rows


def report(path, mode="prototype"):
    meta = json.loads((path / "meta.json").read_text())
    settings = meta["settings"]
    reserve = mode == "reserve"
    if (settings.get("DS41_N1X_GRAPH_REUSE") != "1"
            or settings.get("DS41_N1X_GRAPH_RESERVE_MB") != ("131072" if reserve else None)):
        raise ValueError("Wrong graph settings")
    events = [json.loads(line) for line in (path / "requests.jsonl").read_text().splitlines()]
    if "power_available" in meta:
        power_samples(path, meta, events[-1]["elapsed"])
    log = (path / "server.log").read_text(errors="replace")
    parts = log.split("engram rows: open cached")[1:]
    rows = events[1:-1]
    expected = ["reference", "check"] + ["disconnect", "check"] * len(CUTS)
    if ([r["case"] for r in rows] != expected or len(parts) != len(rows)
            or tuple(r.get("cut") for r in rows[2::2]) != CUTS
            or events[0]["case"] != "ready" or events[-1]["case"] != "complete"
            or "capture failed" in log or "parallel Engram batch unavailable" in log):
        raise ValueError("Incomplete disconnect trial")
    # Every interrupted stream follows a completed check. Only the original
    # prototype should allow its *own* workspace to reach the next check.
    restored = False
    for i, (row, part) in enumerate(zip(rows, parts)):
        eligible = mode == "prototype" or row["case"] != "disconnect"
        parked = eligible and not reserve
        discarded = eligible and reserve
        if (("(parked)" in part) != parked
                or ("restored verification workspace" in part) != restored
                or ("discarded verification workspace below" in part) != discarded):
            raise ValueError(f"Unexpected workspace lifetime in {path}, request {i + 1}")
        restored = parked
    traces = [re.findall(r"\[emit\] (\d+) (\d+)", part) for part in parts]
    if len(traces[0]) != LIMIT or rows[0]["output"] != LIMIT or not traces[1]:
        raise ValueError("Missing full-length reference")
    result = []
    for i in range(0, len(rows), 2):
        if i and (not 0 < len(traces[i]) < LIMIT or traces[i] != traces[0][:len(traces[i])]):
            raise ValueError(f"Stream {i // 2} did not stop early with the expected prefix")
        check = rows[i + 1]
        if (check["cached"] or check["sha256"] != rows[1]["sha256"] or traces[i + 1] != traces[1]
                or not 0 < check["output"] <= len(traces[i + 1])):
            raise ValueError(f"Unexpected cache hit or changed response after stream {i // 2}")
        result.append(dict(cut=rows[i].get("cut", 0), emitted=len(traces[i]),
                           parked=int("(parked)" in parts[i]),
                           restored=int("restored verification workspace" in parts[i + 1]),
                           prompt=check["prompt"], cached=check["cached"], output=check["output"],
                           token_sha256=hashlib.sha256(json.dumps(traces[i + 1]).encode()).hexdigest(),
                           content_sha256=check["sha256"]))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model-dir", type=Path, default=bench.DEFAULT_DIR)
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--mode", choices=("prototype", "guarded", "reserve", "idle", "retention"), default="prototype")
    parser.add_argument("--server", type=Path, help="Override the test executable for this mode")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.mode == "retention":
        if args.server:
            bench.SERVER = args.server.resolve()
        if not args.report_only:
            measure_retention(args)
        retention_report(args.output)
        raise SystemExit(0)
    idle = args.mode == "idle"
    server = {"prototype": "hv-replay.exe", "idle": "hv-slot.exe"}.get(args.mode, "hv-guard.exe")
    bench.SERVER = args.server.resolve() if args.server else bench.ROOT / "target/n1x" / server
    name = "idle" if idle else "disconnect"
    root = args.output
    rows = []
    for enabled in ((0, 1) if idle else (1,)):
        args.output = root / str(enabled) if idle else root
        if not args.report_only:
            args.action, args.minutes, args.chunk = name, 0, 1024
            settings = dict(DS41_N1X_ASYNC="1", DS41_N1X_READERS="4", DS41_N1X_GRAPH_REUSE=str(enabled))
            if args.mode == "reserve":
                # Exercise the low-memory path without consuming the machine's RAM.
                settings["DS41_N1X_GRAPH_RESERVE_MB"] = "131072"
            bench.run(args, workload=idle_probe if idle else probe, trace=True, overrides=settings, track_power=True)
        rows.extend(idle_report(args.output, enabled) if idle else report(args.output, args.mode))
    if idle and len({(row["token_sha256"], row["content_sha256"]) for row in rows}) != 1:
        raise ValueError("Different response after retention or cancellation")
    write_csv(root / f"{name}.csv", rows)
