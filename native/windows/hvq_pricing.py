"""Compare interleaved DSpark verification costs on 1214 hVQ with automatic widths."""

import argparse
from collections import defaultdict
from functools import partial
import hashlib
import json
from pathlib import Path
import re
from statistics import linear_regression, mean, median

import hvq_benchmark as bench
from hvq_benchmark_report import gpu_samples, power_samples, trial_resources, write_csv
from hvq_stream import SETTINGS


MODES = ("forward", "reverse", "auto")
PAIRS = ("auto", "discount", "discount", "auto")
RECOVERY = ("observe", "recover", "recover", "observe")
GROUPS = (0, 1, 1, 0)
ORDER = (5, 1, 4, 2, 3, 0)
LIMIT = 112


def prompts():
    # Distinct tasks for calibration and evaluation. Each split includes
    # parked, fresh short, and multi-chunk prompts. All requests are cold KV.
    for records, topics in [
        (0, ("merge sort", "binary search", "sorting a ledger", "checking inventory")),
        (12, ("breadth-first search", "a ring buffer", "resolving disputes", "repairing a missing index")),
        (144, ("a stable priority queue", "a sliding maximum", "organizing records", "identifying duplicate parcels")),
    ]:
        prefix = "".join(f"The clerk recorded parcel {i} in bin {i % 19} and closed the ledger.\n"
                         for i in range(1000, 1000 + records))
        for i, topic in enumerate(topics):
            query = (f"Implement {topic} in Python. Include type annotations, documentation and tests. Output only code."
                     if i < 2 else f"Write a detailed 300-word procedure for {topic}. Include examples and checklists.")
            yield ("test" if i % 2 else "train"), topic, prefix + query


def workload(endpoint, record, *, dump, limit=LIMIT):
    checked = bench.with_first_logits(record, dump)
    checked(case="warmup", **bench.sample(endpoint, "Write out the first hundred digits of pi.", 24))
    for split, topic, prompt in prompts():
        checked(case=topic, split=split, **bench.sample(endpoint, prompt, limit))


def measure(args, path, *, probe=workload, overrides=None):
    mode = path.name
    dump = path.resolve() / "logits.f32"
    settings = dict(SETTINGS, DS41_N1X_VERIFY_TRIAL=mode, DS41_GEN_LOGITS=str(dump))
    settings.update(overrides or {})
    config = argparse.Namespace(action="pricing", output=path, model_dir=args.model_dir,
                                port=args.port, chunk=2048, minutes=0)
    bench.run(config, workload=partial(probe, dump=dump), overrides=settings, trace=True,
              no_kv_reuse=True, track_power=True, gpu_interval_ms=100)


PLAIN_LIMIT = 384
PLAIN_SETTINGS = dict(SETTINGS, DS41_N1X_VQ_GROUPS="1", DS4_N1X_DIRECT_WEIGHTS="2")


def plain_cases(reverse, recovery=False):
    def novel(size):
        n = int(size * round(8192 / 2512, 4))
        return bench.CORPUS[262144:262144 + n].decode(errors="replace")

    ledger = "".join(f"The clerk recorded parcel {i} in bin {i % 19} and closed the ledger.\n"
                     for i in range(1000, 1512))
    cases = [
        ("novel-8k", novel(8192)),
        ("ledger-code", ledger + "Write a Python parser for these records. Include type annotations, "
         "validation, a duplicate parcel report, tests and a command line interface. Output only code."),
        ("procedure", next(text for _, topic, text in prompts() if topic == "identifying duplicate parcels")),
        ("novel-24k", novel(24576)),
    ]
    if recovery:
        # A fresh process for each cold novel, followed by the same code task.
        return [cases[-1 if reverse else 0], cases[1]]
    return cases[::-1] if reverse else cases


def plain_pass(args, path, reverse):
    def workload(endpoint, record):
        for name, text in plain_cases(reverse, path.name in RECOVERY):
            row = bench.sample(endpoint, text, PLAIN_LIMIT, token_hash=True)
            record(case=name, prompt_sha256=hashlib.sha256(text.encode()).hexdigest(), **row)

    settings = dict(PLAIN_SETTINGS, DS41_N1X_VERIFY_TRIAL=path.name)
    config = argparse.Namespace(action="plain", output=path, model_dir=args.model_dir,
                                port=args.port, chunk=2048, minutes=0)
    bench.run(config, workload=workload, overrides=settings, no_kv_reuse=True,
              track_power=True, gpu_interval_ms=100)


def read_plain(path, reverse):
    meta = json.loads((path / "meta.json").read_text())
    events = [json.loads(line) for line in (path / "requests.jsonl").read_text().splitlines()]
    log = (path / "server.log").read_text(errors="replace")
    settings, command = meta["settings"].copy(), meta["command"]
    recovery = path.name in RECOVERY
    cases = plain_cases(reverse, recovery)
    if (meta["action"] != "plain" or settings.pop("DS41_N1X_VERIFY_TRIAL") != path.name
            or settings["DS4_DS41_VQ_FP8"] != "0" or settings["DS41_N1X_CHUNK"] != "2048"
            or any(settings.get(k) != v for k, v in PLAIN_SETTINGS.items())
            or "DS41_GEN_LOGITS" in settings or "--emit-trace" in command
            or "--no-kv-reuse" not in command or "--dspark-verify" in command
            or any(marker in log for marker in ("[emit]", "[verify-trial]", "capture failed",
                                                "parallel Engram batch unavailable"))
            or [r["case"] for r in events] != ["ready", *(key for key, _ in cases), "complete"]
            or events[-1]["failed_cycles"] or not power_samples(path, meta, events[-1]["elapsed"])):
        raise ValueError(f"Unexpected setup, output or power in {path}")
    gpu = gpu_samples(path, meta["started"])
    sections = log.split("engram rows: open cached")[1:]
    batch = []
    for index, ((name, text), row, section) in enumerate(zip(cases, events[1:-1], sections, strict=True), 1):
        account = re.search(r"DSpark: (\d+) rounds \(scheduler skipped (\d+)\)", section)
        end = row["elapsed"]
        start = end - row["seconds"]
        clocks = [sm for t, _, sm, *_ in gpu if start + row["ttft_ms"] / 1000 <= t <= end]
        if (not account or not clocks or row["cached"] or not row["decode_tok_s"]
                or ("DSpark pricing excludes graph capture time" in section) != (path.name == "discount")
                or row["prompt_sha256"] != hashlib.sha256(text.encode()).hexdigest()
                or not all(re.fullmatch("[0-9a-f]{64}", row[k]) for k in ("token_sha256", "sha256"))
                or row["finish"] not in ("length", "stop") or not 1 < row["output"] <= PLAIN_LIMIT
                or (row["finish"] == "length" and row["output"] != PLAIN_LIMIT)):
            raise ValueError(f"Invalid {name} in {path}")
        verified, skipped = map(int, account.groups())
        extra = {}
        if recovery:
            mode = re.findall(r"DSpark capture recovery=(\d)", section)
            decisions = re.findall(r"DSpark cold sample pos=(\d+) capture_ms=([\d.]+) singles=(\d+)", section)
            if mode != [str(int(path.name == "recover"))] or len(decisions) > 1:
                raise ValueError(f"Invalid recovery mode in {path}")
            extra = dict(trigger=0, capture_ms=0, singles=0)
            if decisions:
                pos, ms, singles = decisions[0]
                at = int(pos) - row["prompt"] + 1
                if not 8 <= int(singles) <= skipped or not int(singles) <= at < row["output"] or float(ms) <= 0:
                    raise ValueError(f"Invalid recovery event in {path}")
                extra.update(trigger=at, capture_ms=float(ms), singles=int(singles))
        if not any(abs(row["output"] / n - row["tok_per_step"]) <= .005001
                   for n in (verified + skipped, verified + skipped + 1) if n):
            raise ValueError(f"Invalid step count for {name} in {path}")
        batch.append(dict(mode=path.name, request=name, position=index, prompt=row["prompt"],
                          output=row["output"], finish=row["finish"], wall_s=row["seconds"],
                          ttft_ms=row["ttft_ms"], prefill_tps=row["prefill_tok_s"], decode_tps=row["decode_tok_s"],
                          verified=verified, skipped=skipped, tok_per_step=row["tok_per_step"], **extra,
                          decode_mhz=round(mean(clocks)), **trial_resources(path, meta, start, end, samples=gpu),
                          server_sha256=meta["server_sha256"], prompt_sha256=row["prompt_sha256"],
                          token_sha256=row["token_sha256"], text_sha256=row["sha256"]))
    return (meta["server_sha256"], command, settings, meta["corpus_sha256"]), batch, []


def digest(values):
    return hashlib.sha256(json.dumps(values).encode()).hexdigest()


def check_groups(path, settings, log, enabled):
    if settings.pop("DS41_N1X_VQ_GROUPS", None) != str(enabled) or settings.get("DS41_N1X_VQ_TRACE") != "1":
        raise ValueError(f"Unexpected grouping settings in {path}")
    expected = {("stage", "12", "94208", "1"), ("stage", "13", "96256", "1")}
    if enabled:
        expected.update({("down", "12", "51200", "1"), ("down", "13", "83968", "1")})
    grants = set(re.findall(r"\[vq-(stage|down)\] nbit=(\d+) shared=(\d+) enabled=(\d+)", log))
    if grants != expected:
        raise ValueError(f"Unexpected shared memory grants in {path}: {grants}")


def read_run(path, *, readers=SETTINGS["DS41_N1X_READERS"], grouped=None):
    mode = path.name
    sweep = mode in ("forward", "reverse")
    meta = json.loads((path / "meta.json").read_text())
    settings = meta["settings"].copy()
    command = meta["command"]
    if (settings.pop("DS41_N1X_VERIFY_TRIAL") != mode or meta["action"] != "pricing"
            or Path(settings.pop("DS41_GEN_LOGITS")).name != "logits.f32"
            or any(settings.get(k) != v for k, v in dict(SETTINGS, DS41_N1X_READERS=readers).items())
            or settings["DS4_DS41_VQ_FP8"] != "0" or settings["DS41_N1X_CHUNK"] != "2048"
            or "--no-kv-reuse" not in command or "--emit-trace" not in command or "--dspark-verify" in command):
        raise ValueError(f"Unexpected settings in {path}")
    events = [json.loads(l) for l in (path / "requests.jsonl").read_text().splitlines()]
    log = (path / "server.log").read_text(errors="replace")
    if grouped is not None:
        check_groups(path, settings, log, grouped)
    sections = log.split("engram rows: open cached")[2:]
    if ([r["case"] for r in events] != ["ready", "warmup", *(p[1] for p in prompts()), "complete"]
            or events[-1]["failed_cycles"] or "capture failed" in log or "parallel Engram batch unavailable" in log
            or not power_samples(path, meta, events[-1]["elapsed"])):
        raise ValueError(f"Incomplete trace in {path}")
    gpu = gpu_samples(path, meta["started"])
    order = ORDER[::-1] if mode == "reverse" else ORDER
    requests, rounds = [], []
    for i, ((split, topic, _), event, section) in enumerate(zip(prompts(), events[2:-1], sections, strict=True), 1):
        prompt = re.findall(r"\[ptok\] (\d+) (\d+)", section)
        tokens = re.findall(r"\[emit\] (\d+) (\d+)", section)
        start = event["elapsed"] - event["seconds"] + event["ttft_ms"] / 1000
        clocks = [sm for t, _, sm, *_ in gpu if start <= t <= event["elapsed"]]
        if (event["cached"] or event["split"] != split or not clocks or len(prompt) != event["prompt"]
                or [int(p) for p, _ in tokens] != list(range(len(prompt), len(prompt) + len(tokens)))
                or len(tokens) != event["output"] + int(event["finish"] == "stop" and tokens[-1][1] == "1")
                or not re.fullmatch("[a-f0-9]{64}", event["logits_sha256"])):
            raise ValueError(f"Unexpected request {i} in {path}")
        bucket = "parked" if len(prompt) <= 64 else "short" if len(prompt) <= 512 else "long"
        if ("[graph] restored verification workspace" in section) != (bucket == "parked"):
            raise ValueError(f"Unexpected workspace reuse for request {i} in {path}")
        graphs = re.findall(r"\[graph-cost\] pos=(\d+) n=(\d+) capture=(\w+) prep_us=\d+ check_us=(\d+) launch_us=(\d+)", section)
        prices = re.findall(r"\[verify-trial\] pos=(\d+) rows=(\d+) graph=(\d) steady=(\d) draft_us=([\d.]+) "
                            r"verify_us=([\d.]+) fit_us=([-\d.]+)", section)
        decisions = re.findall(r"\[dspark\] pos (\d+) k (\d+) val \S+ acc (\d+)", section)
        cursor = len(prompt)
        used = 0
        start_round = len(rounds)
        for j, (price, decision) in enumerate(zip(prices, decisions, strict=True)):
            pos, rows, graph, steady = map(int, price[:4])
            draft, verify, fit = map(float, price[4:])
            first, k, accepted = map(int, decision)
            if (first != pos or pos != cursor or rows != k + 1 or accepted > k
                    or sweep and k != order[j % len(order)]):
                raise ValueError(f"Schedule mismatch in {path}, request {i}, round {j}")
            cursor += accepted + 1
            route, check, launch = "direct", 0, 0
            if graph:
                p, n, state, check, launch = graphs[used]
                used += 1
                if int(p) != pos or int(n) != rows or not steady:
                    raise ValueError("Mismatched graph dispatch")
                route = "replay" if state == "reuse" else "capture"
            rounds.append(dict(mode=mode, request=i, split=split, context=bucket, pos=pos, rows=rows,
                               route=route, accepted=accepted, draft_us=draft, verify_us=verify,
                               fit_us=fit, steady=steady, check_us=int(check), launch_us=int(launch)))
        if (not decisions or used != len(graphs) or not int(tokens[-1][0]) <= cursor <= int(tokens[-1][0]) + 5
                or sweep and {int(x[1]) for x in decisions} != set(ORDER)):
            raise ValueError(f"Missing or inconsistent verification rounds in {path}, request {i}")
        requests.append(dict(mode=mode, request=i, split=split, topic=topic, context=bucket, prompt=len(prompt),
                             output=event["output"], wall_s=event["seconds"], ttft_ms=event["ttft_ms"],
                             mean_mhz=round(mean(clocks)), rounds=len(decisions), prompt_sha256=digest(prompt),
                             token_sha256=digest(tokens), logits_sha256=event["logits_sha256"], text_sha256=event["sha256"]))
        if grouped is not None:
            steps = rounds[start_round:]
            requests[-1].update(grouped=grouped, verify_ms=round(sum(t["verify_us"] for t in steps) / 1000, 3),
                                accepted=sum(t["accepted"] for t in steps))
    return (meta["server_sha256"], command, settings), requests, rounds


def predict(history, rows, subtract):
    # Equivalent to fitting per-width means weighted by count in v41_sched_fit.
    x = [r["rows"] for r in history]
    y = [r["verify_us"] - (sum(r[f] for f in subtract) if r["route"] == "capture" else 0)
         for r in history]
    if min(x) == max(x):
        return mean(y)
    slope, intercept = linear_regression(x, y)
    return intercept + slope * rows


def score(rounds):
    samples = defaultdict(list)
    for r in rounds:
        if r["split"] == "train" and r["mode"] != "auto":
            for route in ("all", r["route"]):
                samples[route, r["rows"]].append(r)
    table, shapes = {}, []
    for (route, n), group in sorted(samples.items()):
        table[route, n] = median(r["verify_us"] for r in group)
        shapes.append(dict(route=route, rows=n, rounds=len(group),
                           verify_us=round(table[route, n], 1),
                           draft_us=round(median(r["draft_us"] for r in group), 1),
                           accepted=round(mean(r["accepted"] for r in group), 3)))
    history, errors = defaultdict(list), defaultdict(list)
    for r in rounds:
        if r["split"] != "test":
            continue
        mode, n, route = r["mode"], r["rows"], r["route"]
        past = history[mode, r["request"]]
        fit = predict(past, n, ()) if past else -1000
        if abs(fit - r["fit_us"]) > 0.05:
            raise ValueError(f"Cannot reproduce live fit at {r}")
        width = table["all", n]
        predictions = dict(width=width, by_route=table.get((route, n), width))
        if past:
            predictions.update(live=fit, skip_check=predict(past, n, ("check_us",)),
                               skip_setup=predict(past, n, ("check_us", "launch_us")))
        for group in ("all", route):
            for method, guess in predictions.items():
                errors[mode, group, bool(past), method].append(guess - r["verify_us"])
        if r["steady"]:
            past.append(r)
    results = []
    for (mode, route, matched, method), err in sorted(errors.items()):
        results.append(dict(mode=mode, route=route, matched=int(matched), method=method, rounds=len(err),
                            mae_us=round(mean(map(abs, err)), 1), bias_us=round(mean(err), 1)))
    return shapes, results


def plan(root, study):
    """Share the launch order and prompt order with the offline validator."""
    inverse = tuple("observe" if mode == "recover" else "recover" for mode in RECOVERY)
    modes = {"calibration": MODES, "groups": ("auto",) * len(GROUPS),
             "paired": PAIRS, "plain": PAIRS, "recovery": RECOVERY * 2, "recovery-baab": inverse * 2}[study]
    for run, mode in enumerate(modes, 1):
        parent = root if study == "calibration" else root / str(run)
        reverse = run <= len(RECOVERY) if study.startswith("recovery") else run > 2
        yield run, parent / mode, reverse


def report(root, study):
    plain = study in ("plain", "recovery", "recovery-baab")
    requests, rounds = [], []
    reference = None
    for run, path, reverse in plan(root, study):
        if plain:
            config, batch, traces = read_plain(path, reverse)
        elif study == "groups":
            enabled = GROUPS[run - 1]
            config, batch, traces = read_run(path, grouped=enabled)
            for t in traces:
                t.update(run=run, grouped=enabled)
        else:
            config, batch, traces = read_run(path)
        if reference is not None and reference != config:
            raise ValueError(f"Binary or configuration mismatch in {path}")
        reference = config
        if study != "calibration":
            for r in batch:
                r["run"] = run
                r["decode_s"] = round(r["wall_s"] - r["ttft_ms"] / 1000, 4)
            print(run, path.name, "decode seconds", round(sum(r["decode_s"] for r in batch), 3),
                  "wall seconds", round(sum(r["wall_s"] for r in batch), 3))
        requests.extend(batch)
        rounds.extend(traces)
    print("Server", reference[0])
    keys = ("prompt_sha256", "token_sha256", "text_sha256", "prompt", "output")
    for key in keys + (("finish",) if plain else ("logits_sha256",)):
        hashes = defaultdict(set)
        for r in requests:
            hashes[r["request"]].add(r[key])
        changed = [i for i, values in hashes.items() if len(values) != 1]
        if changed:
            raise ValueError(f"{key} differs across schedules on requests {changed}")
    if study == "groups":
        write_csv(root / "grouped-requests.csv", requests)
        write_csv(root / "grouped-rounds.csv", rounds)
    elif study != "calibration":
        label = "pairs" if study == "paired" else study
        write_csv(root / f"pricing-{label}.csv", requests)
    else:
        shapes, results = score(rounds)
        for name, data in (("requests", requests), ("rounds", rounds), ("shapes", shapes), ("errors", results)):
            write_csv(root / f"pricing-{name}.csv", data)
        for r in results:
            if r["route"] == "all" and r["matched"]:
                print(r["mode"], r["method"], r["rounds"], r["mae_us"], "us MAE")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--model-dir", type=Path, default=bench.DEFAULT_DIR)
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--server", type=Path, default=bench.ROOT / "target/n1x/ds4-server.exe")
    trial = parser.add_mutually_exclusive_group()
    parser.set_defaults(study="calibration")
    for study, description in (
        ("paired", "Test excluding capture time in A/B then B/A order"),
        ("plain", "Reverse prompt order in the second pair without traces or logits"),
        ("recovery", "Compare cold 24K and 8K prompts with guarded recovery"),
        ("recovery-baab", "Repeat the cold comparison starting with recovery enabled"),
        ("groups", "Test grouped GPU kernels in A/B then B/A order"),
    ):
        trial.add_argument("--" + study, action="store_const", dest="study", const=study, help=description)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    bench.SERVER = args.server.resolve()
    if not args.report_only:
        for run, path, reverse in plan(args.root, args.study):
            if args.study in ("plain", "recovery", "recovery-baab"):
                plain_pass(args, path, reverse)
            elif args.study == "groups":
                measure(args, path, probe=partial(workload, limit=256), overrides=dict(
                    DS41_N1X_VQ_GROUPS=str(GROUPS[run - 1]), DS41_N1X_VQ_TRACE="1"))
            else:
                measure(args, path)
    report(args.root, args.study)


if __name__ == "__main__":
    main()
