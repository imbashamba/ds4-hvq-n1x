"""Extract comparable sweep CSVs and endurance metrics from hvq_benchmark.py."""

import argparse
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import re
import statistics as stats


GIB = 1 << 30


def percentile(values, fraction):
    return sorted(values)[math.ceil(fraction * len(values)) - 1]


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    latency = [r["ttft_ms"] for r in rows]
    return dict(requests=len(rows), prompt=sum(r["prompt"] for r in rows),
                cached=sum(r["cached"] for r in rows), generated=sum(r["output"] for r in rows),
                ttft_ms_p50=round(stats.median(latency), 2),
                ttft_ms_p95=percentile(latency, .95),
                wall_s_p50=round(stats.median(r["seconds"] for r in rows), 4),
                wall_s_p95=percentile([r["seconds"] for r in rows], .95),
                wall_s_total=round(sum(r["seconds"] for r in rows), 3))


def sweep_rows(rows, gpu):
    # Same columns as speed-bench/ds41_spark_sweep.sh. The Windows monitor
    # samples SM frequency once per second through the entire server lifetime.
    if [r["target"] for r in rows] != list(range(2048, 65537, 2048)) or any(r["cached"] for r in rows):
        raise ValueError("Expected 32 complete zero-reuse measurements")
    for r in rows:
        clocks = [sm for t, _, sm, _, _ in gpu if r["elapsed"] - r["seconds"] <= t <= r["elapsed"]]
        yield dict(ctx_tokens=r["target"], prefill_tokens=r["prompt"], prefill_cached_tokens=r["cached"],
                   prefill_tps=r["prefill_tok_s"], gen_tokens=r["output"], gen_tps=r["decode_tok_s"],
                   first_token_sec=round(r["ttft_ms"] / 1000, 4), tok_per_step=r["tok_per_step"],
                   wall_s=r["seconds"], clock_mhz=stats.median(clocks))


def dispatch(source):
    """Approximate per-round costs from the server's rounded per-request means."""
    text = (source / "server.log").read_text(errors="replace")
    rounds = [tuple(map(float, m)) for m in re.findall(
        r"DSpark: (\d+) rounds .*?average accept ([\d.]+)/[^\n]*\n\[v41\] one round ([\d.]+) ms"
        r".*?\+ verify ([\d.]+)", text)]
    gaps = [tuple(map(float, m)) for m in re.findall(
        r"draft end->verify graph out ([\d.]+) ms .*?engram prep ([\d.]+) \+ graph checks ([\d.]+)"
        r".*?cudaGraphLaunch ([\d.]+)\); samples (\d+)/", text)]

    def weighted(samples, field, weight):
        return round(sum(row[field] * row[weight] for row in samples) / sum(row[weight] for row in samples), 3)

    result = {}
    if rounds:
        result.update(verified_rounds=int(sum(r[0] for r in rounds)),
                      accepted_per_round=weighted(rounds, 1, 0), round_ms=weighted(rounds, 2, 0),
                      verify_ms=weighted(rounds, 3, 0))
    if sum(g[4] for g in gaps):
        result.update(graph_samples=int(sum(g[4] for g in gaps)), gap_ms=weighted(gaps, 0, 4))
        # The graph component averages use b_n, including k=0 graphs.
        # Only the end-to-end gap is divided by the printed sample count.
        walked = [tuple(map(int, pair)) for pair in re.findall(
            r"verify batches walked (\d+) rounds, k=0 rounds walked (\d+) steps", text)]
        sampled = [g for g in gaps if g[4]]
        if [g[4] for g in sampled] == [n for n, _ in walked]:
            graphs = [g + (n + skip,) for g, (n, skip) in zip(sampled, walked)]
            result.update(all_graph_samples=sum(g[5] for g in graphs),
                          all_graph_engram_prep_ms=weighted(graphs, 1, 5),
                          all_graph_checks_ms=weighted(graphs, 2, 5),
                          all_graph_launch_ms=weighted(graphs, 3, 5))
    return result


def power_samples(path, meta, elapsed):
    """Check that AC telemetry covers the timed run whenever available."""
    with (path / "power.csv").open() as f:
        power = list(csv.DictReader(f))
    if not power and meta.get("power_available", True):
        raise ValueError(f"Missing power samples in {path}")
    if power:
        times = [float(s["timestamp"]) - meta["started"] for s in power]
        if (any(s["plugged"] != "1" for s in power) or abs(times[0]) > 1
                or times[-1] < elapsed - 2
                or any(not 0 < b - a <= 2 for a, b in zip(times, times[1:]))):
            raise ValueError(f"Power interruption or missing power samples in {path}")
    return len(power)


def gpu_samples(source, started):
    with (source / "gpu.csv").open() as f:
        return [(datetime.strptime(ts, "%Y/%m/%d %H:%M:%S.%f").timestamp() - started,
                 int(mem), int(sm), int(util), float(temp))
                for ts, mem, sm, util, temp in csv.reader(f)]


def trial_resources(path, meta, start, end, *, samples=None):
    """Whole-process memory extrema and mean SM clock during timed requests."""
    with (path / "host.csv").open() as f:
        free = min(int(r["available"]) for r in csv.DictReader(f))
    if samples is None:
        samples = gpu_samples(path, meta["started"])
    peak = max(mem for _, mem, *_ in samples)
    clock = stats.mean(sm for t, _, sm, *_ in samples if start <= t <= end)
    return dict(free_gib=round(free / GIB, 2), peak_gpu_mib=peak, mean_mhz=round(clock))


def step_audit(source):
    """Recover delivered output groups from archived V4.1 KV and DSpark logs."""
    events = [json.loads(line) for line in (source / "requests.jsonl").read_text().splitlines()]
    if events[0]["case"] != "ready" or events[-1]["case"] != "complete":
        raise ValueError(f"Incomplete run in {source}")
    sections = (source / "server.log").read_text(errors="replace").split("engram rows: open cached")[1:]
    for index, (event, section) in enumerate(zip(events[1:-1], sections, strict=True), 1):
        count = event["output"]
        if count == 1 and event["tok_per_step"] == 1:
            continue
        checkpoint = re.findall(r"KV turn checkpoint (\d+) token", section)
        summary = re.findall(r"DSpark: (\d+) rounds .* histogram (.*)", section)
        if len(checkpoint) != 1 or len(summary) != 1:
            raise ValueError(f"Missing or ambiguous account in {source}, request {index}")
        rounds, histogram = summary[0]
        bins = [tuple(map(int, pair.split(":"))) for pair in histogram.split()]
        accepted = sum(k * freq for k, freq in bins)
        committed = int(checkpoint[0]) - event["prompt"]
        # A committed row is a main token or an accepted draft. A final main
        # token can be delivered without being committed. Some accepted rows
        # may be committed but suppressed at the output limit or a stop.
        steps = max(committed, count) - accepted
        if (sum(freq for _, freq in bins) != int(rounds)
                or not count - 1 <= committed <= count + max(k for k, _ in bins)
                or not 0 < int(rounds) <= steps <= count
                or min(abs(count / n - event["tok_per_step"]) for n in (int(rounds), steps)) > .005001):
            raise ValueError(f"Inconsistent counts in {source}, request {index}")
        yield dict(run=source.name, request=index, case=event["case"], prompt=event["prompt"],
                   output=count, committed=committed, verified=int(rounds), accepted=accepted,
                   steps=steps, reported=event["tok_per_step"], corrected=round(count / steps, 6))


def report(source):
    meta = json.loads((source / "meta.json").read_text())
    if meta["action"] not in ("sweep", "soak"):
        raise ValueError("Use hvq_serving_report.py for serving and trace runs")
    events = [json.loads(line) for line in (source / "requests.jsonl").read_text().splitlines()]
    if events[0]["case"] != "ready" or events[-1]["case"] != "complete":
        raise ValueError("Run is incomplete")
    boot, elapsed = events[0]["elapsed"], events[-1]["elapsed"]
    if "power_available" in meta:
        power_samples(source, meta, elapsed)
    errors = [r for r in events if r["case"] == "error"]
    rows = [r for r in events if "seconds" in r]
    with (source / "host.csv").open() as f:
        host = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]
    gpu = gpu_samples(source, meta["started"])
    if host[-1]["elapsed"] < elapsed - 5 or gpu[-1][0] < elapsed - 5:
        raise ValueError("Missing telemetry near end of run")
    result = {k: meta[k] for k in ("action", "settings", "server_sha256", "corpus_sha256")}
    result.update(ready_s=boot, workload_s=round(elapsed - boot, 3), errors=len(errors), dispatch=dispatch(source),
                  free_gib_min=round(min(h["available"] for h in host) / GIB, 3),
                  gpu_mib_peak=max(g[1] for g in gpu), temperature_c_peak=max(g[4] for g in gpu),
                  private_gib_peak=round(max(h["private"] for h in host) / GIB, 3),
                  rss_gib_peak=round(max(h["rss"] for h in host) / GIB, 3))
    if meta["action"] == "sweep":
        measured = [r for r in rows if r["case"] == "sweep"]
        data = list(sweep_rows(measured, gpu))
        result.update(summarize(measured), calibration_tokens=rows[0]["prompt"])
        for col in ("prefill_tps", "gen_tps", "first_token_sec", "tok_per_step", "wall_s"):
            result[col + "_mean"] = round(stats.mean(r[col] for r in data), 4)
        result["clock_mhz_median"] = stats.median(r["clock_mhz"] for r in data)
    else:
        if elapsed - boot < 60 * meta["minutes"]:
            raise ValueError("Soak ended early")
        result.update(summarize(rows), failed_cycles=events[-1]["failed_cycles"])
        data = [{k: row.get(k) for k in ("cycle", "case", "topic", "target", "elapsed", "seconds",
                 "ttft_ms", "prompt", "cached", "output", "finish", "prefill_tok_s", "decode_tok_s",
                 "tok_per_step", "sha256", "answer")} for row in rows]
        by_case = {}
        for row in rows:
            name = row["case"] if "target" not in row else f"sweep-{row['target']}"
            by_case.setdefault(name, []).append(row)
        result["cases"] = {k: summarize(v) for k, v in by_case.items()}
        # Compare fixed wall-time windows. Exclude startup from both.
        windows = []
        for start in range(0, meta["minutes"] * 60, 900):
            low, high = boot + start, min(boot + start + 900, elapsed)
            if start + 900 >= meta["minutes"] * 60:
                high = elapsed
            h = [r for r in host if low < r["elapsed"] <= high]
            g = [r for r in gpu if low < r[0] <= high]
            windows.append(dict(minute=start // 60,
                                requests=sum(low < r["elapsed"] <= high for r in rows),
                                free_gib_min=round(min(r["available"] for r in h) / GIB, 3),
                                private_gib_median=round(stats.median(r["private"] for r in h) / GIB, 3),
                                rss_gib_median=round(stats.median(r["rss"] for r in h) / GIB, 3),
                                gpu_mib_peak=max(r[1] for r in g), sm_mhz_median=stats.median(r[2] for r in g),
                                gpu_util_median=stats.median(r[3] for r in g), temp_c_max=max(r[4] for r in g)))
        result["windows"] = windows
    write_csv(source / (meta["action"] + ".csv"), data)
    (source / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--audit-steps", type=Path, help="Write a separate multi-token report for archived KV runs")
    args = parser.parse_args()
    if args.audit_steps:
        write_csv(args.audit_steps, list(step_audit(args.source)))
    else:
        print(json.dumps(report(args.source), indent=2))
