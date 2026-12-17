"""Validate local 1214 measurements and summarize the trace or seeded mix."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re
from statistics import mean, median

from hvq_benchmark_report import write_csv


def trace_stats(log):
    # The ledger and calibration can have their own graphs. Only measure the novel.
    text = log.rsplit("engram rows: open cached", 1)[-1]
    graphs = [(int(n), int(us)) for n, us in re.findall(
        r"\[graph-cost\] pos=\d+ n=(\d+) capture=\S+ prep_us=(\d+)", text)]
    costs = [(int(k), int(us), int(g)) for k, us, g in re.findall(
        r"\[dspark-cost\] k=(\d+) verify_us=(\d+) graph=(\d+)", text)]
    acc = [int(a) for a in re.findall(r"\[dspark\] pos \d+ k [1-5] val \S+ acc (\d+)", text)]
    walked, skipped = map(int, re.search(
        r"verify batches walked (\d+) rounds, k=0 rounds walked (\d+) steps", text).groups())
    rounds = int(re.search(r"DSpark: (\d+) rounds", text)[1])
    prep = [us for n, us in graphs if n > 1]
    verify = [us for _, us, graph in costs if graph]
    if (len(costs) != rounds or len(acc) != rounds or len(prep) != walked or len(graphs) != walked + skipped
            or [n-1 for n, _ in graphs if n > 1] != [k for k, _, graph in costs if graph]):
        raise ValueError("Missing or mismatched graph and verification events")
    pooled_ms = mean(us for _, us in graphs) / 1000
    if abs(pooled_ms - float(re.search(r"engram prep ([\d.]+)", text)[1])) > .002:
        raise ValueError("Graph prep times disagree with the engine")
    return dict(rounds=rounds, accepted=sum(acc), graph_rounds=walked, skipped_graphs=skipped,
                round_ms=float(re.search(r"one round ([\d.]+) ms", text)[1]),
                verify_ms=round(mean(us for _, us, _ in costs) / 1000, 3),
                graph_verify_ms=round(mean(verify) / 1000, 3),
                graph_prep_ms=round(mean(prep) / 1000, 3),
                all_graph_prep_ms=round(pooled_ms, 3))


def report(source):
    events = [json.loads(line) for line in (source / "requests.jsonl").read_text().splitlines()]
    meta = json.loads((source / "meta.json").read_text())
    log = (source / "server.log").read_text(errors="replace")
    if [r["case"] for r in events[:3]] != ["ready", "warmup", "recall"] or events[-1]["case"] != "complete":
        raise ValueError(f"Incomplete run in {source}")
    recall = events[2]
    if recall["prompt"] != 24027 or recall["cached"]:
        raise ValueError("Invalid recall prompt")
    layers = dict(re.findall(r"\[vq-prefill\] L(\d+).*? fp8=(\d)", log))
    if set(map(int, layers)) != set(range(40)):
        raise ValueError("Missing expert precision trace")
    if "parallel Engram batch unavailable" in log:
        raise ValueError("Engram reads fell back to serial")
    with (source / "host.csv").open() as f:
        free = min(int(r["available"]) for r in csv.DictReader(f))
    settings = meta["settings"]
    if ("[vq-align] staged" in log) != ("DS4_CUDA_NO_VQ_ALIGN" not in settings):
        raise ValueError("Weight alignment did not match the requested mode")
    if ("1" in layers.values()) != (settings["DS4_DS41_VQ_FP8"] == "1"):
        raise ValueError("Expert precision did not match the requested mode")
    result = dict(run=source.name, ready_s=events[0]["elapsed"], free_gib=round(free / 2**30, 2),
                  aligned=int("DS4_CUDA_NO_VQ_ALIGN" not in settings), fp8_layers=sum(map(int, layers.values())),
                  readers=settings["DS41_N1X_READERS"], asynchronous=settings["DS41_N1X_ASYNC"],
                  recall_pass=recall["passed"], recall_tps=recall["prefill_tok_s"], recall_ttft_ms=recall["ttft_ms"])
    rows = events[3:-1]
    if meta["action"] == "trace":
        cal, novel = rows
        if cal["prompt"] != 2512 or novel["prompt"] != 24651 or novel["cached"] or novel["output"] != 128:
            raise ValueError("Unexpected corpus length or reuse")
        result.update(novel_tps=novel["prefill_tok_s"], novel_ttft_ms=novel["ttft_ms"],
                      novel_decode=novel["decode_tok_s"], novel_sha256=novel["sha256"], **trace_stats(log))
    elif meta["action"] == "serving":
        if (Counter(r["case"] for r in rows) != {"math": 24, "tool": 12, "chat": 8}
                or [r["seed"] for r in rows] != list(range(1215, 1259))):
            raise ValueError("Incomplete serving set")
        for name in ("math", "tool", "chat"):
            result[name] = sum(r["passed"] for r in rows if r["case"] == name)
        result.update(math_tokens=round(mean(r["output"] for r in rows if r["case"] == "math"), 2),
                      cached=sum(r["cached"] for r in rows),
                      decode_median=round(median(r["decode_tok_s"] for r in rows), 2),
                      step_median=round(median(r["tok_per_step"] for r in rows), 3))
    else:
        raise ValueError("Unknown benchmark")
    hashes = [r["request_hash"] for r in events if "request_hash" in r]
    return result, (meta["server_sha256"], meta["corpus_sha256"], hashes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("sources", nargs="+", type=Path)
    args = parser.parse_args()
    results, identities = zip(*(report(p) for p in args.sources))
    if any(key != identities[0] for key in identities):
        parser.error("Server, corpus or prompts changed between runs")
    write_csv(args.output, results)
    if "decode_median" in results[0]:
        samples = []
        for source in args.sources:
            for line in (source / "requests.jsonl").read_text().splitlines():
                row = json.loads(line)
                if row["case"] in ("math", "tool", "chat"):
                    samples.append(dict(run=source.name, **row))
        write_csv(args.output.with_name(args.output.stem + "-requests.csv"), samples)
