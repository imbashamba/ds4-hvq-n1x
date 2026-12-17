"""Estimate prompt-copy opportunities at recorded DSpark decisions, without timing or generation."""

import argparse
import csv
import json
from pathlib import Path
import re
import sys


def proposal(history, width, minimum):
    """Longest suffix up to 32 tokens, newest match with a full continuation."""
    for size in range(min(32, (len(history) - width) // 2), minimum - 1, -1):
        suffix = history[-size:]
        for start in range(len(history) - 2 * size - width, -1, -1):
            if history[start] == suffix[0] and history[start:start + size] == suffix:
                return history[start + size:start + size + width]
    return []


def replay(log, name, minimum):
    prompt = [(int(i), int(t)) for i, t in re.findall(r"\[ptok\] (\d+) (\d+)", log)]
    output = [(int(i), int(t)) for i, t in re.findall(r"\[emit\] (\d+) (\d+)", log)]
    tokens = [t for _, t in prompt + output]
    if not prompt or not output or any(i != j for j, (i, _) in enumerate(prompt + output)):
        raise ValueError(f"Noncontiguous trace for {name}")
    decisions = re.findall(r"\[dspark\] pos (\d+) k (\d+) val \S+ acc (\d+)", log)
    stats = dict(case=name, minimum=minimum, eligible=0, hits=0, copy_tokens=0, draft_tokens=0,
                 better=0, equal=0, worse=0)
    if not decisions and len(output) > 1:
        raise ValueError(f"Missing DSpark trace for {name}")
    for decision in decisions:
        pos, width, accepted = map(int, decision)
        if not len(prompt) <= pos < len(tokens) or accepted > width:
            raise ValueError(f"Invalid decision in {name}")
        if not width or pos + width >= len(tokens):
            continue
        stats["eligible"] += 1
        # The confirmed token at pos is available to either proposer.
        guess = proposal(tokens[:pos + 1], width, minimum)
        if not guess:
            continue
        matched = next((i for i, t in enumerate(guess) if t != tokens[pos + 1 + i]), width)
        stats["hits"] += 1
        stats["copy_tokens"] += matched
        stats["draft_tokens"] += accepted
        stats["better" if matched > accepted else "worse" if matched < accepted else "equal"] += 1
    return stats


def rows(root):
    parts = (root / "server.log").read_text(errors="replace").split("engram rows: open cached")[1:]
    events = [json.loads(line) for line in (root / "requests.jsonl").read_text().splitlines()]
    if events[0]["case"] != "ready" or events[-1]["case"] != "complete" or len(parts) != len(events) - 2:
        raise ValueError(f"Incomplete run in {root}")
    for event, log in zip(events[1:-1], parts):
        if event["case"] == "warmup":
            continue
        for minimum in (4, 8):
            yield dict(run=root.name, workload=root.parent.name, **replay(log, event["case"], minimum))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    data = [r for root in parser.parse_args().runs for r in rows(root)]
    writer = csv.DictWriter(sys.stdout, fieldnames=data[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
