"""Replay the N1X 1214 verification scheduler on a frozen per-round trace."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from struct import Struct

FLOAT = Struct("f")


def f32(x):
    return FLOAT.unpack(FLOAT.pack(x))[0]


def fit(samples):
    """Equivalent to v41_sched_fit with one observation per steady round."""
    if not samples:
        return 0.0, 0.0
    n = len(samples)
    sx = sum(x for x, y in samples)
    sy = sum(y for x, y in samples)
    den = n * sum(x * x for x, y in samples) - sx * sx
    if den == 0:
        return sy / n, 0.0
    slope = (n * sum(x * y for x, y in samples) - sx * sy) / den
    return (sy - slope * sx) / n, slope


def pick(row, samples, line):
    widths = {k for k, ms in samples if k}
    if not widths:
        return 5
    singles = [ms for k, ms in samples if not k]
    if len(widths) == 1 and not singles:
        return 5 if 1 in widths else 1
    base, slope = line
    step = sum(singles) / len(singles) if singles else base
    if step <= 0:
        return 5
    rho = f32(row["hits"] / row["predicted"]) if row["predicted"] else 1.0
    cost = row["draft"] + base
    best = 1 / cost
    choice = 0
    survival, total = 1.0, 0.0
    for j in range(1, 6):
        chance = f32(rho * f32(row[f"p{j}"]))
        survival = f32(survival * min(chance, 1.0))
        total = f32(total + survival)
        price = cost + slope * j
        value = (1 + total) / (price if price > 0 else step)
        if value > best:
            best, choice = value, j
    return choice


def replay(rows, delay=None):
    """Change a single cost. Keep the recorded rows, hits, draft costs and confidence fixed."""
    samples = []
    output = []
    for row in rows:
        line = fit(samples)
        k = pick(row, samples, line)
        if delay is None and (
            k != row["k"] or abs(line[0] - row["intercept"]) > 1e-6 or abs(line[1] - row["slope"]) > 1e-6
        ):
            raise ValueError(f"Replay diverged at {row['run']} round {row['round']}")
        output.append((k, *line))
        if row["ms"]:
            delta = row["extra"] if delay is None else delay * row["trigger"]
            samples.append((row["k"], row["ms"] + delta))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--delays", type=float, nargs="+", default=[0, 50, 100, 150, 200, 300, 400, 500])
    args = parser.parse_args()
    groups = defaultdict(list)
    with args.trace.open() as f:
        for r in csv.DictReader(f):
            row = {k: float(v) if k != "run" else v for k, v in r.items()}
            groups[row["run"]].append(row)
    if not groups:
        parser.error("No scheduler records")
    for name, rows in groups.items():
        if [r["round"] for r in rows] != list(range(1, len(rows) + 1)):
            raise ValueError(f"Missing decisions in {name}")
        (trigger,) = [i for i, r in enumerate(rows) if r["trigger"]]
        native = replay(rows)
        print(
            f"{name} matched {len(native)} decisions, selected round {trigger + 1}, {len(native) - trigger - 1} subsequent decisions"
        )
        print("delay_ms  first_k  wide  negative_slopes  final_slope")
        for delay in args.delays:
            picks = replay(rows, delay)[trigger + 1 :]
            print(
                f"{delay:8g}  {picks[0][0]:7}  {sum(k == 5 for k, _, _ in picks):4}  {sum(m < 0 for k, b, m in picks):15}  {picks[-1][2]:11.3f}"
            )


if __name__ == "__main__":
    main()
