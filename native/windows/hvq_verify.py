"""Check flat BF16 prefill or benchmark persistent verification on two real GGUF layers."""

import argparse
import csv
import io
import os
from pathlib import Path
import statistics
import struct
import subprocess
import sys

import hvq_benchmark as bench

sys.path.insert(0, str(bench.ROOT / "tools/vq_calib"))
import ds41_vq_format as fmt


def kernel_command(executable, gg, layer, bits, experts):
    tensor = gg.tensor(fmt.vq_tensor_name(layer))
    length, = struct.unpack("<Q", gg.vf.pread(tensor.abs_offset + 16 + 24 * experts, 8))
    if not 0 < length <= tensor.nbytes:
        raise ValueError("Invalid expert offsets")
    return [str(executable), gg.vf.paths[0], str(bits), str(tensor.abs_offset), str(length)]


def measure(executable, gg, layer, bits, projection=None):
    # Four disjoint sets of up to 36 experts, ending at expert 144.
    command = kernel_command(executable, gg, layer, bits, 144)
    if projection:
        command.append(projection)
    down = projection == "down"
    sample = subprocess.run(command, stdout=subprocess.PIPE, text=True, check=True)
    rows = list(csv.reader(io.StringIO(sample.stdout)))
    schedule = [(bits, n, shared, r, arm) for n in range(2, 4 if bits == 13 and not down else 7)
                for shared in (0, 3, 6) for r in range(6) for arm in (0, 1, 1, 0)]
    if len(rows) != len(schedule):
        raise ValueError("Incomplete CUDA measurements")
    for row, key in zip(rows, schedule):
        if (tuple(map(int, row[:5])) != key or int(row[7]) != 4 * key[1] * 6 * (5120 if down else 2304) or
                not 0 < float(row[8]) < float("inf") or (key[4] and int(row[6]))):
            raise ValueError(f"Unexpected result {row}")
    for i in range(0, len(rows), 24):
        group = rows[i:i + 24]
        base, staged = (statistics.median(float(r[8]) for r in group if int(r[4]) == a) for a in (0, 1))
        print(f"{bits} bits, {group[0][1]} tokens, {group[0][2]} shared experts "
              f"{base:.2f} -> {staged:.2f} us ({100 * (staged / base - 1):+.2f}%)")
    return [[projection, *r] for r in rows] if projection else rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--groups", action="store_true", help="Time both grouped verification projections")
    mode.add_argument("--check-flat", action="store_true", help="Compare BF16 prefill intermediate values")
    parser.add_argument("--executable", type=Path)
    parser.add_argument("--model", type=Path, default=bench.DEFAULT_DIR / fmt.BASE_NAME)
    args = parser.parse_args()
    if args.check_flat == bool(args.output):
        parser.error("Specify either a verification benchmark output file or --check-flat")
    default = "test_ds41_vq_flat.exe" if args.check_flat else "bench_ds41_vq_verify.exe"
    exe = args.executable or bench.ROOT / "target/n1x" / default
    gg = fmt.open_base(str(args.model))
    try:
        if args.check_flat:
            for layer, bits in ((0, 13), (14, 12)):
                subprocess.run(kernel_command(exe, gg, layer, bits, 19), check=True,
                               env=dict(os.environ, DS41_N1X_FLAT_MMA="1", DS41_N1X_PACK_MMA="1"))
            sys.exit(0)
        if args.groups:
            subprocess.run([str(exe), "check-groups"], check=True)
        rows = []
        for projection in (("gate", "down") if args.groups else (None,)):
            for layer, bits in ((0, 13), (14, 12)):
                rows.extend(measure(exe, gg, layer, bits, projection))
    finally:
        gg.close()
    with args.output.open("x", newline="", encoding="utf8") as f:
        writer = csv.writer(f, lineterminator="\n")
        header = "bits tokens common round candidate registers local_bytes checked_bf16 us".split()
        writer.writerow(["projection", *header] if args.groups else header)
        writer.writerows(rows)
