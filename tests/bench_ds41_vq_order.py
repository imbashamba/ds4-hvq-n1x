"""Check the staged expert schedule, then compare the two serving binaries."""

import argparse
import csv
import io
import math
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "native/windows"))
import hvq_compare
from hvq_verify import bench, fmt
from hvq_prefill import check_packing, expert_paths


def kernels(args):
    env = dict(os.environ, DS41_N1X_FLAT_MMA="1", DS41_N1X_PACK_MMA="1")
    gg = fmt.open_base(str(args.model_dir / fmt.BASE_NAME))
    results = []
    try:
        for layer, bits in ((0, 13), (14, 12)):
            tensor = gg.tensor(fmt.vq_tensor_name(layer))
            command = [str(args.executable), gg.vf.paths[0], str(bits), str(tensor.abs_offset), str(tensor.nbytes)]
            output = subprocess.check_output(command, env=env, text=True)
            rows = list(csv.reader(io.StringIO(output)))
            schedule = [(str(bits), shape, str(r), str(b)) for shape in ("even", "skew", "random")
                        for r in range(6) for b in (0, 1, 1, 0)]
            for row, key in zip(rows, schedule, strict=True):
                if (tuple(row[:4]) != key or int(row[5]) != 2048*6*(5120*4+2304*10)
                        or not all(0 < float(row[i]) < math.inf for i in (4, 6))):
                    raise ValueError(f"Invalid result {row}")
            for start in range(0, len(rows), 24):
                group = rows[start:start + 24]
                a, b = (median(float(r[4]) for r in group if int(r[3]) == arm) for arm in (0, 1))
                print(f"{bits} bits {group[0][1]} {a:.1f} -> {b:.1f} us ({100*(b/a-1):+.2f}%), "
                      f"sort {group[0][6]} us", flush=True)
            results.extend(rows)
    finally:
        gg.close()
    with args.root.open("x", newline="", encoding="utf8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow("bits shape round busy elapsed_us checked_bytes sort_us".split())
        writer.writerows(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("kernels", "serve"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--model-dir", type=Path, default=bench.DEFAULT_DIR)
    parser.add_argument("--executable", type=Path, default=Path("target/hvq-order/order.exe"))
    parser.add_argument("--base", type=Path, default=bench.SERVER)
    parser.add_argument("--trial", type=Path, default=Path("target/n1x/hv-order.exe"))
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.mode == "kernels":
        kernels(args)
    else:
        hvq_compare.compare(args, sizes=(8192, 24576), options=dict(hvq_compare.OPTIONS, DS41_N1X_VQ_TRACE="1"))
        for i, label in enumerate(hvq_compare.ORDER, 1):
            path = args.root / f"{i}-{label}"
            log = (path / "server.log").read_text(errors="replace")
            check_packing(log, "1")
            fallback = tuple(map(int, re.findall(r"\[vq-mma\] L(\d+) bits=\d+ alignment=0 register=0", log)))
            if fallback not in ((2,), (1, 2)):
                raise ValueError(f"Unexpected BF16 fallback in {path}")
            expert_paths(log, "1", fallback=fallback)
            print(path.name, "tile layers", fallback)
