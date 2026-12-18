"""Generate an isolated scalar attention benchmark using the pre-change CUDA kernel."""

import argparse
from pathlib import Path
import subprocess

from ds41_generate_boundary_gate import function


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--base", default="ef6f3041")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    old = subprocess.check_output(["git", "show", f"{args.base}:cuda/ds41_attn.cuh"], cwd=root).decode()
    kernels = []
    for file, names in (
        ("primitives", ["v41_bf16r"]),
        ("fp8blk", ["ds4_fp4_nibble_to_f32", "ds4_e4m3fn_to_f32"]),
        ("attn", ["v41_win_row", "v41_ckv_get_s", "v41_attn_slot", "v41_sparse_attn_kernel"]),
    ):
        source = (root / f"cuda/ds41_{file}.cuh").read_text(encoding="utf8")
        kernels.extend(function(source, name)[0] for name in names)
    original = function(old, "v41_sparse_attn_kernel")[0]
    kernels.append(original.replace("v41_sparse_attn_kernel", "original"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(kernels), encoding="utf8")


if __name__ == "__main__":
    main()
