"""Convert published T2/T3 weights or fold T4 from the Flash Next checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "target/n1x/llama-src/gguf-py"))
import gguf

# sliderforthewin/Looped-Qwen3.8-Flash-Next c707de020992f96d20171addb696cf5a1b5938a2
SHA = {
    2: "b5840135e53b4d6e1f17f0a5d2dd9b1858f1de17202a51076fc797ebe09e04f7",
    3: "532f0c43fb2f36fd46c438f1177ed5375b68ac37bd04c2e826973ebc03b5f445",
}
RAW_SHA = "43d88b48fac6721978301cb424fdf7fffc5617653df03fd211b2a4fa467aca81"
REF_REV = "00fbcb878cb99119cfd39672d380fdee4a91664e"


def fold_four(source, reference):
    # T4 needs different remaining-pass gates even on its first extra visit.
    raw = source / "ckpt_final.safetensors"
    with raw.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != RAW_SHA:
            raise ValueError("wrong Flash Next raw checkpoint")
    rev = subprocess.check_output(["git", "-C", reference, "rev-parse", "HEAD"], text=True)
    if rev.strip() != REF_REV:
        raise ValueError(f"expected loopedqwen-next revision {REF_REV}")
    folder = source / "mlx/default_t4"
    subprocess.run([sys.executable, reference / "scripts/export_mlx_serve_loop.py",
                    "--ckpt", raw.resolve(), "--out-dir", folder, "--num-passes", "4",
                    "--cd-omega", "0", "--cd-ref", "first"], check=True)
    # Torch tanh rounding varies by CPU. Verify the fresh export's own digest.
    return json.loads((folder / "loop_adapter_mlx.json").read_text())["sha256"]


def tile_heads(rows):
    # Match conversion/qwen.py::_reorder_v_heads, 16 K heads with 3 V each.
    return rows.reshape(16, 3, -1).swapaxes(0, 1).reshape(rows.shape)


def native_tensor(name, data):
    if name.endswith("_t"):
        data = data.T
    if ".linear_attn." in name:
        if name.endswith("in_proj_qkv.b_eff_t"):
            data = np.concatenate((data[:4096], tile_heads(data[4096:])))
        elif name.endswith(("in_proj_z.b_eff_t", "in_proj_a.b_eff_t", "in_proj_b.b_eff_t")):
            data = tile_heads(data)
        elif name.endswith("out_proj.a_t"):
            data = tile_heads(data.T).T
    # Workspace and mixer gains are zero-centered. Bridge norms are already gains.
    if ".norm" in name and not name.startswith("dflash_bridges."):
        data = data + 1
    if not np.isfinite(data).all():
        raise ValueError(f"nonfinite weights in {name}")
    return np.ascontiguousarray(data)


def convert(source, depth, dest, sha):
    folder = source / "mlx" / f"default_t{depth}"
    path = folder / "loop_adapter_mlx.safetensors"
    meta = json.loads(path.with_suffix(".json").read_text())
    expected = dict(num_passes=depth, core_start=16, core_end=32, mixer_source="core_exit",
                    mixer_layers=list(range(16, 32)), s_hat_mode="mul_ref_rms",
                    delta_rms_match=False, loop_cd_ref="first", loop_cd_omega=0.0,
                    loop_cd_rms_mode="global", has_dflash_bridges=True, sha256=sha,
                    source_schema="alesha_v3", tensor_count=201 + 314 * (depth - 1))
    if any(meta.get(k) != v for k, v in expected.items()):
        raise ValueError(f"wrong adapter contract in {folder}")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != sha:
            raise ValueError(f"wrong adapter SHA-256 in {path}")
        f.seek(0)
        header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
        start = f.tell()
        tmp = dest.with_suffix(".gguf.partial")
        writer = gguf.GGUFWriter(tmp, "qwen4exp")
        writer.add_uint32("ds4.qfn.passes", depth)
        writer.add_string("ds4.qfn.source", sha)
        for name, entry in header.items():
            lo, hi = entry["data_offsets"]
            f.seek(start + lo)
            dtype = {"F32": "<f4", "BF16": "<u2"}[entry["dtype"]]
            w = np.frombuffer(f.read(hi-lo), dtype=dtype).reshape(entry["shape"])
            if dtype == "<u2":
                w = (w.astype("<u4") << 16).view("<f4")
            writer.add_tensor(name, native_tensor(name, w))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    tmp.replace(dest)
    print(f"T={depth} {len(header)} tensors -> {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--passes", type=int, choices=(2, 3, 4), required=True)
    parser.add_argument("--reference", type=Path, default=ROOT / "target/qfn-ref")
    args = parser.parse_args()
    digest = fold_four(args.source, args.reference) if args.passes == 4 else SHA[args.passes]
    convert(args.source, args.passes, args.source / f"loop-t{args.passes}.gguf", digest)
