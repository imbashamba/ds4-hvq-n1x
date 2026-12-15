"""Compare GGML adapter outputs with the publisher's NumPy implementation."""
import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXE = ROOT / "target/n1x/test_qwen38fn_loop.exe"


def read_weights(path):
    with path.open("rb") as f:
        header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
        offset = f.tell()
        weights = {}
        for k, spec in header.items():
            a, b = spec["data_offsets"]
            f.seek(offset + a)
            raw = f.read(b - a)
            if spec["dtype"] == "F32":
                v = np.frombuffer(raw, "<f4")
            else:
                v = (np.frombuffer(raw, "<u2").astype("<u4") << 16).view("<f4")
            weights[k] = v.reshape(spec["shape"])
        return weights


def compare(folder, ref, depth, tmp, cuda):
    src = folder / "mlx" / f"default_t{depth}" / "loop_adapter_mlx.safetensors"
    weights = read_weights(src)
    adapter = ref.MlxLoopedQwen4Adapter(weights, json.loads(src.with_suffix(".json").read_text()), "numpy")
    rng = np.random.default_rng(42)
    anchor, first = rng.standard_normal((2, 2, 10240), dtype=np.float32)
    token = rng.standard_normal((2, 2560), dtype=np.float32)
    inp, out = tmp / "input", tmp / "output"
    np.concatenate([anchor, first, token], axis=None).tofile(inp)
    cmd = [EXE, folder / f"loop-t{depth}.gguf", str(depth), inp, out]
    subprocess.run(cmd + (["cuda"] if cuda else []), check=True)
    prev = first
    expected = []
    for p in range(1, depth):
        h = adapter.apply_workspace_entry(p, anchor, prev)
        expected.append(h)
        for lid in range(16, 32):
            h = adapter.apply_mixer(p, lid, h, prev)
        prev = h
        expected.append(prev)
    expected.append(adapter.apply_loop_cd(prev, first, omega=0.15))
    expected.extend([token, token])
    for lid in (25, 35, 45):
        key = f"dflash_bridges.layer_{lid}."
        x = token / np.sqrt(np.mean(token**2, axis=1, keepdims=True) + 1e-6)
        x *= weights[key + "norm.weight"]
        expected.append(token + (x @ weights[key + "proj_a"].T) @ weights[key + "proj_b"].T)

    def reorder(x):
        return x.reshape(2, 16, 3, -1).transpose(0, 2, 1, 3).reshape(2, -1)

    prefix = f"pass.{depth - 1}.layers."
    qkv, z, beta, alpha = (adapter.lora_delta(prefix + "16.linear_attn.in_proj_" + k, token)
                           for k in ("qkv", "z", "b", "a"))
    expected.append(np.concatenate([qkv[:, :4096], reorder(qkv[:, 4096:]), reorder(z)], axis=1))
    expected.append(np.concatenate([reorder(beta), reorder(alpha)], axis=1))
    expected.append(adapter.lora_delta(prefix + "19.self_attn.q_proj", token))
    expected.append(adapter.lora_delta("coda.layers.32.mlp.gate.lora_proj", token))
    actual = np.fromfile(out, "<f4")
    want = np.concatenate([v.ravel() for v in expected])
    np.testing.assert_allclose(actual, want, rtol=3e-5, atol=1e-5, equal_nan=False)
    print(f"T={depth} values={actual.size} max_abs={np.max(np.abs(actual-want)):.3g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--passes", type=int, choices=(2, 3, 4), nargs="+", default=[2, 3])
    args = parser.parse_args()
    path = args.reference / "src/looped_qwen_next/mlx_sidecar.py"
    spec = importlib.util.spec_from_file_location("mlx_sidecar", path)
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    with tempfile.TemporaryDirectory() as tmp:
        for depth in args.passes:
            compare(args.folder, reference, depth, Path(tmp), args.cuda)
        wrong = "2" if depth != 2 else "3"
        result = subprocess.run([EXE, args.folder / f"loop-t{depth}.gguf", wrong, "unused", "unused"],
                                capture_output=True)
        if result.returncode != 1 or b"wrong Flash Next" not in result.stderr:
            raise AssertionError("mismatched depth was not rejected")
