"""Prepare qwen38fn-best for the pinned native N1X GGUF backend."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
import logging
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LLAMA = ROOT / "target/n1x/llama-src"
sys.path[:0] = [str(LLAMA), str(LLAMA / "gguf-py")]
import gguf
from conversion.qwen4exp import Qwen4ExpTextModel

EXPERT = re.compile(r"model.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate|up|down)_proj")
PACK_BATCH = 32


def array(t, dtype):
    return t.mmap_bytes().view(dtype).reshape(t.shape)


def pack_rows(weight, scales, bits, first=0, last=None):
    """Move AutoGPTQ input-major words to GGML output-major blocks of 32."""
    words = np.ascontiguousarray(array(weight, "<u4")[:, first:last].T)
    rows = words.shape[0]
    groups = array(scales, "<f2")[:, first:last].T
    block_bytes = 16 if bits == 4 else 32
    packed = words.view("u1").reshape(rows, -1, block_bytes)
    blocks = np.empty((*packed.shape[:2], block_bytes + 2), dtype=np.uint8)
    blocks[:, :, :2].reshape(rows, -1, 4, 2)[:] = (
        np.ascontiguousarray(groups).view("u1").reshape(rows, -1, 1, 2)
    )
    if bits == 4:
        lo, hi = packed[:, :, :8], packed[:, :, 8:]
        blocks[:, :, 2::2] = (lo & 15) | (hi << 4)
        blocks[:, :, 3::2] = (lo >> 4) | (hi & 240)
    else:
        blocks[:, :, 2:] = packed ^ 128
    return blocks


def pack_batch(pool, experts):
    # Each callable maps independent read-only ranges. Preserve GGUF expert order.
    return np.stack(list(pool.map(lambda load: load(), experts)))


class Hybrid(Qwen4ExpTextModel):
    model_arch = gguf.MODEL_ARCH.QWEN4EXP
    no_mtp = True  # This profile uses its separate DFlash2 checkpoint.

    def prepare_tensors(self):
        packed = {}
        for filename in sorted(set(self.index.values())):
            with gguf.utility.SafetensorsLocal(self.dir_model / filename) as shard:
                for name, tensor in shard.items():
                    base, _, suffix = name.rpartition(".")
                    if suffix not in ("qweight", "qzeros", "scales"):
                        continue
                    filtered = self._source_tensor_names[name]
                    if filtered is None:
                        continue
                    self.model_tensors.pop(filtered)
                    packed.setdefault(filtered.rsplit(".", 1)[0], {})[suffix] = tensor
        groups = {}
        for base, t in packed.items():
            head = base == "lm_head"
            bits = 8 if head else 4
            w, z, s = t["qweight"], t["qzeros"], t["scales"]
            n_in, n_out = w.shape[0] * (32 // bits), w.shape[1]
            if (w.dtype, z.dtype, s.dtype) != ("I32", "I32", "F16") or (
                n_in % 128 or s.shape != (n_in // 128, n_out)
                or z.shape != (n_in // 128, n_out // (32 // bits))
            ):
                raise ValueError(f"unexpected packed shape or dtype in {base}")
            expected = 0x77777777 if bits == 4 else 0x7f7f7f7f
            if not np.all(array(z, "<u4") == expected):
                raise ValueError(f"asymmetric quantization in {base}")
            if head:
                chunks = [partial(pack_rows, w, s, 8, start, min(start+1024, n_out))
                          for start in range(0, n_out, 1024)]
                raw = gguf.LazyChunkedTensor(chunks, (n_out, n_in // 32 * 34), "u1")
                self.gguf_writer.add_tensor("output.weight", raw, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
            else:
                match = EXPERT.fullmatch(base)
                if not match:
                    raise ValueError(f"unknown packed matrix {base}")
                layer, expert, proj = match.groups()
                groups.setdefault((int(layer), proj, n_in, n_out), {})[int(expert)] = partial(pack_rows, w, s, 4)
        layers = self.hparams["num_hidden_layers"]
        expected = {(i, kind) for i in range(layers) for kind in ("gate", "up", "down")}
        if "lm_head" not in packed or {(i, kind) for i, kind, _, _ in groups} != expected:
            raise ValueError("incomplete hybrid LM head or routed expert layers")
        for (layer, proj, n_in, n_out), experts in sorted(groups.items()):
            count = self.hparams["num_experts"]
            if set(experts) != set(range(count)):
                raise ValueError(f"incomplete expert stack at layer {layer}, {proj}")
            ordered = [experts[i] for i in range(count)]
            # Bound each output chunk to 28 MiB for the W4 target.
            chunks = [partial(pack_batch, self.pack_pool, ordered[i:i+PACK_BATCH])
                      for i in range(0, count, PACK_BATCH)]
            raw = gguf.LazyChunkedTensor(chunks,
                                         (count, n_out, n_in // 32 * 18), "u1")
            self.gguf_writer.add_tensor(f"blk.{layer}.ffn_{proj}_exps.weight", raw,
                                        raw_dtype=gguf.GGMLQuantizationType.Q4_0)

        # Retain the input table bytes lazily. Read only the aligned payloads,
        # skipping the native PLE reader's page padding at each part boundary.
        parts = []
        for i, part in enumerate(self.ple["logical_parts"]):
            if part["logical_part"] != i or part["rows"] != 2500012 or part["row_stride_bytes"] != 160:
                raise ValueError(f"invalid PLE part {i}")
            parts.append(partial(np.memmap, self.ple_dir / part["physical_file"], mode="r",
                                 dtype="u1", offset=part["file_offset"], shape=(2500012, 160)))
        if len(parts) != 128 or (self.ple_dir / "ple-fp8-weight-scale.bf16.bin").read_bytes() != bytes.fromhex("5139"):
            raise ValueError("invalid FP8 PLE table or scale")
        self._ple_row_dim = 160
        table = gguf.LazyChunkedTensor(parts, (128*2500012, 160), "u1")
        self.gguf_writer.add_tensor("per_layer_token_embd.weight", table, raw_dtype=gguf.GGMLQuantizationType.F8_E4M3)
        self.gguf_writer.add_tensor("per_layer_token_embd.scale", np.array([0.00019931793212890625], dtype="<f4"))
        # Routed targets are packed above. The remaining scaled side-layer
        # matrices follow the standard blockwise FP8 checkpoint convention.
        self.hparams["quantization_config"] = {"quant_method": "fp8", "weight_block_size": [128, 128]}
        super().prepare_tensors()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    parser.add_argument("ple", type=Path, help="directory produced by ds4 --prepare-ple")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output exists")
    import torch
    torch.set_num_threads(4)
    model = Hybrid(args.target, gguf.LlamaFileType.MOSTLY_BF16, args.output,
                   is_big_endian=False, model_name="qwen38fn-best")
    model.index = json.loads((args.target / "model.safetensors.index.json").read_text())["weight_map"]
    model.ple_dir = args.ple
    model.ple = json.loads((args.ple / "ple-manifest.json").read_text())
    model.gguf_writer.add_string("ds4.profile", "qwen38fn-best")
    with ThreadPoolExecutor(max_workers=8) as model.pack_pool:
        model.write()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
