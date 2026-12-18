# Standalone ds4-bench on RTX Spark N1X

DeepSeek V4.1 Flash 1214 hVQ on Windows 11 ARM64, December 18, 2026.
One process finished all six sizes in **174.88 s** including model
loading and warmup. Every measured request emitted 128 tokens. At
64K, 52.97 of 58.32 seconds elapsed before the first token.

For the comparison with the published GB10 serving results, see the
[HTTP gap analysis](gap.md) and [investigation plan](plan.md).
The [controlled 2K and 8K runs](width.md) compare four DSpark modes
on identical greedy output and measure GPU time with Nsight Systems.
The [scheduler follow-up](scheduler.md) tests draft pauses, traces
common verification widths and reproduces a timing outlier.
The [Q4_K kernel trial](q4k.md) compares four isolated repeats with
full-model decode and records which GPU clock limits were active.
The [launcher audit and decode trials](decode.md) cover the new Q4_K
pipeline and packed FP8 defaults, VQ block sizes and DSpark widths.

| Input | Prefill tok/s | Steady decode tok/s | First token s | Wall s | Decode steps | Tokens/step |
|---:|---:|---:|---:|---:|---:|---:|
| 2K | 632.11 | 30.73 | 3.24 | 7.53 | 69 | 1.86 |
| 4K | 832.73 | 25.58 | 4.92 | 10.05 | 77 | 1.66 |
| 8K | 946.61 | 26.61 | 8.65 | 13.64 | 86 | 1.49 |
| 16K | 1,098.85 | 30.33 | 14.91 | 19.30 | 70 | 1.83 |
| 32K | 1,197.27 | 25.19 | 27.37 | 32.63 | 88 | 1.45 |
| 64K | 1,237.24 | 24.95 | 52.97 | 58.32 | 91 | 1.41 |

## Reading the measurements

- Each K is 1,024 raw tokens from the start of [I promessi sposi](../../../speed-bench/promessi_sposi.txt).
  The native generator prefilled the entire prefix at each size with
  KV reuse disabled. It used greedy decoding, automatic embedded DSpark,
  BF16 expert prefill, 2,048-row chunks and four asynchronous Engram
  readers per shard. The untimed 2K warmup generated one token.
- The [benchmark CSV](result.csv) measures prefill from entry into
  generation through the final prefill callback, including state setup.
  The native kernel log uses a narrower interval. The CSV's
  `first_token_sec` is the additional time from that callback to the
  first emission. The table uses full time to first token from the
  [timing log](timings.log.txt). Wall time includes request teardown.
- `gen_tps` counts all emitted tokens from the end of prefill.
  `gen_tps_ss` measures the remaining 127 tokens from first to last
  emission. The table uses the latter. `kvcache_bytes=0` indicates that
  the generator exported no session snapshot. Live KV still uses memory.
- The 16K prompt took 70 decode steps compared with 86 at 8K.
  Different prefixes produce different continuations and DSpark
  acceptance rates. Treat these as individual observations, with one
  pass per size. This run measures speed only.

## Environment

The N1X used CUDA 13.5.79 and driver 621.47. All 696 [host samples](host.csv)
reported AC power. Free physical RAM reached a minimum of 3.05 GiB.
The monitor sampled elapsed seconds, available bytes, process RSS bytes
and AC status every 250 ms with a 2 GiB stop threshold.
The [GPU samples](gpu.csv) record timestamp, used MiB, SM clock in MHz,
utilization percent and temperature in Celsius once per second.
Peak usage was 98,225 MiB and peak temperature was 78.66 °C.
The median SM clock at 90% or higher GPU utilization was 2,015 MHz.

The release binary used source at `19967618` with the V4.1 change in
`crates/ds4-cli/src/bench.rs`, linked against the existing ARM64 native
objects. Its SHA-256 was
`5a06974a6cee54a00cf2ce47b763baabcefaba096ad5c4629548b622c2bfbf91`.
The [Windows settings](windows-settings.json) preserve the process
overrides used in the measurement.

## Reproduce the workload

Use the fixed `ds4-bench` from this branch. The Windows ARM64 binary
in the original `0.1.6-hvq-n1x` ZIP loaded 1214 hVQ but exited with exception
`0xC0000005` before its first row. Its SHA-256 matched the executable
in that archive, `8d416cc998f710a4c30bcfd20b3a133730dab3483d0dada30fdb80199c212dec`.
The separate launcher HTTP benchmark uses `ds4-server`.
DeepSeek V4.1 requires the native one-shot generator and host
Engram feed. The [benchmark](../../../crates/ds4-cli/src/bench.rs)
now calls that generator directly for V4.1. Other families retain the
session-based sweep.

Build with the [Windows instructions](../../../native/windows/README.md).
Run from the repository root with other model processes stopped, AC
connected and enough free memory. This example uses a fresh process
environment for the benchmark and writes the normalized corpus to a
temporary directory. Set the model directory to the matching
[1214 base GGUF and Engram shards](../../evidence/experiments/deepseek41-1214-spark-2026-12-15.md#artifact).
The raw text path needs no vision sidecar.

Save the following as a Python script or run it in a Python session
from the repository root. Choose a new output filename for each run.

```python
import hashlib, json, os, subprocess, tempfile
from pathlib import Path

model = Path.home() / "models/Baekpica/DeepSeek-V4.1-Flash-1214-VQ-GGUF"
base = model / "DeepSeek-V4.1-Flash-vq8sh14-q4k-mtpnative.gguf"
report = Path("docs/benchmarks/ds41-hvq-n1x-bench-2026-12-18")
env = {k: v for k, v in os.environ.items() if not k.startswith(("DS4_", "DS41_"))}
binary = Path("ds4-bench").resolve()
if os.name == "nt":
    binary = Path("target/n1x/ds4-bench.exe").resolve()
    env["PATH"] = str(Path(env["CUDA_PATH"]) / "bin/arm64") + ";" + env["PATH"]
    env.update(json.loads((report / "windows-settings.json").read_text()))
corpus = Path("speed-bench/promessi_sposi.txt").read_bytes().replace(b"\r\n", b"\n")
assert hashlib.sha256(corpus).hexdigest() == "f53e0d80cb2d4492d24ebd63c7000c397b16ae70f9bf09b3763e5d8323ec209f"
with tempfile.TemporaryDirectory() as tmp:
    prompt = Path(tmp) / "prompt.txt"
    prompt.write_bytes(corpus)
    subprocess.run([
        str(binary), "--cuda", "-m", str(base),
        "--prompt-file", str(prompt), "--ctx-start", "2048",
        "--ctx-max", "65536", "--step-mul", "2", "--gen-tokens", "128",
        "--csv", "ds41-bench-repeat.csv", "--engram-dir", str(model / "deepseek-engram"),
        "--warmup-prefill", "2048",
    ], env=env, check=True)
```

For a Linux GB10 comparison, build the same patched source on GB10
and point `binary` at its executable. The Windows environment file
only applies to N1X. Record the actual arithmetic, chunk size, DSpark
mode, clocks and memory settings on each platform. Match BF16 and
2,048-row chunks when comparing like configurations.

Upstream's [Spark sweep](../../../speed-bench/ds41_spark_sweep.sh)
uses the same book with chat formatting and calibrated byte slices.
The [1214 GB10 serving measurements](../../evidence/experiments/deepseek41-1214-spark-2026-12-15.md#serving)
use a separate retrieval prompt and sampled requests. Neither provides
a matched GB10 baseline for this raw-token sweep.
