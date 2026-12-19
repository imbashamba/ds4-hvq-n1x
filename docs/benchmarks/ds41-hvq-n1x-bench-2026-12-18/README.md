# Standalone ds4-bench on RTX Spark N1X

DeepSeek V4.1 Flash 1214 hVQ on Windows 11 ARM64. The release build
completed all six sizes in **164.58 seconds** with loading and warmup.
The [sampled HTTP results](adaptive.md) and [GB10 comparison](gap.md)
use different workloads. This standalone sweep uses greedy generation.

| Input | Prefill tok/s | Steady decode tok/s | First token | Total time |
|---|---:|---:|---:|---:|
| 2K | 648.98 | 30.04 | 3.16 s | 7.58 s |
| 4K | 850.38 | 28.34 | 4.82 s | 9.50 s |
| 8K | 1,036.10 | 26.68 | 7.91 s | 12.86 s |
| 16K | 1,166.52 | 31.60 | 14.05 s | 18.36 s |
| 32K | 1,207.55 | 25.20 | 27.14 s | 32.37 s |
| 64K | 1,222.83 | 24.90 | 53.59 s | 58.90 s |

[Raw results](release-results.csv) · [Timing and step counts](release-timing.txt) · [Earlier sweep](result.csv)

## Reading the measurements

- Each K is 1,024 raw tokens from the start of [I promessi sposi](../../../speed-bench/promessi_sposi.txt).
  The native generator prefilled the entire prefix at each size with
  KV reuse disabled. It used greedy decoding, automatic embedded DSpark,
  BF16 expert prefill, 2,048-row chunks and four asynchronous Engram
  readers per shard. The untimed 2K warmup generated one token.
- The [benchmark CSV](release-results.csv) measures prefill from entry into
  generation through the final prefill callback, including state setup.
  The native kernel log uses a narrower interval. The CSV's
  `first_token_sec` is the additional time from that callback to the
  first emission. The table uses full time to first token from the
  [timing log](release-timing.txt). Wall time includes request teardown.
- `gen_tps` counts all emitted tokens from the end of prefill.
  `gen_tps_ss` measures the remaining 127 tokens from first to last
  emission. The table uses the latter. `kvcache_bytes=0` indicates that
  the generator exported no session snapshot. Live KV still uses memory.
- The 16K prompt took 67 decode steps compared with 85 at 8K.
  Different prefixes produce different continuations and DSpark
  acceptance rates. Treat these as individual observations, with one
  pass per size. This run measures speed only.

## Environment

Windows ARM64, CUDA 13.5.79 and driver 621.47. The run requested
3,003 MHz on GPU 0. [GPU samples](release-gpu.csv) at 250 ms intervals
show a median SM clock of 2,099 MHz at 90% or higher utilization.
Columns are timestamp, used MiB, SM MHz, utilization percent, temperature
in Celsius, active clock limit mask and watts. The [host samples](release-host.csv)
show AC throughout and a minimum of 4.33 GiB available.
The measured executable SHA-256 was
`60c367ba6b62ec6d513f0ff003bd1ff9b69e76dbbeca36e46eb5f90f0a89b9cc`.

## Reproduce the workload

Use the [V4.1 benchmark](../../../crates/ds4-cli/src/bench.rs) from this
release. The launcher’s HTTP benchmark runs a different workload.
The [clock commands](adaptive.md#reproduce) apply to both tests.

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
    env.update(DS41_N1X_Q4K_PIPE="1", DS41_N1X_FP8_PAIR="1", DS41_N1X_ADAPTIVE="1", DS41_N1X_GRAPH_IDLE_SEC="60")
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
