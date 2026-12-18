# Windows N1X 1214 hVQ Q4_K decode trial

**Keep the fixed-shape kernel opt-in.** In automatic mode both 8K pairs
saved a little over 1% of decode time. The 2K result reversed with run
order. Two continuations provide limited evidence for general serving.

## End-to-end decode

[Eight fresh processes](q4k-runs.csv) used one executable. Each processed
both prefixes with no KV reuse, on AC, with Nsight off. The fixed setting
verifies one proposal at a time. Automatic mode picks its width at runtime.
Pooled rates divide 254 timed transitions by the two requests' total
decode seconds per cell. Positive percentages indicate less elapsed time
with the new kernel.

| DSpark | Prefix | Control tok/s | Fixed kernel tok/s | Control first | Control last |
|---|---:|---:|---:|---:|---:|
| Automatic | 2K | 37.37 | 38.27 | +6.84% | −2.50% |
| Automatic | 8K | 29.84 | 30.23 | +1.11% | +1.48% |
| One proposal | 2K | 35.49 | 37.34 | +8.43% | +1.16% |
| One proposal | 8K | 27.94 | 30.32 | +13.51% | +1.28% |

Keep the slow first control in the totals. At 8K it took 49.1 ms per
verification versus 41.1 ms in the final control, with identical
acceptance counts and mean SM clocks of 2,251 and 2,239 MHz. That
variance exceeds the isolated savings. The 13.51% result is a poor
estimate of the kernel effect. Automatic 8K means differed by at most
9 MHz within a pair, and the scheduler took 86 or 87 steps. Minimum
available RAM across the eight processes was 4.29 GiB.

## GPU clocks

No clock lock was requested. GPU 0 reported a maximum SM clock of
3,003 MHz. From the first through last output token, 243 samples
at 250 ms intervals ranged from 1,904 to 2,333 MHz with a median
of **2,255 MHz**. The driver indicated software power capping in
11 samples and software thermal slowdown in zero. Peak sampled
decode temperature was 77.66 °C.

An additional independent 250 ms sampler covered the last six
processes, starting with the first fixed-kernel test. All 177 samples
during decode reported P0. The active clock event mask was `0x400`
in 172 samples (reliability policy) and `0x004` in five (software
power cap), using CUDA 13.5 `nvml.h` and driver 621.47. The CSV
records these separately under `limit_samples`, `reliability` and
`sw_power_limit`. A zero sample count means no coverage. This
second sampler changes monitoring overhead between the first two
and last six processes. The reverse pairs have the same monitoring
on both sides. These snapshots cannot establish a sustained
3,003 MHz operating point or explain a throughput gap to GB10.

```powershell
nvidia-smi -i 0 --query-gpu=timestamp,pstate,clocks.sm,clocks_event_reasons.active,utilization.gpu,temperature.gpu,power.draw --format=csv,nounits -lms 250
```

## Correctness and dispatch

All 16 timed requests matched the [plain baseline](width.md) on
every prompt ID and all 128 greedy tokens. A separate Nsight Systems
trace also matched. Within the first-to-last token windows the fixed
kernel ran 7,040 times at 2K and 10,252 times at 8K. Of these, 6,560
and 9,772 launches respectively had a graph ID. The trace kept
general launches for ineligible cases. Its timings are excluded.

The logit file is reopened per request. With one proposal the retained
file has only the 8K prompt's first decision. For a stronger check,
repeat with `--no-dspark` and `DS41_GEN_LOGITS` for both settings.
The two additional processes matched on both greedy continuations.
The retained 8K file matched byte for byte across 128 rows of
129,280 FP32 values, SHA-256
`e1999fcff5c0ef4ff7cb538ea01a065fb07508ca561652d3d9cc10f596493891`.
This covers these inputs and arithmetic modes. It does not measure
accuracy on a broader task suite.

## What changed

The [automatic trace](scheduler.md#common-verification-widths)
pointed to three Q4_K projection shapes in short target batches.
The [Windows kernel](../../../cuda/ds41_q4k.cuh) makes the matrix
dimensions, group count and warp split compile-time constants. It
extracts adjacent six-bit scales and minima together, keeping the
original weight format, warp reductions, accumulation order and
rounding. The fixed shapes use the same shared-memory tiles as the
general kernel. Stage weights are independent of the preceding
graph node. The programmatic dependency wait still precedes reads
of the live activation.

| Projection | Input × output per group | Groups | Warps per row | Rows eligible with the switch on |
|---|---:|---:|---:|---|
| Query A | 5120 × 1280 | 1 | 8 | 1–8 |
| Output A | 4096 × 1024 | 8 | 1 | 1, 2, 6–8 |
| Output B | 8192 × 5120 | 1 | 2 | 1–3, 5–8 |

Only contiguous stage launches can use these specializations. The
pipeline path, other shapes and non-Windows builds retain the general
implementation. Set `DS41_N1X_Q4K_STAGE=1` before starting a rebuilt
process. Leaving it unset or setting it to `0` selects the control.

## Isolated measurements

[Four runs and all 24 cases](q4k-stage.csv) used the first 12 layers
of the local 1214 hVQ GGUF, with deterministic FP32 activations.
The [test](../../../tests/test_ds41_q4k_stage.cu) compares every
output byte to the regular stage kernel with BF16 rounding both
enabled and disabled. It also checks dispatch and runs with synthetic
packed weights. All comparisons passed, including the widths excluded
from dispatch.

| Projection | Rows | Control µs | Fixed µs | Median time saved | Range across runs |
|---|---:|---:|---:|---:|---:|
| Query A | 1 | 16.38 | 14.90 | 7.79% | 7.74 to 8.95% |
| Query A | 2 | 19.62 | 15.57 | 20.77% | 18.69 to 21.20% |
| Output A | 1 | 78.81 | 78.19 | 1.01% | −1.21 to 1.49% |
| Output A | 2 | 85.62 | 80.56 | 4.11% | 2.89 to 5.52% |
| Output B | 1 | 96.66 | 95.03 | 0.96% | 0.70 to 2.66% |
| Output B | 2 | 102.65 | 99.51 | 2.89% | 1.03 to 4.26% |

One pass times six CUDA graph replays of 12 rotating weight sets
per kernel, with rounding enabled. After three warmup pairs the test
alternates launch order over 20 pairs. Times are medians of the four
per-run medians. Savings use the median paired ratio within each run,
then the median across runs. The first two runs determined the width
filter. In the two repeats, the one-row Output A result changed sign.
At four rows, Output A and B cost 10.54% and 2.19% more at the median
and use the original route.

The one-row Output A control used 44 registers per thread with no
spills. The specialization used 34. Its 18.87 MB of packed weights
alone take 78.64 µs at an illustrative 240 GB/s. That is close to
the measured 78.81 µs. Caching and overlapping reads affect the
comparison. The register saving gave little additional throughput
at this width.

## Reproduction

Build the test in an ARM64 Visual Studio developer shell with CUDA
13.5 and its ARM64 runtime on PATH. Run from the repository root.

```powershell
nvcc -O3 '-gencode=arch=compute_121a,code=sm_121a' --use_fast_math -std=c++20 `
    '-Xcompiler=/O2,/MD,/Zc:preprocessor,/bigobj' -lineinfo --ptxas-options=-v `
    tests/test_ds41_q4k_stage.cu -o target/check-q4k.exe
.\target\check-q4k.exe 1
```

For the measured replay pass `20` and a directory as the two arguments.
Each of `attn_q_a.bin`, `attn_output_a.bin` and `attn_output_b.bin` is
the concatenation of raw `blk.i.<name>.weight` tensor payloads from
the [benchmark GGUF](README.md), layers 0 through 11, without file
alignment padding. Q4_K uses 144 bytes per 256 weights. No weights or
raw logits are included here.

Use the [width runner](../../../native/windows/hvq_width.py) command,
[settings](windows-settings.json) and LF-normalized corpus. Run each
case in a fresh process with the same rebuilt benchmark. The runner
clears inherited `DS41_*` variables, so set the switch in the child
environment after loading the settings. Warm up 2,048 tokens, then
measure 2,048 and 8,192 tokens with multiplier 4 and 128 generated tokens.
For the fixed test add `--dspark-verify 1` and set `DS41_GEN_LOGITS` to
a distinct local binary file. For automatic mode omit both. Run fixed
then automatic with the switch off, then fixed and automatic with it
on. Repeat those four commands in reverse. Keep tracing separate.

Benchmark SHA-256
`cb85af0f48c180e58e3700c09d69fff42d79eb8c9964e240dfee573046a2706c`.
