# N1X and GB10 serving gap on 1214 hVQ

The [GB10 serving report](../../evidence/experiments/deepseek41-1214-spark-2026-12-15.md#serving)
measured **43.70 tok/s**. The report lists no `--dspark-verify`
override. The default [scheduler](https://github.com/Baekpica/ds4-dfm-rs/blob/9af532d50097f8ca4f8ef81cbb9fc1de81ef83c1/ds4_ds41_draft.inc#L909-L915)
chooses how many of the five draft tokens to verify
each round. Upstream did not publish the width distribution.

| Host and automatic policy | 24,027-token prefill tok/s | Median decode tok/s | Mean arithmetic output tokens |
|---|---:|---:|---:|
| GB10 Linux, published default inferred | 1,828 | 43.70 | 75 |
| N1X Windows, previous | 1,303.8 | 28.75 | 20.0 |
| N1X Windows, adaptive | 1,368.4 | **34.40** | 20.8 |

The [same-binary comparison](adaptive.md) uses the same N1X server for both
policies. The previous policy is closest to upstream. N1X prefill is
the mean of two retrievals per policy. The hosts ran different prompts.
The [standalone sweep](README.md) uses greedy generation. There is no
published matching GB10 result for that workload.

The [greedy width comparison](width.md) isolates a separate cost.
At 8K, moving from three proposals to five saved one verification
round. Target graph kernels took an extra 1.46 s in the 1.51 s
longer decode. These raw novel continuations do not reproduce the
HTTP task mix.

## Verification controls on the earlier N1X build

| Host and verification | 24,027-token prefill tok/s | Median decode tok/s | Mean math output tokens | Wall s for 44 requests | Mean SM MHz |
|---|---:|---:|---:|---:|---:|
| [GB10 Linux, upstream](https://github.com/Baekpica/ds4-dfm-rs/blob/main/docs/evidence/experiments/deepseek41-1214-spark-2026-12-15.md#serving) | 1,828 | 43.7 | 75 | — | — |
| N1X automatic A | 1,134.5 | 28.55 | 19.96 | 63.35 | 2,013 |
| N1X width three A | 1,300.2 | 36.35 | 20.46 | 57.95 | 2,165 |
| N1X width three B | 1,365.6 | 35.80 | 20.46 | 56.16 | 2,157 |
| N1X automatic B | 1,298.0 | 30.15 | 19.96 | 57.44 | 2,100 |

Each N1X row is a fresh process. Local runs used the same 1214 weights,
request hashes, seeds and server binary. Both orders ran on AC.
Clocks varied and OS caches were left intact between runs. CSV runs
`serving`, `fixed3`, `fixed3-b` and `serving-b` follow table order. The clock column
averages the 44 per-request sample means. Width affects decode after
prefill, so the variation in retrieval speed does not establish a
prefill benefit. The [standalone benchmark](README.md) uses raw greedy
novel continuations and has a separate baseline.

All four N1X passes recalled `72519` and passed 24 arithmetic, 12 tool
and eight completion checks each. Sampled answers can change with
verification width even at fixed seeds. These checks are limited to
the fixture.

## Where decode time goes

Pooling both orders gives **29.85 → 36.20 tok/s** for the median
request (+21.3%). The sum of HTTP times fell **120.78 → 114.11 s**
(5.5%). The latter includes prefill and request overhead. Each request
has equal weight in the median, so a large speedup on many short
answers can have a small impact on total time.

| Task across two passes | Median tok/s, auto → three | Sum of request times, s | Verified rounds | Estimated graph replays |
|---|---:|---:|---:|---:|
| Arithmetic (48) | 27.00 → 33.95 | 49.10 → 42.40 | 365 → 344 | 49 → 248 |
| Tool calls (24) | 51.10 → 49.30 | 42.11 → 43.23 | 254 → 326 | 150 → 278 |
| General completions (16) | 27.65 → 30.85 | 29.58 → 28.47 | 315 → 324 | 214 → 292 |

Verification, including waits, accounted for about 68.1 of 83.2
estimated decode seconds in automatic mode. The median per-request
verification time per round fell from 80.95 to 66.75 ms at width
three. Direct rounds fell from 294 to 88, while estimated graph
replays rose from 44% to 82% of verified rounds. Combined graph
capture time fell from 1.68 to 0.78 s. Capture savings alone are
too small to explain the full gain. Width also changes the amount
of work per round and how many tokens it produces. Tool calls needed
28% more verified rounds with the narrower setting.

The width-three runs averaged 5.1% higher SM clocks. Pairing by seed
within each order left 22 of 88 pairs with identical response hashes
and mean clocks within 5% of each other. Their estimated decode time
fell from 18.39 to 16.20 s (11.9%). This subset includes 17 arithmetic
and five general requests. Clock sampling and the small, selected
subset limit causal attribution.

The apparent gap to GB10 shrinks from 31.7% to 17.2% using these
pooled medians. The workload mismatch rules out treating either
percentage as an OS penalty. Arithmetic alone accounts for 24 of
44 requests, and the reported GB10 answers were nearly four times
as long. The GB10 report provides no comparable round timings.

## Isolating the arithmetic effect

All 17 matched arithmetic pairs finished decode faster at width three.
The same 363 output tokens took 11.910 versus 9.496 seconds. The
sum of verified rounds times each request's mean verification time
fell from 10.166 to 7.896 seconds. That accounts for about 94% of
the 2.413 s decode saving on these cases. The other five matched
pairs (general completions) took 0.219 s longer in aggregate.

| Arithmetic, matched within each order | Automatic | Width three |
|---|---:|---:|
| Verified rounds | 134 | 121 |
| Mean verification ms weighted by rounds | 75.87 | 65.25 |
| Direct rounds | 63 | 17 |
| Total capture ms, draft and verify | 295 | 145 |

For the product of round count and mean cost, multiply the difference
in each factor by the average of the other factor across modes. Fewer
rounds account for 0.917 s and lower cost per round for 1.353 s.
The latter includes host waits. Only 0.150 s of capture time changed.
The [investigation plan](plan.md) separates execution from submission,
I/O and waiting time before attributing a platform difference.

To reproduce the subset from [serving.csv](serving.csv), pair A with A
and B with B by seed, require equal response hashes and use
`abs(auto.sm_mhz / fixed.sm_mhz - 1) <= 0.05`. The six arithmetic
matches in A and eleven in B cover 14 distinct seeds. These are
post-hoc observations and need an independent confirmation.


## Control with five proposals

Two additional [width-five runs](fixed5.csv) used the same inputs and
settings after the original four runs. To reproduce, append
`("fixed5", 5)` and `("fixed5-b", 5)` to the loop below. Both passed
all 45 checks. These runs were consecutive, so order remains a
possible confounder.

| Two runs per mode | Automatic | Three | Five |
|---|---:|---:|---:|
| Mean decode-window SM MHz | 2,119 | 2,208 | 2,203 |
| Verified rounds | 934 | 994 | 834 |
| Direct rounds | 294 | 88 | 88 |
| Verification captures | 227 | 88 | 88 |
| Median decode tok/s | 29.85 | 36.20 | 31.35 |
| Arithmetic tok/s | 27.00 | 33.95 | 29.45 |
| Tools tok/s | 51.10 | 49.30 | 57.45 |
| General completions tok/s | 27.65 | 30.85 | 24.10 |
| Total HTTP s for 88 requests | 120.78 | 114.11 | 120.09 |

Both fixed widths had the same number of direct rounds and captures.
For 27 arithmetic pairs with the same response hash and mean clocks
within 5% (three divided by five), width three won 25. Across 529
tokens in each mode, it took **14.59 vs 16.91 s** despite needing 183
verified rounds to five's 163. Verification took 12.10 vs 14.50 s.
This isolates a cost of wider verification on short answers even
when capture counts match. The pairs cover 14 distinct seeds.
On tools, width five reduced total verified rounds from 326 to 220
and decode time from 26.26 to 22.52 s. Keep tool calls in any
scheduler regression suite.

## Power and clock evidence

NVIDIA identifies PCI device [0x2E03](https://docs.nvidia.com/rtx-spark/rtx-spark-porting-guide/latest/gpu-identification.html)
on this machine as the 6,144-core laptop. NVIDIA specifies
[45–80 W for the laptop N1X](https://www.nvidia.com/en-us/products/rtx-spark/specifications/)
and [140 W for the GB10 SoC](https://docs.nvidia.com/dgx/dgx-spark/hardware.html).
These are chip design ratings. The GB10 serving report gives a
300–2,200 MHz range with no wall power or sustained clock samples.

Decode-window means use 250 ms SM samples between estimated first
token (client request start plus server TTFT) and HTTP completion.
Automatic recorded 334 samples, width three 305 and width five 340.
At perfectly linear scaling, moving the automatic run from 2,119 to
2,200 MHz would give about **31.0 tok/s**. This sensitivity estimate
holds work constant. It cannot predict memory, CPU or driver effects.

A second [GPU monitor](power.csv) joined during the first width-five
retrieval. In the two width-five decode windows, 336 samples averaged
57.19 W on the GPU power sensor. Instantaneous draw peaked at 71.4 W.
Software power capping appeared in 37 samples (11.0%). No sampled
decode interval indicated software thermal or hardware slowdown.
The flagged samples averaged 2,295 MHz and the others 2,193 MHz.
Busy periods can both raise clocks and trigger the cap. This does
not estimate lost performance. The monitor's `before` rows cover
short requests up to first token and `recall` covers retrieval prefill.

For whole-system AC context, [HotHardware](https://hothardware.com/reviews/nvidia-dgx-spark-hands-on?page=2)
measured 145–160 W running DeepSeek R1 70B on DGX Spark.
[Signal65](https://signal65.com/wp-content/uploads/2026/03/Signal65-Insights_NVIDIA-DGX-Spark-Platform-Arm-and-NVIDIA-Reinvent-the-Workstation.pdf#page=27)
reported 106–123 W across inference workloads. Neither tested the
published 1214 serving run. Compare wall energy only with aligned
workloads and measurement intervals on both hosts.

## Which platform differences warrant another test?

| Candidate | What we know | How to isolate it |
|---|---|---|
| Expert prefill precision | N1X logged BF16 tensor cores. The [upstream FP8 code](https://github.com/Baekpica/ds4-dfm-rs/blob/9af532d50097f8ca4f8ef81cbb9fc1de81ef83c1/cuda/ds41_vq_prefill_fp8.cuh#L46-L75) enables FP8 for eligible aligned layers. The published GB10 report omits the active layer count. | Run both systems with BF16 first. Then change precision with alignment, chunk size and readers fixed. Check output quality separately. |
| Memory placement | The 105.76 GiB GGUF exceeds the local 96 GiB GPU reservation. [Windows RTX Spark](https://docs.nvidia.com/rtx-spark/rtx-spark-porting-guide/latest/uma/umacuda.html) has dedicated and shared segments with different allocation and page-size policies. Both use local DRAM. [DGX Spark](https://docs.nvidia.com/dgx/dgx-spark-porting-guide/latest/dgx-spark-porting-guide.pdf#page=8) has no fixed carveout. | Trace residency, faults and DRAM traffic during verification. High memory use alone cannot establish paging or its cost. |
| CUDA dispatch | This N1X uses WDDM driver 621.47. GB10 used Linux driver 620.70.10. Both builds target `sm_121a` with CUDA 13.5.79, `-O3`, fast math and MXF4. | Replay identical token IDs and verification widths. Compare GPU event times against host elapsed time and graph launches per step. |
| Libraries and I/O | The [Linux build](https://github.com/Baekpica/ds4-dfm-rs/blob/9af532d50097f8ca4f8ef81cbb9fc1de81ef83c1/Makefile#L52-L77) and [Windows build](../../../native/windows/build.ps1) both link the CUDA driver, runtime and cuBLAS. Windows loads cuBLASLt, mman and pthreadVC3 too. Linux supports [io_uring with pread fallback](https://github.com/Baekpica/ds4-dfm-rs/blob/9af532d50097f8ca4f8ef81cbb9fc1de81ef83c1/crates/ds4-core/src/v41_run.rs#L534-L543). Windows used four asynchronous Engram readers per shard. | Profile library calls and blocked reads on both hosts. [Earlier N1X trials](../ds41-hvq-n1x-1214-2026-12-16/demand.md#results) found no gain from eight readers. |

**Prefill is a separate problem.** In the [earlier aligned N1X comparison](../ds41-hvq-n1x-1214-2026-12-16/serving.md#seeded-requests),
switching BF16 to FP8 raised retrieval from 1,156.2 to 1,554.0 tok/s
with four asynchronous readers. Median decode moved from 27.20 to
28.45 tok/s. Those results used a different build. FP8 changed generated
text in the [corpus trial](../ds41-hvq-n1x-1214-2026-12-16/serving.md#graph-measurements).
The precision change requires a separate accuracy decision.

## Measurement details

The [fixture](../../../native/windows/hvq_serving.py) reconstructs the
published categories. The original GB10 prompts, seeds, per-request
latencies and active kernels are unavailable in the report. The local
runs use one warmup, greedy retrieval, then seeds 1215–1258 at
temperature 1 and a 256-token cap. The eight general checks require a
nonempty answer and normal stop. They do not score correctness.
The server used live KV with no disk store. All scored requests had
zero cached tokens. GB10 used disk KV. Both hosts used a 110,000 MB memory budget
and a 2 GB floor. Free physical RAM on Windows reached 2.80 GiB
across these runs. Upstream reports a minimum of 8.0 GiB available
on Linux. These OS counters use different accounting.

In the [per-request CSV](serving.csv), `verified` counts rounds with at
least one proposal. `graph` counts graph launches for these rounds,
including first launches. Subtract `verify_captures` to estimate replays.
The native [round timers](../../../ds4_ds41_draft.inc) report per-request
averages in milliseconds for verified rounds only and include waits.
`capture_ms` covers both draft and verification graph captures and can
overlap those timers. `decode_ms` is estimated from the rounded server
rate and output count excluding the first token. `sm_mhz` averages the
250 ms GPU samples from the HTTP request interval. `response_hash`
includes reasoning and any generated tool ID. Matching answers can
have different hashes.

The GB10 build used [verified rounds as its step count](https://github.com/Baekpica/ds4-dfm-rs/blob/9af532d50097f8ca4f8ef81cbb9fc1de81ef83c1/crates/ds4-server/src/generate.rs#L3899-L3910)
when speculation ran. That can omit single-token steps. The
[corrected N1X counter](../ds41-hvq-n1x-1214-2026-12-16/steps.md)
counts all output steps. Both versions calculate decode tok/s from
tokens and time independently. The GB10 median of 3.1 tokens per step
measures output per counted round. It cannot identify the verification width.

## Reproduce on Windows

Use Python with `psutil`, the local [1214 files](../../../README.md#2-check-the-four-model-files)
and an idle port 8081. Start from the repository root on AC.
Choose fresh output paths. The measured server SHA-256 was
`5d90f3307c3de222642c04a821580ddd4e6a013e5a4711f02f4ffb09e9d9f337`.

```python
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, "native/windows")
import hvq_serving as s
report = Path("docs/benchmarks/ds41-hvq-n1x-bench-2026-12-18")
options = json.loads((report / "windows-settings.json").read_text())
options["DS41_N1X_GRAPH_IDLE_SEC"] = "60"
args = argparse.Namespace(output=Path("target/bench-1214-dec18/serving"),
                          model_dir=s.bench.DEFAULT_DIR, port=8081,
                          action="serving", chunk=2048, minutes=0)
for tag, width in (("serving", None), ("fixed3", 3), ("fixed3-b", 3), ("serving-b", None)):
    args.output = Path("target/bench-1214-dec18") / tag
    s.bench.run(args, workload=s.serving, overrides=options, track_power=True,
                gpu_interval_ms=250, verify_width=width)
```

## Conclusion

**The adaptive scheduler improved all three N1X task medians.**
The [earlier fixed-width tests](decode.md#full-serving-results) favored
three proposals on the mixed workload and two on arithmetic.

**The platform contribution remains unknown.**
The [upstream report](../../evidence/experiments/deepseek41-1214-spark-2026-12-15.md#serving)
identifies the model hashes, source revision, build, CUDA and driver
versions, and task mix. It omits the exact prompts and seeds, active
prefill precision, sustained clocks and power, kernel timings, graph
reuse and Engram waits. With arithmetic answers averaging about 20
tokens here and 75 on GB10, the two medians cannot tell us how much
time Windows, hardware or a particular library adds.

The [investigation plan](plan.md) starts with work we can do on N1X.
Compare an upstream build with only the Windows compatibility changes
against the tuned fork. For identical token sequences, measure GPU
kernel time, effective memory bandwidth and gaps between launches.
Correlate those gaps with driver calls and Engram waits. To quantify
the remaining platform difference, run the same revision, requests
and precision on GB10 and compare milliseconds per emitted token.
Separating the OS contribution would also require holding hardware
constant.
