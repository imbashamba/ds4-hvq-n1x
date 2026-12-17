# DeepSeek V4.1 Flash 1214 hVQ on Windows ARM64

On December 16, 2026, one RTX Spark N1X running `da5ff387` completed a
32-point full-prefill sweep and a separate two-hour endurance test.
The sweep averaged **675.70 prefill and 19.51 decode tokens/s**. Long
prompts spent most of their time waiting for the first token. All 798
endurance requests completed without a reported error.

## N1X and GB10

![Prefill, decode and first-token latency on N1X and GB10](throughput.svg)

The [N1X sweep](sweep.csv) matched all 32 rendered prompt lengths in
both GB10 archives, totaling 1,091,005 input tokens with zero KV reuse.
Each row below uses the mean over the 32 points. For GB10 take the
median of three such means per metric. N1X has one pass.

| Platform and model | Prefill tok/s | Decode tok/s | First token s | Wall s | Tokens/step |
|---|---:|---:|---:|---:|---:|
| N1X Windows ARM64, 1214 hVQ | 675.70 | 19.51 | 50.90 | 57.41 | 1.71 |
| GB10 Linux, [1017 hVQ](../ds41-hvq-spark-64k-2026-11-12-dense/README.md) | 1,662.18 | 32.52 | 20.36 | 24.27 | 2.10 |
| GB10 Linux, [VQ + code GR](../ds41-spark-64k-2026-10-13/README.md) | 1,039.65 | 38.17 | 33.12 | 36.52 | 2.55 |

The [step audit](steps.md) corrected the N1X mean from 2.36 to 1.71.
The original server omitted single-token rounds from the denominator.
The raw CSVs preserve those readings. The GB10 step counts have not been
audited and may use different accounting. Throughput and latency are unchanged.

The N1X run averaged 59.3% lower prefill and 40.0% lower decode throughput
than the archived 1017 hVQ runs. This comparison cannot isolate the
effect of Windows versus Linux. The GPU, model revision, engine build,
driver, cache state and prefill kernels all changed. The separate
[1214 GB10 report](../../evidence/experiments/deepseek41-1214-spark-2026-12-15.md#serving)
records a 24,027-token recall and 44 sampled requests on the same model.
Those workloads have different prompts and decoding settings.
The [N1X reproduction](serving.md) matches the retrieval length and
request mix with fixed local inputs. It also tests FP8 and Engram
readers separately on the same novel excerpt.
The [CUDA graph comparison](graphs.md) separates direct verification,
first launches and replays on repeated short requests.
The [follow-up trials](graph-reuse.md) measure verification width changes
and retaining a workspace between requests. The [launcher comparison](graph-reuse.md#combined-launcher-defaults)
tests guarded reuse and Engram prefetch together on 18 requests.
The [VQ verification trial](verification.md) measures shared BF16
inputs in isolated CUDA kernels and a 17-request server workload.
The [grouping comparison](verification.md#grouped-verification-on-n1x)
tests parallel expert grouping and staged down projections on 48 requests.
The [short-context indexer trial](indexer.md) checks a direct visible
index fill against the scored path through both compression cutoffs.
The [shared selector](indexer.md#parallel-block-and-token-selection)
uses a common tie rule for blocks and tokens and checks 8K, 32K and
64K against the previous server.
The [streaming trial](stream.md) measures client-visible gaps and checks
the tool-call fix at seven token budgets, including a mid-call disconnect.
The [BF16 prefill trials](prefill.md) compare weight layouts and
overlapping the next prompt block's Engram reads with GPU work.
The [cached-turn trials](prefill.md#adaptive-sizing) measure temporary
buffer sizes from exact resend through 2,048 new tokens.
The [startup trials](startup.md) compare a short warmup and queued
weight reads from process launch to the first useful 8K token.
The [attention reuse trial](attention.md) covers a 512 MiB pair,
low-memory release, idle expiry and short-to-long transitions.
The [text admission check](admission.md) covers cold and cached requests,
cold fallback and a 262K context sizing estimate.
The [DSpark verification study](pricing.md) compares predicted batch
costs with measured decode times in both run orders.
The [untraced comparison](pricing.md#follow-up-without-diagnostics)
tests the same cost adjustment with HTTP token IDs and reversed prompts.
The [guarded recovery trial](recovery.md) checks a one-time correction
after repeated single-token rounds across 16 cold launches.
The [Engram demand trace](demand.md) compares four and eight readers,
cache hits, host waits and volume reads across 72 requests.
The [message prefix comparison](message.md) measures first-token
latency after changing the requested file, instructions and tool schema.
The [clock comparison](prefill.md#gpu-clocks-on-full-appends) checks
64 full appends after short and full turns. A [2,100 MHz repeat](prefill.md#temporary-2100-mhz-target)
adds 32 full appends with closely matched sustained clocks.

Each pair below gives N1X 1214 first and the GB10 1017 hVQ median second.
The nominal sizes refer to target lengths before tokenization.

| Target | Actual tokens | Prefill tok/s | Decode tok/s | First token s | Wall s |
|---|---:|---:|---:|---:|---:|
| 2K | 2,149 | 546.6 / 1,291.1 | 18.1 / 34.9 | 3.94 / 1.67 | 10.98 / 5.32 |
| 8K | 8,449 | 716.5 / 1,621.8 | 20.0 / 31.1 | 11.81 / 5.22 | 18.19 / 9.31 |
| 16K | 16,546 | 700.8 / 1,716.6 | 22.0 / 35.5 | 23.63 / 9.66 | 29.42 / 13.25 |
| 32K | 32,749 | 659.8 / 1,672.8 | 18.9 / 32.3 | 49.68 / 19.61 | 56.39 / 23.55 |
| 48K | 49,440 | 665.9 / 1,615.9 | 19.4 / 30.3 | 74.30 / 30.64 | 80.86 / 34.85 |
| 64K | 66,608 | 661.6 / 1,646.8 | 19.3 / 30.8 | 100.74 / 40.51 | 107.32 / 44.66 |

### What the timings suggest

- **Prefill.** At 64K, 100.74 of 107.32 seconds elapsed before the
  first token. N1X used BF16 expert prefill with 1,024-row chunks for
  memory headroom. The GB10 build used 2,048 rows and
  [FP8 expert kernels](../../evidence/campaigns/2026-11/deepseek41-optimization-2026-11-12.md).
  [Earlier N1X comparisons](../../evidence/experiments/n1x-1214-session.md#precision-comparison)
  found faster FP8 prefill with more numerical drift at 16K.
- **Decode.** The [Windows trace](sweep.json) averaged 94.36 ms per
  speculative round with at least one draft, including 85.67 ms in
  verification. N1X accepted 0.943 draft tokens per round. The archived
  [GB10 1017 runs](../ds41-hvq-spark-64k-2026-11-12-dense/receipt.json)
  took 59.18 ms per whole round and accepted 0.987 tokens (medians).
  The 1214 Spark report has no equivalent timing breakdown.
- **Engram.** The dispatch gap averaged 32.57 ms across 1,624 verification
  graphs. The engine divides preparation time by a different count, which
  includes 598 additional single-token graphs when the scheduler skipped
  verification. Weighting each request by all its graphs gives 27.89 ms
  of Engram preparation and 0.55 ms of launch time across 2,222 graphs.
  The earlier 28.46 ms estimate weighted those averages by verification
  graphs alone. Neither average measures the time saved by overlapping I/O.

## Two-hour run

One server stayed up for 7,215.45 seconds of workload after 21.88 s
of startup. The [request log](soak.csv) contains 49 full cycles and
one final cycle that reached the time limit before its calibration
and long prompt. There were 6,863,355 prompt tokens, including 3,038,385
cached, and 47,621 generated tokens. An earlier attempt stopped after
six cycles without a completion record. Its measurements are excluded.

| Workload | Requests or sessions | Median wall s | p95 wall s | Check |
|---|---:|---:|---:|---|
| 8,291-token retrieval | 50 | 8.72 | 8.83 | All returned 72519 |
| Exact resend | 50 | 0.55 | 0.64 | Same answer, all 8,291 tokens reused each time |
| Five-turn coding session | 50 | 26.60 | 27.20 | Rejected edit, retry, test command and final run ID |
| 32K full prefill and decode | 25 | 55.31 | 58.42 | All outputs matched the sweep SHA-256 |
| 64K full prefill and decode | 24 | 104.10 | 107.71 | All outputs matched the sweep SHA-256 |

The [HTTP fixture](../../../native/windows/hvq_session.py) simulates
OpenCode tools in memory. It never executes generated code. The two
Python prompts and prose request test repeatability at a 128-token
limit. All 100 arithmetic replies reached 41 but included the working
despite the integer-only instruction. These checks measure serving
stability and selected task behavior, not general coding accuracy.

Median 64K wall time was 105.32 s in hour one and 103.74 s in hour
two (12 requests each). Median 32K time went from 56.42 to 55.20 s.
The [15-minute windows](soak.json) show process private memory medians
of 107.16–107.20 GiB. Host free memory stayed above 4.83 GiB, GPU
memory peaked at 98,248 MiB and temperature peaked at 78.01 °C.
Both server logs reported that CUDA skipped a host registration for
lack of memory during startup. Both processes reached readiness and
completed their workloads. Neither triggered the 2 GiB stop threshold.

## Reproduction

Use the [1214 files](../../evidence/experiments/deepseek41-1214-spark-2026-12-15.md#artifact)
with the Windows ARM64 Rust/CUDA release. This run used CUDA 13.5 and
driver 621.47. With Python, psutil and nvidia-smi available, run from
the repository root with the GPU and port 8081 free. Use a new output
directory for each run. The [driver](../../../native/windows/hvq_benchmark.py)
starts and stops its own server and samples free RAM every 250 ms and
GPU telemetry once per second. Generate the reports on the same host
and time zone as the run.

```powershell
python native/windows/hvq_benchmark.py sweep target/hvq-sweep
python native/windows/hvq_benchmark_report.py target/hvq-sweep
python native/windows/hvq_benchmark.py soak target/hvq-soak --minutes 120
python native/windows/hvq_benchmark_report.py target/hvq-soak
```

The sweep follows [ds41_spark_sweep.sh](../../../speed-bench/ds41_spark_sweep.sh).
Normalize the corpus to LF before slicing. The first 8,192 bytes yielded
2,512 tokens. Start the measured text at byte 262,144 and increase
the target by 2,048 tokens each step. Use one serial sequence, greedy
decoding, automatic DSpark, no reasoning and up to 128 output tokens.
At 58K the model stopped after 85 tokens. The other 31 prompts reached
128. Windows retained OS caches. The Linux benchmark cleared caches
between runs. The [report script](../../../native/windows/hvq_benchmark_report.py)
uses server timings for throughput and client elapsed time for wall
time. Percentiles use nearest rank for p95.
