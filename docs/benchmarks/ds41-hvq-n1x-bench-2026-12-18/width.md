# 1214 hVQ verification cost on RTX Spark N1X

**Keep automatic DSpark for general use.** On these two greedy
continuations the wider verifier did too much GPU work for the few
extra drafts it accepted. At 8K, verifying five proposals saved one
round over verifying three, but each target graph took about 22 ms
longer. The [sampled HTTP tests](gap.md) still favor five for tools and
three for short arithmetic answers.

This experiment isolates a local cost on Windows. Assigning any
fraction of the gap to the published GB10 rate of 43.7 tok/s requires
the [same workload on GB10](plan.md). The two prompts also end at
different places in the book, so their continuations and acceptance
rates differ.

## Equal-output comparison

Each row summarizes six fresh processes. Decode runs from the first
through the last of 128 greedy tokens, for 127 timed transitions.
The rates are medians with ranges. Time per token pools all six runs.
SM clocks are means of per-request averages.

| Prefix | DSpark | Median tok/s (range) | ms/token | Steps | SM MHz |
|---|---|---:|---:|---:|---:|
| 2K | Off | 32.28 (26.15–33.32) | 32.02 | 128 | 2,273 |
| 2K | Three | 37.75 (33.81–38.00) | 27.02 | 47 | 2,246 |
| 2K | Five | 29.52 (26.06–30.29) | 34.78 | 45 | 2,198 |
| 2K | Automatic | 38.85 (37.53–39.47) | 25.81 | 57 | 2,221 |
| 8K | Off | 32.07 (29.06–33.34) | 31.77 | 128 | 2,275 |
| 8K | Three | 25.06 (21.86–25.55) | 40.93 | 71 | 2,260 |
| 8K | Five | 19.07 (17.22–19.64) | 53.07 | 70 | 2,234 |
| 8K | Automatic | 30.23 (29.66–31.16) | 32.93 | 85–87 | 2,265 |

**Automatic saved 19.4% against plain decode at 2K.** At 8K it took
3.7% longer in total, losing five of six pairs. That difference is
small compared with the spread of the plain runs. Avoid choosing a
mode by prompt length from these two passages.

The paired differences below are milliseconds saved per 128-token
reply. A negative value means the change took longer. Forward order
was off, three, five, automatic. Reverse order ran those modes backwards.
The batch stopped after the second forward plain run and resumed
with the next case. All 24 timed runs are included. The slowest plain
2K result was that second forward run at 2,020 MHz.

| Change | Prefix | 1F | 1R | 2F | 2R | 3F | 3R |
|---|---|---:|---:|---:|---:|---:|---:|
| Off → automatic | 2K | 732 | 570 | 1,568 | 664 | 535 | 658 |
| Off → automatic | 8K | 284 | −266 | −43 | −326 | −286 | −252 |
| Three → automatic | 2K | 539 | 110 | 54 | 87 | 27 | 103 |
| Three → automatic | 8K | 1,724 | 896 | 825 | 976 | 792 | 883 |
| Five → three | 2K | 1,116 | 840 | 987 | 899 | 1,148 | 921 |
| Five → three | 8K | 1,566 | 1,496 | 1,506 | 1,493 | 1,628 | 1,558 |

All runs used AC power. Across the timed processes, available host
memory reached a minimum of 3.97 GiB. The 830 decode samples at 250 ms
averaged 63.0 W on the GPU sensor. Software power capping appeared in
22 samples and software thermal slowdown in none. Peak sampled decode
temperature was 77.84 °C. The GPU sensor excludes other system power.

## Verification cost and acceptance

At each fixed width, every request had **one direct verification and
one verification graph capture**. At 8K, three proposals required 71
rounds of four target rows (284 rows). Five required 70 rounds of six
rows (420 rows). The wider setting increased the work by 48% to save
one round. Each mode repeated the same acceptance histogram across all
six runs. The last round can accept more tokens than fit the output cap.

At 8K, mean verification time grew from 64.17 to 87.05 ms per round.
Multiplying the native averages by their round counts gives 27.335 vs
36.561 seconds across six processes. That 9.226 s difference tracks
the 9.246 s increase in total decode time. Combined graph capture time
grew by only 26 ms across all six. The native timers include waits and
rounding, so the trace below checks the GPU contribution independently.

Automatic verification traded extra rounds for smaller batches. The
[scheduler](../../../ds4_ds41_draft.inc) can choose zero proposals
**after** running the drafter. That happened on 15/342 steps at 2K
and 212/519 at 8K. At 8K, 8.26 of 25.10 seconds fell outside the
reported nonzero-width round timers. This includes single-token
target work, drafts and gaps. It cannot all be saved by skipping drafts.

The [live pause trial](scheduler.md#pausing-before-draft-launch)
saved 1.33% across four passages, with a regression in reverse order.
The [earlier replay](../ds41-hvq-n1x-1214-2026-12-16/verification.md#stopping-drafts-after-misses)
found that permanently disabling drafts after two misses would have
needed 33.78 tok/s on prose, above this run's 8K plain median.

## Where the extra GPU time went

Two additional Nsight Systems runs used the same binary, prompts and
settings. At 8K, both ran at nearly the same mean SM clock (2,179 vs
2,184 MHz). The extra 1,515 ms at five proposals breaks down into
1,461 ms more target graph kernel activity, 26 ms more GPU activity
outside those kernels and 28 ms more time without recorded GPU work.

| Prefix | Proposals | Decode ms | GPU active ms | Target graph kernels ms | Uncovered ms | Median target graph ms |
|---|---:|---:|---:|---:|---:|---:|
| 2K | 3 | 3,484 | 3,286 | 2,857 | 198 | 62.2 |
| 2K | 5 | 4,380 | 4,146 | 3,708 | 233 | 84.1 |
| 8K | 3 | 5,200 | 4,963 | 4,356 | 237 | 62.3 |
| 8K | 5 | 6,715 | 6,450 | 5,817 | 264 | 84.4 |

In the 8K verification graphs, **1,076 ms of the 1,461 ms increase**
came from intervals occupied exclusively by VQ or Q4_K kernels.
VQ alone grew by 737 ms and Q4_K alone by 340 ms. The combined figure
also includes intervals when they overlap each other. Their individual
kernel durations show where to profile next.

| Target kernel at 8K | Calls per graph, 3 / 5 | Median µs, 3 / 5 |
|---|---:|---:|
| `v41_vq_gu_persist_n_kernel` | 40 / 40 | 420 / 597 |
| `v41_vq_dn_persist_n_kernel` | 40 / 40 | 378 / 468 |
| `v41_q4k_gemv1_stage_kernel` | 168 / 169 | 38 / 55 |
| `v41_q4k_gemv1_pipe_kernel` | 160 / 159 | 67 / 87 |

The two persistent VQ kernels ran the same number of times per graph.
Each launch handled a wider batch and took longer. Summing raw kernel
durations would double count overlap. The [timeline CSV](width-traces.csv)
takes the union of kernel, copy and memset intervals clipped to first
and last token emission. It counts target graph kernel time as a subset.
Subtracting the union of all other target kernels isolates the exclusive
time for a family. These durations measure activity. Estimating achievable savings or
memory bandwidth requires separate measurements.

The profiler grouped nodes by graph and launch correlation ID. Target
graphs had over 1,000 kernels and one argmax per row. Draft graphs had
under 300 kernels. One direct target round per request falls outside
the target graph subset. The graph medians span first to last kernel.
At 8K the exposed portions of CUDA graph instantiation and launch calls
grew by only 3.1 and 8.4 ms respectively. Those calls can overlap other
work and are already included in the uncovered time.

Each width has one trace. At 8K the software power cap was active
in 9/20 samples at three proposals and 24/26 at five. Use unprofiled
passes for throughput. Profiling can affect timing and power capping.
The maximum distance from each host emission boundary to the nearest
GPU argmax completion was 1.13 ms. Neither trace reported dropped
events. Unified Memory tracing was unavailable on this device, so these
data cannot identify page faults.

## Engram waits and an automatic scheduling outlier

Five separate diagnostic processes logged both layer waits with
`DS41_N1X_IO_TRACE=1`. The automatic repeat was added after observing
the slow first 8K run. All 62 requests across the experiment matched
the prompt and output IDs of their respective plain controls. This
checks parity on two greedy continuations only.

| 8K mode | tok/s | Target blocks | Target rows | Total host wait ms | p95 wait per block ms |
|---|---:|---:|---:|---:|---:|
| Off | 31.77 | 127 | 127 | 150 | 1.74 |
| Three | 25.05 | 71 | 284 | 242 | 4.18 |
| Five | 19.30 | 70 | 420 | 309 | 5.50 |
| Automatic | 17.77 | 71 | 385 | 268 | 5.95 |
| Automatic repeat | 29.68 | 87 | 155 | 123 | 2.42 |

At 8K the extra 66 ms of summed Engram waits at width five is small
beside the 1,509 ms increase in decode time over width three. These
waits can overlap GPU execution. Their contribution to elapsed time
cannot be isolated by adding them to the GPU trace.

In the slow automatic run, 577 ms elapsed between the starts of
Engram blocks 9 and 10. Block 9 logged only 1.87 ms waiting for rows.
Starting at block 14, all 58 remaining blocks used six target rows
each. The repeat used only 155 rows in total. Even removing the full
577 ms leaves a 2.29 s difference. On the repeat the 2K case also
changed, from 57 to 77 steps and 38.74 to 31.27 tok/s.

The [scheduler](../../../ds4_ds41_draft.inc) learns costs from elapsed
time. A [controlled timing experiment](scheduler.md#effect-of-an-early-timing-outlier)
reproduced the 58-round streak by changing one recorded cost. The
interval between worker starts includes other activity and cannot
identify the cost recorded in this original run.

In [width.csv](width.csv), `block_rows` lists the target row counts
in order, excluding prompt prefill. `interval_block` is the one-based
index preceding the longest interval between worker starts.
`interval_wait_ms` sums the two host waits for that block.

## Reproduce

The [Windows build](../../../native/windows/README.md) used source
`5e08b96c` plus the [benchmark changes](../../../crates/ds4-cli/src/bench.rs)
in this report. The measured executable SHA-256 was
`6c3b573453111772a891ee17755aa1c4a2c238bb866befc08ff89d0baabe682f`.
The test used Windows 11 ARM64, the 6,144-core RTX Spark N1X,
CUDA 13.5.79, driver 621.47, Nsight Systems 2026.5.2 and the local
[1214 hVQ weights and Engram shards](../../evidence/experiments/deepseek41-1214-spark-2026-12-15.md#artifact).
The [settings](windows-settings.json) select flat BF16 expert prefill,
2,048-row chunks and four asynchronous readers per shard.

Use a rebuilt `ds4-bench.exe`, Python with `psutil`, AC power, fresh
output paths and no other model jobs. The [runner](../../../native/windows/hvq_width.py)
uses the [normalized novel](README.md#reproduce-the-workload), a 2K
warmup and full 2K then 8K prefills with no KV reuse. Each process
writes its command and settings. Use `--bench` for an alternate executable
and `--model-dir` for an alternate location. Omit `--nsys` or `--io` to
skip the corresponding diagnostic runs.

```powershell
$nsys = (Get-Command nsys.exe).Source
python native/windows/hvq_width.py target/width-repeat --nsys $nsys --io
python native/windows/hvq_width_report.py target/width-repeat target/width-summary
```

The [analysis](../../../native/windows/hvq_width_report.py) checks both
token arrays against the first plain run and verifies the commands,
settings, binary hash, clocks, AC, available memory and steady rate.
The [per-request CSV](width.csv) stores SHA-256 over little-endian
signed 32-bit token IDs. Keep the raw `--token-log` JSONL local.
Prompt and output IDs can be decoded back into text.

For a GB10 control, use the [portable command](README.md#reproduce-the-workload)
from the same revision with `--ctx-max 8192 --step-mul 4` and a fresh
`--token-log` file per process. Use `--no-dspark`, `--dspark-verify 3`,
`--dspark-verify 5`, then no width flag. Reverse the order and repeat
the block three times. Compare prompt IDs, output IDs and work counts
before comparing the GPU intervals. The [sampled HTTP fixture](plan.md#portable-serving-client)
is a separate comparison.
