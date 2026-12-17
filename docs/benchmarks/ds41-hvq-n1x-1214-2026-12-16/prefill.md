# 1214 hVQ BF16 prefill on N1X

## Weight alignment with four asynchronous Engram readers

**Keep the flat weight layout as the launcher default.** Streaming alignment
reduced the mean wait for the first token on both 24K inputs. Startup
cost more in both orders and the 8K result changed direction.

[Each pass](layout.csv) started a fresh process. Times are seconds.
The 8K retrieval, 24K retrieval and novel columns show time to first token.
The last column includes startup and the sum of all six HTTP durations.

| Layout | Ready | 8K | 24K | Novel | Novel decode tok/s | Total |
|---|---:|---:|---:|---:|---:|---:|
| Flat A | 21.35 | 8.09 | 18.95 | 27.90 | 23.7 | 90.09 |
| Aligned A | 34.38 | 10.54 | 17.86 | 26.10 | 24.2 | 104.94 |
| Aligned B | 24.16 | 7.87 | 18.38 | 25.81 | 23.8 | 89.81 |
| Flat B | 21.85 | 8.30 | 18.77 | 27.61 | 25.0 | 90.33 |

Compared with flat BF16, alignment saved an average 0.73 seconds on
the 24,027-token ledger and 1.80 seconds on the 24,651-token novel.
It added 7.67 seconds to mean startup. The two aligned starts differed
by 10.23 seconds. With two observations per arm and uncontrolled OS
caches and GPU clocks, treat this as a workload-specific comparison.
The launcher already accepts `DS41_N1X_STREAM_VQ=1` for long sessions.

### Power and correctness checks

On December 17, 2026 we discarded a run affected by unstable power and
repeated all four passes. Windows reported external power connected
on all 768 samples at roughly 0.5-second intervals. This records the
connection status. It cannot detect voltage fluctuations. No builds
ran during the timed retry. Available host RAM stayed above 4.39 GiB.
The regular executable had SHA-256 prefix `a09b13233348`.

The [runner](../../../native/windows/hvq_prefill.py) uses automatic
DSpark, four asynchronous readers per shard, 2,048-row chunks and
per-token traces. All 40 traced expert layers reported FP8 disabled.
Each process answered a warmup, retrieved `72519` from 8,291 tokens,
answered an exact resend with all 8,291 tokens cached, retrieved
`72519` from 24,027 tokens and ran the novel calibration and continuation.
All other prompts had zero prefix hits. Prompt and emitted token hashes
matched across the four passes, including the 128-token continuation.

The continuation hash starts with `879b42ee` here. The earlier
[1,024-row measurements](trace.csv) used a different chunk size and
produced `2a9f821a` in BF16. Keep chunk size fixed when checking
whether a layout or reader change preserves output.


## Fetch the next block's first Engram layer

**Windows hVQ can now prefetch the first Engram layer of the next
prompt block while the GPU finishes the current block.** The N1X hVQ
launcher enables this by default.
The [Rust feed](../../../crates/ds4-core/src/v41_run.rs) reuses its
existing worker and a single buffer. It verifies the block position,
length and token IDs before copying the prefetched rows. A same-length
edit that changes tokens takes the ordinary read path. This changes
when the rows are fetched and leaves BF16 arithmetic unchanged.

The [four-pass comparison](prefetch.csv) used the same new executable
(SHA-256 prefix `657efc704c48`) in both arms. We kept the flat layout,
enabled Engram I/O timing in both arms and changed only
`DS41_N1X_PREFETCH` in off, on, on, off order. All 714 AC samples
reported connected. The input and output tokens matched across the
four passes and the layout comparison above.

| Input | Off A / B (s) | On A / B (s) | Mean TTFT change |
|---|---:|---:|---:|
| 8,291-token retrieval | 9.13 / 8.20 | 7.56 / 7.61 | 12.4% faster |
| Exact resend | 0.252 / 0.249 | 0.345 / 0.329 | 87 ms slower |
| 24,027-token retrieval | 18.66 / 19.12 | 17.63 / 17.74 | 6.4% faster |
| 24,651-token novel | 27.58 / 27.49 | 21.73 / 21.44 | 21.6% faster |

On the novel all 12 transitions per pass used the next block's rows.
The sum of timed host calls fell from 7.09 to 0.65 s. The CSV's
`feed_ms` includes declarations, preparation and waits for blocks
larger than six tokens. The worker still reads both layers. Most of the
old wait now overlaps GPU work. No reads were prefetched on exact
resend. Novel decode averaged 24.15 tok/s off and 22.65 tok/s on.
The feature only schedules prefill work. Two passes cannot establish
a decode effect. Mean time for all six requests fell from 69.12 to
61.76 s. Minimum free RAM across the four runs was 5.11 GiB.

The [edited ledger and tool checks](edits.csv) used 1,024 rows and
`DS41_N1X_PREFIX=1` for both runs. Editing the tracking number reused
7,168 tokens, returned `36942` and kept that answer on a follow-up.
The five simulated OpenCode turns checked the rejected edit, retry,
test command and final run ID through 17,414 tokens. All prompt and
output tokens matched. They took 28.24 s off and 22.35 s on in
one pair. This pair checks correctness and does not control run order.

### 64K continuation

The [64K pair](long.csv) used the same binary and four readers with
1,024-row blocks, first with prefetch on and then off. Each run read
66,608 prompt tokens with no prefix hits. Prompt and emitted token IDs
matched, and both 128-token continuations matched the output from the
[December 16 sweep](sweep.csv). All 916 AC samples reported connected.
Available RAM reached a minimum of 4.14 GiB and reported GPU memory
peaked at 98,197 MiB.

| Prefetch | TTFT (s) | Prefill tok/s | Decode tok/s | Feed (s) | Hits | Mean MHz |
|---|---:|---:|---:|---:|---:|---:|
| On | 75.66 | 881.1 | 23.1 | 0.34 | 65/65 | 1,957 |
| Off | 80.90 | 824.0 | 23.2 | 17.52 | 0/65 | 1,846 |

Time to first token fell by 5.25 s (6.5%) in this pair. The GPU clock
also averaged 6% higher with prefetch on. Run order and clocks could
account for some of the difference. Feed timing measures host work
that can overlap GPU execution. The historical synchronous run took
100.74 s at 661.6 tok/s with a different executable and reader settings.

### Controlling prefetch

Set `$env:DS41_N1X_PREFETCH='0'` and restart `ds41f-1214-hVQ`
to use the previous schedule. Remove the override and restart to
restore the launcher default. Direct launches need asynchronous
fetch and `DS41_N1X_PREFETCH=1`. The existing
`DS41_FEED_NO_PREFETCH` override still disables next-block reads.


## Sizing temporary buffers for cached turns

On a KV hit the model may need only a few more rows of prefill. The
old [generation path](../../../ds4_ds41_draft.inc) sized its temporary
tensors from the full prompt, up to the prefill chunk size, and cleared
every layer's sliding window for that allocation. Three OpenCode turns
with 17K prompts needed just 24, 14 and 21 new tokens.

The [Windows sizing logic](../../../ds4_ds41_kvreuse.inc) uses the
read-only checkpoint hint to round the remaining work up to a multiple
of 64 rows, bounded by the original capacity. A full hit keeps at least
one tile for verification. Only greedy text on a native feed qualifies.
The engine preserves the context size, chunk boundaries, admission
estimate and pinned feed. It rechecks the actual restore before the
first forward pass. If the remaining rows no longer fit, it discards
the small state and allocates for cold prefill. The [host test](../../../tests/test_ds41_graph_feed.c)
covers all 8,193 prefix lengths of an 8,192-token prompt, stale hints,
zero restored tokens and a failed fallback allocation.

### Why round up

The [first experiment](suffix64.csv) used 64 temporary rows for hits
with up to 64 new tokens. Anything larger kept the original allocation.
Across two passes per arm, six qualifying requests fell from 7.89 to
5.43 s on average. A 65-token append still requested 2,048 rows and
took 0.965 s against 0.887 s in the baseline. This motivated testing
the next multiple of 64 instead of keeping a fixed cutoff. The runner
can reconstruct the first report from the archived build
(`60cc8a90c641`) and its logs.

### Adaptive sizing

The [four-pass comparison](suffix.csv) used the same release executable
(`6f81287068e3`) with sizing off, on, on and off. The N1X Windows hVQ
launcher now enables adaptive sizing. Set `$env:DS41_N1X_SUFFIX='0'`
and restart the profile to disable it.

| Workload | Original A / B (s) | Adaptive A / B (s) | Mean wall time change |
|---|---:|---:|---:|
| All 16 measured requests | 42.548 / 43.057 | 38.801 / 39.009 | −9.1% |
| 11 with smaller allocations | 14.034 / 13.863 | 9.789 / 9.759 | −29.9% |
| Exact ledger resend | 0.595 / 0.591 | 0.221 / 0.223 | −62.6% |
| Append 64 tokens | 0.918 / 0.914 | 0.489 / 0.495 | −46.3% |
| Append 65 tokens | 0.932 / 0.918 | 0.524 / 0.512 | −44.0% |
| Append 1,025 tokens | 2.005 / 2.010 | 1.909 / 1.914 | −4.8% |
| Append 2,048 tokens | 3.144 / 3.153 | 3.293 / 3.341 | +5.4% |
| OpenCode retry, test and summary | 5.601 / 5.457 | 4.167 / 4.140 | −24.9% |

The rows overlap. Every request with a smaller allocation improved in
both orders. A full 2,048-token append kept the original capacity and
was slower in both orders. This control followed several smaller
allocations. The experiment cannot separate allocator history, clock
variation and other causes of this slowdown. The
[follow-up](#gpu-clocks-on-full-appends) repeats the full append
after different preceding requests.

On the last three OpenCode turns, mean time to first token fell from
740 to 520 ms per turn. Combined allocation time fell from 211 to
22 ms per pass. The measured restore took 4.5 and 6.4 ms respectively.
The estimated base state shrank by 1,413 MiB per turn. The mean of
the two sampled private-memory peaks during these three turns dropped
from 110,931 to 109,375 MiB. The whole-run GPU peak stayed close to
98,217 MiB because cold requests still need full allocations. The
allocation timer alone explains only part of the wall-time gain.

All prompt and emitted token IDs matched across all four runs, including
278 output tokens per pass with warmup. The full 129,280-value FP32
first-token vector matched byte for byte on each request. This check
does not compare all speculative logits. Both settings retrieved the
edited number `36942` and returned the correct tool run ID. All 1,070
AC samples showed connected. Mean GPU clocks were 2,085 and 1,989 MHz
off and 2,040 and 2,029 MHz on. Two runs per setting on one system
measure this workload only.

The trial uses a changed tracking number, an exact resend, a short
follow-up, seven appends and the five-turn OpenCode session. Both arms
enable `DS41_N1X_PREFIX=1` to exercise an edited ledger. This extra
checkpoint is independent of normal turn reuse. The only experimental
variable is `DS41_N1X_SUFFIX`. Each comparison uses automatic DSpark,
four asynchronous readers per shard, Engram prefetch, guarded graph
reuse and 2,048-row chunks. Times exclude startup and one warmup.

The CSV records three host timers. Allocation includes the checkpoint
hint, restore includes the checkpoint copy, and prefill includes the
forward pass and checkpoint save. The timers exclude pinned feed setup,
draft initialization, token tracing, HTTP work and teardown. The
`state_bytes` column estimates the base state using the admission
formulas for row buffers and KV storage. It excludes lazy Engram buffers,
index scratch and backend allocations. The private-memory columns use
250 ms samples inside each HTTP interval. Short requests can miss a
peak or have no samples. The whole-run memory columns include cold
prefill and model load.

## GPU clocks on full appends

**Clock speed alone looks unlikely to explain the slowdown.** Across
64 full appends, the original 5.4% gap narrowed to 2.0% and 2.4% in
two fresh comparisons. Later clocks were slightly lower with adaptive
sizing. Early clocks were higher. The measurements do not establish
how much of the difference came from GPU clocks.

The original four full appends provided only three GPU readings per
request. In the two slower requests, one reading 0.48 or 0.59 s after
the HTTP call began showed 741 or 949 MHz and 4% or 32% utilization.
The low clocks coincided with low activity. A single early reading
cannot tell whether the GPU slowed the request or was waiting for it.

We repeated the ledger with eight full 2,048-token appends per process.
The sequence of new token counts was 1,025, 2,048, 2,048, 64, 2,048,
2,048, then the same sequence again. Each pair of full appends tests
both a transition from a smaller prompt and a consecutive full append.
With adaptive sizing enabled, 1,025 tokens use 1,088 rows and 64 tokens
use 64 rows. **Every full append uses the same 2,048-row allocation in
both modes.** The prompt grows to 26,897 tokens. Compare each request
with the same position in the other arm to keep the context fixed.

The [one-second run](transitions.csv) and the [100 ms run](transitions-fast.csv)
each used four fresh processes in off, on, on, off order with the
installed server (`6f81287068e3`). The finer run also logged host
setup time. Both runs used automatic clocks and unchanged power limits.

For each full append, the runner groups GPU readings from the first
second of the HTTP request and then from one second until the reported
time to first token. The CSV labels these windows `early` and `late`.
The interval starts at the logged completion time minus client wall
time. This approximates the server timeline. It includes CPU work.
`min_mhz` and `max_mhz` span both windows up to the first token.
Repeated readings can show the same driver counter, so individual
samples cannot establish each kernel's clock speed.

| GPU sampling | Sizing | Wall (s) | First second (MHz) | Later (MHz) | Later GPU use | Later temperature (°C) | Allocation (ms) | Prefill (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 s | Original | 3.228 | 1,587 | 2,239 | 95.8% | 71.4 | 60.8 | 2,624.7 |
| 1 s | Adaptive | 3.294 | 1,639 | 2,231 | 94.9% | 72.7 | 68.7 | 2,658.3 |
| 100 ms | Original | 3.244 | 1,483 | 2,238 | 95.7% | 73.0 | 66.6 | 2,619.5 |
| 100 ms | Adaptive | 3.322 | 1,571 | 2,222 | 95.6% | 73.0 | 82.9 | 2,666.6 |

Each cell averages 16 requests, weighting the per-request means equally.
The finer run captured 873 readings through the first token of these
32 requests. Of the 78 ms mean wall-time difference, 16 ms came from
the state allocation interval, 47 ms from prefill and 12 ms from time
after the first token. The remaining 3 ms includes restore and other
setup. Host feed opening, mount and seeding took at most 0.2 ms per
full append. This breakdown locates delays. It cannot isolate the cost
of allocator behavior, memory traffic or clock changes.

| Preceding append | Full appends per arm per comparison | Wall increase at 1 s | Wall increase at 100 ms |
|---|---:|---:|---:|
| 1,025 tokens | 4 | 3.27% | 3.16% |
| 64 tokens | 4 | 2.26% | 1.31% |
| 2,048 tokens | 8 | 1.29% | 2.56% |

The penalty persisted on consecutive full appends. The repeatable
1,025-token transition warrants inspecting the allocation and first
layers, including the cost of returning to larger buffers. We cannot
infer a size-switch cost from these rows alone.

The complete 16-request workload still took less time with adaptive
sizing. Mean wall time fell from 42.61 to 41.28 s in the first comparison
and from 42.54 to 41.42 s in the second. The prompt IDs, output IDs
and first-token FP32 logits matched for all 17 requests including
warmup across the eight passes. All 2,172 AC samples were connected.

### Temporary 2,100 MHz target

The [clock-controlled repeat](transitions-locked.csv) used the same
server, settings, prompts and 100 ms sampling as the finer comparison.
The N1X reported **2,034–2,099 MHz** over 931 samples through the first
token on 32 full appends. The automatic run covered 689–2,496 MHz.
The target narrowed the range without fixing every sample at one value.

| Sizing | Full append A / B (s) | Mean (s) | First second (MHz) | Later (MHz) | Allocation (ms) | Prefill (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Original | 3.375 / 3.459 | 3.417 | 2,091 | 2,079 | 77.3 | 2,824.7 |
| Adaptive | 3.453 / 3.415 | 3.434 | 2,089 | 2,079 | 88.6 | 2,838.3 |

The full-append difference fell from 78 ms (2.4%) under automatic
clocks to 17 ms (0.5%). Adaptive sizing was 78 ms slower in pair A
and 44 ms faster in pair B, with 9 of 16 matched requests slower.
Even the 1,025-to-2,048 transition narrowed to 0.4%. The result is
consistent with clock variation contributing to the earlier gap.
Run order, available memory and temperature also varied. With two
processes per setting, the remaining difference is inconclusive.
Both settings took longer on full appends at the lower clock target.
Keep automatic clocks for normal use.

The first baseline retrieval took 9.831 s versus 7.174–7.290 s on
the other passes. Excluding warmup and both ledger requests, the
14 cached turns took 34.684 and 35.547 s with original sizing versus
33.531 and 33.204 s with adaptive sizing, **5.0% less time** on average.
All 68 requests matched the automatic run on prompt IDs, emitted IDs
and first-token FP32 logits. Minimum free host memory was 4.48 GiB
and all 1,117 power readings showed AC connected. An earlier attempt
hit the memory guard before any full append and was excluded.

For this repeat an administrator applied
`nvidia-smi -i 0 --lock-gpu-clocks=2100,2100` to GPU 0 before the
100 ms command below, using a fresh output directory. A separate
helper ran `nvidia-smi -i 0 --reset-gpu-clocks` on exit with a six-minute
timeout. The benchmark runner itself only observes clocks. The driver
returned to automatic clocks after the comparison.

## Attention window clearing order

**Keep clearing each layer's window immediately after allocation.**
The [four-pass trial](clears.csv) measured the alternative of allocating
all 40 windows and then queuing all 40 fills on the same stream. Both
builds zeroed the entire ring and its temporary rows before use. The
original and candidate used the same CUDA objects and BF16 settings.

| Order | Total A / B (s) | Allocation A / B (ms) | Mean cached turns (s) | Mean full append (s) |
|---|---:|---:|---:|---:|
| Immediate | 41.186 / 40.245 | 716 / 1,121 | 31.500 | 3.244 |
| Queued together | 40.977 / 41.055 | 880 / 735 | 31.765 | 3.283 |

Total and allocation sum 16 requests per pass, excluding warmup.
The cached column sums 14 requests after both ledger prompts. The
last column averages 16 full appends per build. Mean measured allocation
fell 111 ms per pass (12.1%), while prefill took 128 ms longer and wall
time rose 301 ms (0.7%). Wall time improved in A and regressed in B.
Later full-append clocks averaged 2,243 versus 2,221 MHz. Allocation
timers include host work and may end before GPU fills complete.
The experiment gives no consistent end-to-end benefit.

For this comparison run the 100 ms `transitions` workload with
`DS41_N1X_SUFFIX=1` in **both** builds. Use the runner's `next-a`
and `next-b` cases in separate build directories. The CSV identifies
each binary by SHA-256. Pass order was original A, queued A, queued B,
original B with automatic clocks. All 68 requests matched on prompt IDs,
emitted IDs and first-token FP32 logits. The four runs had at least
4.82 GiB free host RAM and all 1,069 AC samples showed connected.
An earlier partial baseline stopped at the memory guard and was excluded.

The final build (`1d24a6007b5c`) keeps immediate clearing and shares
the window length calculation with the reusable workspace. The
[boundary test](../../../tests/test_ds41_generate_boundary.c) checks
dirty storage and a short last window. All 38 cases passed under
AddressSanitizer and UndefinedBehaviorSanitizer. A separate live
`suffix` replay matched [the adaptive reference](suffix.csv) on
all 17 requests, including 278 output tokens, the first-token logits,
cached counts and state sizes through the OpenCode session.

## Layer costs on long prompts

**The feed-forward half took 55–57% of prefill.** These are averages of
two [instrumented passes](layer-times.csv) with 2,048-row blocks, flat
BF16, four readers, Engram prefetch, adaptive suffix sizing and shared
VQ verification inputs. Both workloads used automatic DSpark.

| Prompt | New tokens | Blocks | Prefill ms | Attention side ms | Feed-forward side ms | KV only ms | Other ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ledger recall | 24,027 | 12 | 17,160 | 7,592 | 9,494 | 36 | 39 |
| OpenCode edit | 16,624 | 9 | 12,043 | 5,180 | 6,817 | 26 | 20 |

Figures round independently. The edit restored 517 tokens of a 17,141-token
prompt. Each nonfinal block runs layers 0–19 and builds only the keys
and values at layer 20. The final block runs all 40 layers. The attention
side includes Engram, input mixing and the attention residual. Layer 0
can include pending embedding work. The second interval includes mixing,
routing, the shared and routed experts and the final residual. Remaining
time includes block preparation, logging and the output head. The timers
measure elapsed host time through GPU completion at each boundary.

Layer 14 had the most expensive attention side among layers 0–19,
averaging 52.4 ms per visit on recall and 48.4 ms on the edit. It handles
both Engram and global KV. Measured host feed work and waits across
the entire prompt averaged just 12.5 and 64.0 ms respectively. Those
figures overlap the intervals above and exclude GPU work on Engram.
The feed-forward cost was spread across layers. Mean times per visit
for layers 0–19 ranged from 33.4 to 43.6 ms on recall and 32.5 to
41.0 ms on the edit.

### Synchronizing less often

**Keep the existing per-layer waits.** The experimental block mode
kept the first layer checkpoint and block completion checks, skipping
the intermediate layer waits and progress messages on prefill blocks
of 64 tokens or more. Total wall time increased in both orders, by
0.18 and 0.21 seconds. This is a small effect with automatic clocks.
The [VQ scheduler](../../../cuda/ds41_vq_prefill.cuh) still reads
the selected experts back to the CPU for a stable sort in every layer,
so work cannot queue through the entire block.

| Mode | 24K first token s | 17K first token s | Six requests prefill s | Six requests wall s |
|---|---:|---:|---:|---:|
| Layer | 17.431 | 12.196 | 31.388 | 38.208 |
| Trace | 17.501 | 12.391 | 31.543 | 38.516 |
| Block | 17.447 | 12.247 | 31.433 | 38.404 |

[Six fresh servers](layers.csv) ran layer, trace, block, then the reverse.
Each column averages the two passes per mode. Totals exclude startup
and the 24-token warmup. Trace adds a GPU wait after attention and logs
both intervals. Prefill averaged 0.5% longer with tracing. Treat that
difference as an estimate of measurement overhead with run-to-run noise.

The isolated executable had SHA-256 prefix `47d9fbcde626`.
All 42 requests including warmups matched the installed server
(`efc6d85b4e1c`) on prompt IDs, cached counts, emitted IDs and the full
first-token logits. All recall answers were `72519` and the five-turn
tool checks passed each time. This checks parity on these inputs only.
All 1,555 power samples showed AC connected. Minimum available RAM
was 4.69 GiB and peak GPU use was 98,230 MiB.

The benchmark uses `DS41_N1X_PREFILL_SYNC=trace` for timing and
`DS41_N1X_PREFILL_SYNC=block` for the experimental comparison.
Leaving it unset keeps normal synchronization. The existing full
profiler takes precedence over block mode.

After these timed passes, the two shared-expert call sites were
consolidated in `v41_shared_expert`. A separate ARM64 build
(`19425f22c910`) matched the installed server on the same seven requests
with normal waits. Under AddressSanitizer and UndefinedBehaviorSanitizer,
the [MoE fork tests](../../../tests/ds41_moe_fork_gate.py) passed 136
cases and the [generation tests](../../../tests/ds41_generate_boundary_gate.py)
passed 38. The separate run checks correctness only.

## BF16 prefill on flat hVQ weights

The GGUF stores 1,152 matrices per layer. Exactly half of their
bitstreams start on a 16-byte boundary and half start eight bytes
later. The existing register kernel tested for 16-byte alignment across
the entire layer. The flat layout therefore took the tile path on all
40 layers.

Two rounds of 64 columns move 24 bytes per weight row. The kernel
can load that segment in three 8-byte transfers. We use this shape
for both 12-bit and 13-bit flat layers. The L2 prefetch hint rounds
down to a 16-byte boundary inside the payload. Data loads keep their
original addresses. Aligned 12-bit layers still use four rounds and
FP8 still requires 16-byte alignment. The launcher uses BF16 and reads
the original GGUF in place.

On this N1X, 39 layers passed the device and alignment checks. Layer 2
remained on the tile kernel. The CUDA code checks eligibility at runtime
for each layer. Both kernels accumulate the same 16-column groups with
a fresh zero and a separate FP32 addition. The CPU sort and fixed
pick-order reduction are unchanged.

### Expert timings

The [instrumented passes](experts.csv) split the feed-forward half
into [per-layer stages](expert-times.csv). Times are milliseconds
summed over one request per mode. The timers drain the stream at
kernel boundaries. Read includes host buffer allocation and the
routing readback after a separate wait. Setup includes metadata,
scratch growth, uploads and first-use work. Other includes mixing,
router compute, the initial wait, logging and the final residual.

| Stage | 24K tile | 24K register | 17K tile | 17K register |
|---|---:|---:|---:|---:|
| Read | 43 | 48 | 32 | 33 |
| Stable sort | 7 | 8 | 5 | 5 |
| Setup | 182 | 130 | 18 | 20 |
| Gather | 384 | 387 | 256 | 256 |
| Gate | 2,179 | 1,902 | 1,641 | 1,369 |
| Up and SwiGLU | 2,329 | 1,961 | 1,748 | 1,411 |
| Down | 2,183 | 2,012 | 1,631 | 1,435 |
| Reduce | 309 | 311 | 210 | 210 |
| Shared expert | 633 | 625 | 426 | 437 |
| Other | 1,276 | 1,281 | 842 | 843 |
| Total feed-forward | 9,525 | 8,666 | 6,809 | 6,019 |

The routed projections together saved 815 ms on recall and 806 ms
on the edit. On full 2,048-row blocks across those requests, the
same three stages took 18.3% less time on the 12-bit layers and
10.7% less on the eligible 13-bit layers. The CPU sort took under
8 ms per long request. All figures include instrumentation overhead.

### Server comparison

[Four fresh servers](flat-1.csv) ran the tile path, the new path twice,
then the tile path again. Detailed stage timers were off. Each server
answered one warmup, a 24,027-token retrieval and five OpenCode turns.
The edit restored 517 of 17,141 prompt tokens. The table reports
means in seconds over two passes per mode.

| Metric | Tile | Register | Reduction |
|---|---:|---:|---:|
| Recall first token | 17.467 | 16.667 | 4.6% |
| Read first token | 1.160 | 0.932 | 19.7% |
| Edit first token | 12.213 | 11.442 | 6.3% |
| Three cached turns, wall | 4.119 | 4.017 | 2.5% |
| Six requests, prefill | 31.418 | 29.481 | 6.2% |
| Six requests, wall | 38.313 | 36.388 | 5.0% |
| Startup, warmup and six requests | 62.641 | 60.566 | 3.3% |

Wall time improved in both orders. The first pair took 38.36 and
36.45 seconds. The reverse pair took 36.32 and 38.27 seconds. The
new path also ran at slightly lower mean SM clocks in both pairs
(2,188 versus 2,194 MHz and 2,106 versus 2,130 MHz). All 1,019 AC
samples showed connected power. Free RAM stayed above 4.6 GiB.
Peak reported GPU use rose from 98,226 to 98,233 MiB.

All 42 requests including warmups across the two profiles and four
timed runs matched the installed reference (`efc6d85b4e1c`) on prompt
IDs, emitted IDs, cached counts and full first-token FP32 logits.
All six passes used the same candidate build (`bcea4e6bb36b`), four
asynchronous Engram readers, prefetch, adaptive buffer sizing, guarded
graph reuse and VQ verification staging.

### Retrieval and prose cross-check

The [archived prompt mix](flat-corpus.csv) used the same two orders.
All prompt, emitted-token and continuation hashes matched the
[previous prefetch comparison](prefetch.csv). Full first-token logits
matched across all four new runs. The 8K and 24K retrievals returned
`72519`. The novel continuation contained 128 tokens.

| First-token latency or total time | Tile, s | Register, s |
|---|---:|---:|
| First 8K retrieval | 6.968 | 7.573 |
| Exact 8K resend | 0.053 | 0.050 |
| 24K retrieval | 17.521 | 16.816 |
| 24K novel | 21.410 | 20.309 |
| All six HTTP requests | 58.913 | 57.417 |
| Including server startup | 80.568 | 80.818 |

HTTP wall time fell 2.5%. The first 8K retrieval was 8.7% slower
on average and lost both pairs. The first layer of that prompt took
0.2 and 1.0 seconds on the tile path and 1.0 and 1.4 seconds on the new
path. The two new-path servers also averaged lower GPU clocks
(1,963 and 1,921 MHz versus 2,108 and 2,039 MHz). Including one
24.89-second start, the new-path runs were 0.3% slower end to end.
The kernel first runs after readiness, so these measurements do not
establish a causal effect on loading time.

### First and repeat 8K retrieval

A [second comparison](flat-8k.csv) ran register, tile, tile, register
with the [stage timers](flat-8k-times.csv) enabled. Each server answered
two 8,291-token ledger prompts. A short arithmetic prompt displaced
the preceding conversation before each retrieval. All eight retrievals
had zero cached tokens. The following exact resends each reused 8,291.
Every prompt, output and first-token logit row matched the corpus run.

| Metric | Tile first | Register first | Tile repeat | Register repeat |
|---|---:|---:|---:|---:|
| First token, s | 6.298 | 6.681 | 6.188 | 5.887 |
| Gate, up and down, ms | 2,430 | 2,090 | 2,473 | 2,111 |
| First block layer 0 setup, ms | 83 | 527 | 0.07 | 0.06 |

The projections got faster in both cases. The repeat retrieval improved in
both orders, reducing mean first-token latency by 4.9%. First-use results were
mixed. On one new-path run, layer 0 setup alone took 966 ms, then
63 microseconds on the repeat. On the other, the first retrieval
completed in 5.94 seconds. The first large block grows the routing
and expert buffers. The timer combines allocation, metadata and
transfers, so the exact cause of this variation remains open.

The [CUDA test](../../../tests/test_ds41_vq_flat.cu) compared 817
token/expert pairs per width on real matrices from layers 0 and 14.
Counts from 1 to 129 exercised both sides of the 32-token and 128-token
work item boundaries. Gate, up, SwiGLU and down outputs matched across
71,111,680 bytes. These checks cover numerical parity on the tested
inputs. They do not measure broader task accuracy.

### Reproduce the expert tests

Use an ARM64 Visual Studio developer shell. Rebuild the CUDA object
and server before running. Use a fresh directory for each comparison.

```powershell
pwsh -NoProfile -File native/windows/build.ps1
nvcc -O3 -arch=sm_121a --use_fast_math -std=c++20 -Icuda -Xcompiler="/O2,/MD,/Zc:preprocessor,/bigobj" -D_CRT_SECURE_NO_WARNINGS tests/test_ds41_vq_flat.cu -o target/n1x/test_ds41_vq_flat.exe
python native/windows/hvq_verify.py --check-flat
python native/windows/hvq_prefill.py experts target/hvq-experts
python native/windows/hvq_prefill.py flat-1 target/hvq-register
python native/windows/hvq_prefill.py flat-corpus target/hvq-register-corpus
python native/windows/hvq_prefill.py flat-8k target/hvq-register-8k
```

The [busy-first experiment](expert-order.md) also checked whether
reordering independent work items helps the register kernel.

The Windows 1214 hVQ launcher sets `DS41_N1X_FLAT_MMA=1`. Set
`$env:DS41_N1X_FLAT_MMA='0'` before launch to restore the tile kernel
on flat weights. For isolated measurements, `flat-12` and `flat-13`
select one weight width at a time. This changes the transfer shape
without changing model files or enabling FP8.

## Allocation and full appends

The [request timings](append-cost.csv) and [layer measurements](append-cost-layers.csv)
repeat the [clock experiment](#gpu-clocks-on-full-appends) on ARM64 build
`bb0d249b4951`. Four fresh processes ran fixed, adaptive, adaptive,
fixed with register-direct BF16, packed expert scratch and 100 ms GPU
sampling. Each process made 17 requests including eight 2,048-token
appends. Their token IDs and first-token logits matched the earlier
100 ms run. All 1,061 power samples indicated AC.

Each column averages 16 full appends. Times are in milliseconds.

| Phase | Fixed rows | Adaptive rows |
|---|---:|---:|
| Previous request teardown | 220.9 | 164.0 |
| Open pinned Engram feed | 2.83 | 2.36 |
| Device allocation and bookkeeping | 57.83 | 72.77 |
| Pin group positions | 0.066 | 0.054 |
| Submit window clears | 0.78 | 0.93 |
| Layer 0 | 51.63 | 52.12 |
| Layers 1–39 | 2,458.44 | 2,483.51 |
| Entire prefill | 2,518.05 | 2,543.32 |
| First token | 2,737.08 | 2,782.66 |
| Release current state and draft | 216.77 | 233.47 |
| Entire HTTP request | 3,103.81 | 3,166.25 |

The phase totals overlap. Previous teardown belongs to the preceding
request. It includes saving the turn, releasing the generation state
and closing the Engram feed. The device estimate subtracts image flags,
host pinning and clear calls from state allocation. These are elapsed
host times. The mode adds no GPU fences. A clear can finish during a
later operation, and release can wait on pending GPU work.

| Previous append | Full appends per mode | Fixed wall, ms | Adaptive wall, ms | Fixed / adaptive layer 0, ms |
|---|---:|---:|---:|---:|
| 1,025 | 4 | 3,083 | 3,161 | 51.39 / 51.95 |
| 64 | 4 | 3,109 | 3,178 | 51.21 / 52.29 |
| 2,048 | 8 | 3,112 | 3,163 | 51.97 / 52.13 |

The full append penalty persisted after consecutive full appends.
Layer 0 contributed less than 1 ms on average. Allocation, later
layers and current teardown accounted for most of the 62 ms gap.
Later clocks averaged 2,233 and 2,221 MHz. These observations locate
the waits without establishing why they varied between runs.

Keep adaptive sizing enabled. The resend, followup and four smaller
appends together fell from 7.104 to 5.196 seconds. All 17 requests
fell from 43.907 to 41.707 seconds, or 5.01%. Both pairs improved.
Including startup, time fell from 65.317 to 63.087 seconds. Minimum
free RAM was 5.00 and 5.06 GiB. Peak GPU use was 98,222 and 98,221 MiB.

```powershell
python native/windows/hvq_prefill.py append-cost target/hvq-append-cost --gpu-interval-ms 100
```

## Reusing the attention query buffer

The sparse attention kernel consumes the query before the attention
output projection and the feed-forward network run. Seven temporary
tensors can then use disjoint regions of that allocation. They hold
the attention output, the routed expert output, four shared expert
intermediates and the combined result. The shared expert's side stream
starts after attention and rejoins before the next query. Draft towers
keep their own storage. No weights, precision or reductions change.

The 1214 query has 64 heads of 512 floats each. The seven outputs
need four rows of 5,120 floats and three of 2,304 per token. That uses
214 MiB of a 256 MiB query tensor at 2,048 rows, avoiding 214 MiB of
separate allocations. At 64 rows the saving is 6.69 MiB. Smaller
capacities, shapes that cannot fit and widths that would misalign the
views keep independent storage. The serving memory estimate uses the
same guard as the allocator.

The [request comparison](query-cost.csv) repeated all 17 requests
with adaptive sizing enabled on both sides. The four processes used
build `b70a3580183f` in separate, reused, reused, separate order.
Each full append rendered the same 2,048 rows. The [layer timings](query-cost-layers.csv)
used the original GPU fences. Each column averages 16 full appends.

| Milliseconds per full append | Separate | Reused |
|---|---:|---:|
| Device allocation and bookkeeping | 100.06 | 91.12 |
| Layer 0 | 51.71 | 51.92 |
| Entire prefill | 2,544.22 | 2,537.52 |
| First token | 2,782.17 | 2,744.90 |
| State and draft release | 224.57 | 198.62 |
| HTTP request | 3,160.63 | 3,091.38 |

The full appends took 2.19% less wall time. Later GPU clocks averaged
2,228 and 2,212 MHz. The 17-request mix improved in both orders,
from 41.695 and 41.141 seconds to 40.537 and 40.565 seconds. Mean HTTP
time fell 2.09%. Including startup it fell 1.44%. Minimum free RAM
was 5.04 and 5.17 GiB. Both layouts peaked at 98,220 MiB reported by
the GPU driver. All 68 requests matched the archived 100 ms ledger
on prompt IDs, emitted IDs and first-token FP32 logits.

The [OpenCode workload](query-tools.csv) ran without allocation or
layer timers. After warmup, 24K retrieval and five tool turns took
37.561 and 37.059 seconds with separate buffers and 36.555 and 35.937
seconds with reuse. The mean fell 2.85%. One baseline retry took
2.679 seconds. Excluding the retry on both sides still saved 2.13%
on average. Including warmup and startup, all requests took 1.76%
less time. Mean startup changed by under 5 ms. Peak GPU use was
98,233 and 98,222 MiB. Minimum free RAM was 4.99 and 5.07 GiB.
All 28 requests matched the earlier tool run on prompt IDs, emitted
IDs and first-token logits.

The [graph boundary test](query-bounds.csv) ran ten prompts per
configuration with fixed verification width three. Both restored the
workspace on requests 1, 2, 7 and 10 and replayed 134 verification
graphs. All 483 output tokens per pass and all ten first-token logit
rows matched the archived boundary run. The 8-row and 29-row states
kept separate storage. The 65-row state used 7,121,920 bytes of the
query allocation. The host tests also covered each partial allocation
failure and forked shared-expert cleanup.

A separate six-request check reproduced the installed predecessor's
8K and 24K answers, first-token logits and 128-token novel continuation.
The first 8K retrieval took 5.83 seconds on that run and 7.83 seconds
in the launcher smoke test. The tests do not establish a consistent
first-use speedup or measure broader model accuracy.

The Windows hVQ launcher enables query reuse. Set
`$env:DS41_N1X_PACK_Q='0'` before starting to disable it. Direct
server launches require `DS41_N1X_PACK_Q=1` to enable it. Rebuild
the server before running each comparison in a fresh directory.

```powershell
python native/windows/hvq_prefill.py query-cost target/hvq-query-cost --gpu-interval-ms 100
python native/windows/hvq_prefill.py query-tools target/hvq-query-tools
python native/windows/hvq_graph_trials.py query-bounds target/hvq-query-bounds
```

For an additional four-run comparison of the 8K and 24K retrievals
and novel continuation, use the same build and a new directory.

```powershell
python native/windows/hvq_prefill.py query-corpus target/hvq-query-corpus
```

## BF16 scratch reuse

The gathered inputs and FP32 gate values both expire before the down
projection writes its sorted output. All four kernels use the same
stream. The packed layout places both temporaries in that output
buffer, keeps the hidden activation separate and drops padding from
the retired NVFP4 path. Calls that return intermediate results still
use independent buffers. An alignment and size check guards the reuse.

At 2,048 rows and six routed experts per row, the large allocations
fell from 562 MiB to 294 MiB. The 268 MiB saving includes 40 MiB of
padding, 120 MiB of input and 108 MiB of gate storage. Separate small
routing arrays remain. The descriptor array reserves up to 768 items
(9 KiB) for any routing at this size.

### Where the first retrieval waits

The [8K comparison](pack-8k.csv) used four fresh servers in separate,
packed, packed, separate order. Both layouts used register-direct BF16
on 39 layers and the tile kernel on layer 2. Each process ran two
uncached retrievals with the [layer timers](pack-8k-times.csv) enabled.
Times below are in milliseconds, averaged over two runs per layout.

| Measurement | Separate | Packed |
|---|---:|---:|
| First 8K retrieval to first token | 6,636 | 5,884 |
| First block layer 0 setup | 498.3 | 47.1 |
| Within setup, permutation and inverse upload | 246.6 | 37.0 |
| Within setup, descriptor and offset upload plus wait | 192.7 | 8.6 |
| Within setup, gate allocation | 56.2 | 0 |
| Repeat retrieval to first token | 5,778 | 5,835 |
| Repeat first block layer 0 setup | 0.072 | 0.065 |

The first baseline took 900 ms in setup and the second took 97 ms.
The packed runs took 49 and 45 ms. The upload timers include any
driver and stream waits, so they cannot identify transfer bandwidth
as the cause. Neither layout grew the buffers again on the repeat.
Startup averaged 21.14 and 21.36 seconds. Minimum free RAM ranged
from 4.88 to 4.98 GiB with separate buffers and 5.25 to 5.27 GiB
with packing. Peak reported GPU usage was nearly unchanged.

### HTTP comparisons

With detailed timers disabled, the [corpus runs](pack-corpus.csv)
reversed the order to packed, separate, separate, packed. Both pairs
improved on the first 8K retrieval and on total HTTP time. The first
pair accounted for most of the gain. The following means include the
short arithmetic request in the HTTP total.

| Time in seconds | Separate | Packed |
|---|---:|---:|
| 8K retrieval to first token | 7.383 | 6.394 |
| Exact resend to first token | 0.053 | 0.048 |
| 24K retrieval to first token | 16.683 | 16.760 |
| 24K novel to first token | 20.169 | 19.832 |
| Six HTTP requests | 56.995 | 55.661 |
| Startup | 25.139 | 23.018 |
| Startup and six requests | 82.134 | 78.679 |

HTTP time fell 2.34%. The kernel runs after readiness. One baseline
start took 27.65 seconds, so the 4.21% end-to-end improvement includes
startup variation unrelated to the kernel. Mean clocks were 1,981 and
1,959 MHz. Minimum free RAM was 4.41 and 4.96 GiB respectively.

The [OpenCode comparison](pack-tools.csv) ran separate, packed,
packed, separate. After one warmup, a 24K retrieval plus five turns
took 39.258 and 36.705 seconds with separate buffers versus 36.332
and 36.430 seconds packed. The mean fell 4.21%, with most of the
gain on the first retrieval. The last three cached turns together
improved 2.47% on average and lost the second pair. Including warmup
and startup, mean time fell from 62.383 to 60.741 seconds. Minimum
free RAM rose from 4.75 to 4.96 GiB. Mean clocks were 2,090 and
2,118 MHz. Peak reported GPU use differed by only 3 MiB.

All three comparisons used ARM64 server `ebdc438c8c1d`, automatic
clocks, BF16, four readers per shard and 2,048-row chunks. Across
76 requests, prompt IDs, emitted tokens and first-token FP32 logits
matched the corresponding archived register-direct runs. Both
layouts reproduced the 128-token novel continuation. The CUDA test
also matched 66,928,640 bytes of packed projection output against
the separate-buffer reference across both kernels and both bit
widths. The tests cover these inputs and leave broader accuracy open.

After these measurements, build `3651ddc04648` also skipped the
unused draft when the last token was already known. The six corpus
outputs and first-token logits matched again. This separate check
took 8.34 seconds to first token on the initial 8K retrieval with
4.16 GiB minimum free RAM. The two paired comparisons give a small
sample of first-use variation. The packed layout saves memory even
when the first retrieval is slow.

The Windows 1214 hVQ launcher enables packing. Set
`$env:DS41_N1X_PACK_MMA='0'` before starting to restore separate
buffers. For a direct server launch, set it to `1` to enable packing.
After the [expert test build](#reproduce-the-expert-tests), use fresh
directories for each comparison.

```powershell
python native/windows/hvq_verify.py --check-flat
python native/windows/hvq_prefill.py pack-8k target/hvq-pack-8k
python native/windows/hvq_prefill.py pack-corpus target/hvq-pack-corpus
python native/windows/hvq_prefill.py pack-tools target/hvq-pack-tools
```

## Reusing the attention output buffer

Before sparse attention, the model projects queries and KV rows,
compresses KV and selects candidate indices. Eleven temporary tensors
finish their work before the attention kernel writes its output.
They can use disjoint views of that output allocation. The KV side
stream rejoins first. The selected indices, window, compressed state
and verification snapshots retain independent storage.

For the 1214 checkpoint the temporary widths sum to 9,888 floats per
row. The two low-rank query buffers use 1,280 each, six KV and
compressor buffers use 512 each, and the remaining three use 128,
4,096 and 32. This saves 77.25 MiB at 2,048 rows and 2.41 MiB at 64
rows, in addition to the query buffer savings. The allocation and
admission calculations share the size check. Smaller states and
incompatible shapes keep independent allocations.

The timing comparisons used ARM64 build `dcf58c05d8c2`, BF16, 2,048-row
chunks, four Engram readers per shard, automatic clocks and the prior
launcher optimizations including query reuse. Each used four fresh
processes in separate, shared, shared, separate order.

The [17-request comparison](output-cost.csv) ran on AC with 100 ms
GPU sampling. Wall time was 41.538 and 41.241 seconds with separate
buffers and 42.052 and 40.150 seconds with reuse. The mean fell 0.70%.
Excluding the warmup, the mean fell 0.32%. The [layer traces](output-cost-layers.csv)
cover all 48 appends. These means cover the 16 full appends per layout.

| Milliseconds per 2,048-token append | Separate | Shared |
|---|---:|---:|
| State allocation | 76.11 | 63.40 |
| Prefill | 2,555.44 | 2,561.74 |
| First token | 2,765.24 | 2,773.07 |
| State release | 212.62 | 212.84 |
| HTTP request | 3,123.00 | 3,132.69 |

Mean GPU clocks after the first second of each full append were
2,200 and 2,202 MHz. Average peak process private memory fell from
110,412 to 110,331 MiB. Peak reported GPU use stayed within 1 MiB
across layouts. These counters overlap on unified memory.

One earlier baseline stopped at admission with 4,459 MB available
and a 2,452 MB request estimate subject to a 2x margin. It restarted
after free memory recovered. One shared run completed in 41.914 seconds
but had a 457 ms GPU sampling gap. The runner rejected it under the
350 ms limit. Using it in place of the repeat would change the 0.70%
gain to a 1.43% loss.

The [OpenCode test](output-tools.csv) disabled detailed timers. After
warmup the 24K retrieval and five tool turns took 37.796 and 36.661
seconds with separate buffers and 36.358 and 36.465 with reuse.
Both pairs improved. Mean time fell 2.19%, with the largest saving
on the edit turn (13.819 to 13.359 seconds). The GPU averaged
2,029 and 2,024 MHz respectively. The memory saving was consistent
across workloads. The timing results depend on the request mix.

The [corpus test](output-corpus.csv) checked a 9.88-second launcher
retrieval against fresh processes with each layout. The first 8K pair
took 6.294 seconds separate and 6.924 shared. The reverse pair took
7.592 shared and 7.591 separate. The mean rose 4.55% with sharing.
All six requests together took 56.320 seconds separate and 57.649
shared on average, a 2.36% increase. These times exclude startup.
One baseline startup took 28.64 seconds while the others took about
21 seconds. Both layouts reproduced the 128-token 24K continuation.
The launcher repeat with sharing off took 8.86 seconds. These runs
do not establish why the launcher samples were slower.

The [short-prompt test](output-bounds.csv) compared both layouts over
the 8/9 and 64/65 token boundaries and a 29-token prompt with a long
generation budget. Both restored the graph workspace four times and
replayed 134 verification graphs. Across all 140 measured requests
the prompt IDs, emitted IDs and first-token logits matched the
corresponding archived query-buffer and BF16 packing results. Host tests cover all
18 view allocation failures across both phases. These checks cover
greedy text only.

The Windows 1214 hVQ launcher leaves output reuse off because the
speed results were mixed. Set `$env:DS41_N1X_PACK_O='1'` before
starting to enable it. Rebuild the server and use a fresh directory
for each run.

```powershell
python native/windows/hvq_prefill.py output-cost target/hvq-output-cost --gpu-interval-ms 100
python native/windows/hvq_prefill.py output-tools target/hvq-output-tools
python native/windows/hvq_prefill.py output-corpus target/hvq-output-corpus
python native/windows/hvq_graph_trials.py output-bounds target/hvq-output-bounds
```

## Rollback storage and request teardown

Build `3592582426bd` reserves compressor backups before the first
direct verification. A partial group holds at most `ratio - 1` rows.
Each backup needs those rows plus at most nine verification rows,
bounded by the state capacity. Neither a wider subsequent round nor
a graph capture has to move the backups. The active prefill buffers
are unchanged.

On 1214 the three ratio-two sources at layers 2, 8 and 14 each need
two backups. Layer 20 has ratio one and needs none. At 2,048 rows
each backup shrinks from 2,050 to 10 rows of 512 floats, saving
23.91 MiB combined when speculation uses them. System-wide free
RAM can also change with driver caching and other workloads.

The [boundary comparison](rollback-bounds.csv) ran ten requests per
pass at fixed draft width three. The second pass used
`DS41_ROLLBACK_CHECK=1` to compare restored rows on the GPU against
their saved contents via host readback. All 147 checks passed. There
were 13 rounds with no accepted draft, 45 with partial acceptance and
89 with full acceptance. Direct execution covered one partial and
five full acceptances. Graph execution covered the other 141 rounds,
including 134 replays. Each pass restored four parked workspaces.
The 483 output tokens and first-token logits per pass matched the
[prior boundary test](output-bounds.csv). Host tests also covered
allocation failures, retry, the nine-row limit and corrupt restores.

The [release profile](release-cost.csv) used two fresh processes,
automatic DSpark, BF16, query reuse on, output reuse off, four readers
per shard and 2,048-row chunks. All 34 inputs, emitted IDs, cached
token counts and first-token logits matched the prior separate-output
run. The [per-layer traces](release-cost-layers.csv) cover 24 appends.
Each column below averages the indicated requests, in milliseconds.

| Host time during state release | 64 new tokens (4) | 1,025 (4) | 2,048 (16) |
|---|---:|---:|---:|
| Verification graph | 0.00 | 0.00 | 0.00 |
| Dense and feed-forward tensors | 0.59 | 14.23 | 47.46 |
| Attention tensors | 3.83 | 43.99 | 95.85 |
| Auxiliary tensors and Engram | 8.79 | 9.50 | 40.85 |
| Layer windows, KV, snapshots and host flags | 4.19 | 28.04 | 42.95 |
| Pinned position buffers | 0.03 | 0.04 | 0.04 |
| Remaining cleanup including draft | 4.07 | 4.15 | 4.47 |
| Total state release | 21.50 | 99.95 | 231.61 |
| Separate feed close | 3.00 | 1.97 | 2.36 |

These short answers finish before verification graphs are warm.
The zero graph time here cannot predict graph destruction costs on
long replies. Host timings include any driver waits inside frees.
On full appends the attention group accounted for 41% of state
release. Test retaining a bounded allocation for query and attention
output first. A pair at 2,048 rows costs 512 MiB. Track pressure
eviction and ensure allocation savings repay that idle footprint
before enabling anything. The previous runs had different clocks
and headroom, so the release profile does not estimate a speedup.

```powershell
python3 tests/ds41_rollback_gate.py
python native/windows/hvq_graph_trials.py rollback-bounds target/hvq-rollback
python native/windows/hvq_prefill.py release-cost target/hvq-release
```

Run the host gate in a POSIX environment. The other two commands
use the Windows ARM64 server. Readback changes timings and is off
during the release profile.

## Reproduction

Use the [Windows hVQ prerequisites](README.md#reproduction) and one
server at a time. The prefetch comparison requires the updated Rust
worker. The runs here used the regular server for layout and an isolated
server built with the same Windows release flags for prefetch. Both
used the existing native CUDA objects. Each comparison uses the same
executable for both arms. Use a fresh directory per comparison.

```powershell
python native/windows/hvq_prefill.py layout target/hvq-layout
python native/windows/hvq_prefill.py prefetch target/hvq-prefetch
python native/windows/hvq_prefill.py edits target/hvq-edits
python native/windows/hvq_prefill.py long target/hvq-long
python native/windows/hvq_prefill.py suffix target/hvq-suffix-trial
python native/windows/hvq_prefill.py transitions target/hvq-transitions
python native/windows/hvq_prefill.py transitions target/hvq-transitions-fast --gpu-interval-ms 100
python native/windows/hvq_prefill.py layers target/hvq-layer-test
```

The runner accepts `--server` for an alternate executable. Use
`--report-only` with a completed run directory to validate traces and
recreate the CSV without starting a server. The GPU column records
peak reported memory. The clock column averages GPU samples
from readiness through completion. Each request row repeats the run's
memory, clock, startup and power fields. GPU sampling defaults to one
second. Power sampling uses the Windows
battery API when available. The first three comparisons sampled every
0.5 s. The current runner samples alongside the memory check every
0.25 s, as used for the 64K check.
