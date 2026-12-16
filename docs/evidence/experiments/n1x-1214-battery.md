# N1X 1214 cache, mixing, drafting and decoder trials

2026-12-15, Windows ARM64 RTX Spark N1X, CUDA 13.5, driver 621.47.
Base `f68286bc` plus the local STC2 changes. Automatic clocks, one process
at a time. The first ledger and mixing screen used battery saver.
Power switched to Balanced during the Rust prefill. Exclude that prefill
from speed comparisons. All copy replays and later tests used Balanced.
OhRats DeepSeek V4.1 Flash 1214 STC2 2.19, 48 GiB of expert slots,
262,144 context, three greedy DSpark proposals, greedy verification,
CUDA key selection, full tail sweep. Timings include profiling.

## Reproduction

Run the ignored [campaign tests](../../../native/windows/stc/campaign.rs)
from [the 1214 test environment](../../../native/windows/stc/README.md).
Stop the serving process first. Set `STC_ROOT` to the checkpoint folder
and `DS4_STC_PROFILE=1` for timing and per-call target logit hashes.

* `campaign::workload` takes `DS4_STC_TASK=ledger`, `edit` or `tool`.
  Set `DS4_STC_AUDIT` to a distinct binary trace path for each run.
  The ledger checks 8K retrieval, resend, continuation and writing.
  The edit changes one budget in Rust code at 8K. The tool prompt asks
  for the time at effort 90. The benchmark never executes a tool.
* Run `python tests/stc_1214/cache_replay.py ledger.bin edit.bin tool.bin`
  with the actual trace paths. The replay trains only on its first file.
  It checks every original read group against the recorded cold count.
* `campaign::mix_rows` compares the same layer and input in both orders.
  `DS4_STC_COMPARE_COPY=1` primes copy drafting then repeats the same
  prompt with copying off, on, on, off. Check expert misses on each replay.

## Expert cache

A 9,676,816-byte slot holds one expert. All policies get 5,326 slots.
Allocate per-layer budgets by marginal reuse hits per extra slot with
a minimum of 36 slots per layer. The protected policy promotes hits to
a second LRU holding at most half the pool. Simulations keep the observed
routing fixed. Reordering hot prefill experts in production can also
change FP32 sum order. Counts alone cannot establish latency or quality.

Train the budgets on the ledger, then freeze them for the other tasks.
Miss counts include all draft and target layers. Warmup includes all
requests through the prefill of the final measured prompt.

| Task | Shared warmup / decode | Per-layer | Protected | Shared decode batches / minimum |
| --- | ---: | ---: | ---: | ---: |
| Ledger | 10,494 / 3,706 | 12,379 / 4,249 | 10,396 / 3,753 | 2,695 / 1,634 |
| Rust | 31,329 / 4,532 | 37,811 / 4,857 | 32,104 / 4,582 | 2,288 / 1,317 |
| Time tool | 7,646 / 1,566 | 7,646 / 1,576 | 7,646 / 1,566 | 698 / 445 |

Keep shared LRU. The batch lower bound rounds each layer call's actual
misses up to groups of six. The live batching trial touches all resident
slots first, then fetches confirmed misses in groups of up to six.
Reconstruct the original pointer order before launching the expert kernel.

## Copy proposals

Count tokens ending a repeated eight-token span. The Rust edit had
110/128, the ledger 0/128 and the time tool 1/38. When the committed
suffix matches, propose up to the configured width from that earlier
occurrence. Otherwise run DSpark. Verify every proposal through the
request sampler. Commit and inject only the accepted prefix.

| Task | DSpark seconds | With copying | DSpark misses | With copying |
| --- | ---: | ---: | ---: | ---: |
| Rust | 20.743 / 21.191 | 20.684 / 20.488 | 2,897 / 2,897 | 2,983 / 2,988 |
| Time tool | 4.103 / 4.193 | 4.152 / 4.346 | 0 / 0 | 0 / 0 |

Rust accepted 95/95 DSpark proposals versus 93/99 combined, including
78/84 copied proposals. The code edit correctly changed the budget to
80 in its first 128 tokens. Both schedules gave identical tokens and
reused 8,191 prompt tokens. The tool call reused 284 and matched across
all replays. No copy triggered on the tool request. The 1.8% mean Rust
saving came with more misses. The first pair saved only 0.3%. Keep
copying opt-in. These greedy probes do not qualify sampled answers.

## Shifted mHC

The ledger took 175.18 s to prefill. Input and coefficient preparation
took 45.06 s, of which 34.67 s was coefficient work. The input uses the
previous sublayer's weights. For 256 or more rows the experiment prepares
it on a CPU worker while the owner normalizes the hidden states with
a second worker and runs the CUDA projection. No concurrent CUDA owners.
Reductions stay within rows. Input, updated pre weights and coefficients
matched exactly on the isolated probe.

| Rows | Original microseconds | Overlap microseconds |
| ---: | ---: | ---: |
| 256 | 26,621 / 26,765 | 20,697 / 19,098 |
| 1,024 | 104,753 / 102,761 | 69,249 / 66,113 |

## Decoder dependency bound

The last 20 layers took 50.79 s of the initial ledger prefill, including
their mixing work. Let F be the earliest reusable prompt position. DSpark
needs the 128 taps immediately before F. Each preceding attention layer
extends the dependency by 127 rows. At layer i after the final source,
omit a tile only if its exclusive end is at or before
`F - 128 - (39 - i) * 127`. Keep the entire layer-20 compressor, selectors
for every live tile, and all later raw windows within the dependency.
Do not change F. The 8K fixture has F = 7,788. The 5,120..6,144 tile
can drop layers 28..39 and the next tile can drop 36..39. This removes
16 of 60 decoder layer-tile visits. It also avoids projecting two tiles
of unreachable draft taps. The 128-row approximate replay stays separate.

### Numerical check

`perf::decoder_scores` kept the same 5,120-token prefix. Each arm began
with empty expert slots and rebuilt the 3,072-token tail before scoring
the same 22 continuation positions. The width control used 512 rows.
The optimized arm also enabled mHC overlap. All 8,192 layer-20 compressed
rows matched the original exactly. Skipping tiles can change expert
residency and FP32 sum order. The measured changes were below the
chunk-size control on this host.

| Tail | Seconds | Misses | Read s | Frontier KL | Mean KL | Mean NLL change | Top-1 flips |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 65.662 | 6,925 | 12.123 | - | - | - | - |
| Pruned | 53.601 | 6,759 | 11.623 | 8.61e-15 | 9.37e-13 | +1.42e-7 | 0/22 |
| Width control | 79.366 | 10,024 | 17.968 | 1.06e-9 | 1.37e-4 | -3.43e-3 | 0/22 |

## Balanced runs

The ledger fixture uses 8,192 input tokens and a 128-token writing
branch. Log SM clocks with `nvidia-smi` about once a second alongside
the byte position in the timing log. Assign each sample to the current
phase and report medians above 20% GPU utilization. The first battery
saver trace used five-second samples and is excluded. Row times include
profiling. SSD counts cover the writing decode only. The GPU reported
19.09 GiB free after each writing request.

Set `DS4_STC_MIX` and `DS4_STC_PRUNE` together for the prefill column.
Set `DS4_STC_BATCH` independently. Use 1 for on and 0 for off. Leave
`DS4_STC_COPY` and `DS4_STC_ADAPTIVE` off. Rows are in execution order.
Session sums prefill and decode for all four requests, excluding load.
Times are seconds. SM MHz gives prefill / writing decode.

| Prefill changes | Batch | 8K prefill | Resend | Follow-up | Write 128 | Session | SM MHz |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| On | On | 95.07 | 0.736 | 4.110 | 29.911 | 134.962 | 1,882 / 2,099 |
| Off | Off | 114.11 | 0.770 | 4.258 | 31.909 | 156.456 | 1,817 / 1,927 |
| Off | On | 110.85 | 0.755 | 4.149 | 29.842 | 150.757 | 1,888 / 2,083 |
| On | Off | 99.44 | 0.727 | 4.282 | 30.874 | 140.486 | 1,768 / 2,015 |

| Prefill changes | Batch | Mixing | Decoder layers | Decode misses | Batches | Read s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| On | On | 10.21 | 23.07 | 3,711 | 1,633 | 6.603 |
| Off | Off | 16.97 | 34.51 | 3,706 | 2,695 | 7.360 |
| Off | On | 17.29 | 32.54 | 3,705 | 1,634 | 6.617 |
| On | Off | 10.24 | 23.86 | 3,712 | 2,696 | 7.376 |

The first two time columns overlap within prefill. Before pruning starts,
the same 5,120 tokens and 3,830 loads took 49.13 / 49.87 s with serial
mixing and 45.33 / 47.94 s with overlap. Mixing alone took 7.69 / 7.87
versus 5.05 / 4.94 s. Overall, the prefill changes saved 13.5% on mean
8K time. The same-batch comparisons saved 12.9% and 14.2%. Busy prefill
samples ranged from 455 to 2,340 MHz.

Batching reduced mean direct read time 10.3%. Decode took 4.8% less
time on average, but the batched runs also had faster clocks. Across
all four runs busy decode samples ranged from 1,716 to 2,320 MHz.
Do not attribute the entire decode delta to batching. All 59 logit
hashes matched for each batching comparison. Retrieval, resend,
continuation and the 128-token answer agreed across all four processes.
Each writing request accepted 76/151 proposals.

Enable batching, mHC overlap and whole-tile pruning on STC2 2.19.
Keep STC 1.5 unchanged. The installed release passed JSON and streamed
tool calls at effort 90 and reused all 323 previous tokens on tool return.
The long benchmark covers one 8K ledger. Full-context performance remains unmeasured.

On the Balanced Rust replays, the median busy SM clocks were 2,031 and
1,989 MHz with DSpark alone, 2,008 and 1,911 MHz with copying. No busy
sample dropped below 1 GHz in these decodes. On the time tool each
replay had only four busy samples. The timing range there is noise.

## Related work

The local experiments draw on [Sushi's expert streaming](https://github.com/beamivalice/sushi/blob/main/docs/engine-expert-streaming.md),
[vLLM's optimization notes](https://github.com/vllm-project/vllm-project.github.io/blob/main/_posts/2026-10-07-deepseek-v41-flash.md)
and [MiaAI's copy drafting](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks).
The [cache-hit drift report](https://github.com/vllm-project/vllm/issues/64584)
motivated checking the compressed bank and forced continuation.
