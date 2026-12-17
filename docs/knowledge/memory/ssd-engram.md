# SSD-backed Engram lookups

## Applicability and state

Hy4 hashes each token with its two predecessors. At four layers, it reads 16 selected records per token. Each record has 96 E4M3 values and a BF16 scale. A 4 KiB page contains 41 records. Preserve the vocabulary mapping and preceding tokens across chunk and turn boundaries.

## Prefill and decode

Deduplicate reads across prompt rows and submit aligned I/O at depth. At a fresh GPU frontier, fetch tables near the consuming layers so later reads overlap earlier GPU work. When a previous chunk is still executing, its GPU work can hide a bulk read. For decode, measure the shorter dependency chain separately.

## Validated and rejected techniques

For N1X 1214 hVQ, keep frequently repeated Engram rows buffered while
streaming the base GGUF unbuffered. For blocks of at least 128 tokens,
deduplicate by row within each layer and read through up to 16 independent
handles. Restore slot order and use serial reads on failure. The paired
8,291-token request fell from 28.40 to 7.88 s with both changes. Unbuffered
Engram reads cost 29.39 s. The row test checks both planes, duplicates and
truncation. See [N1X hVQ I/O](../../evidence/experiments/n1x-1214-hvq.md#windows-hvq-io).

With `DS41_N1X_ASYNC=1`, Windows hVQ publishes each layer from the
fetch worker. Retire skipped layers before rewriting history. Compare
whole responses because graph waits now absorb unfinished reads.
Two early mixed runs saved 2.4–5.8%, but the second run always won on new
topics. Test `windows_fetch_matches_serial` for
both row planes, speculative rewrites and failure propagation.
[N1X async measurements](../../evidence/experiments/n1x-1214-hvq.md#asynchronous-engram-reads)

On Windows 1214 hVQ, the launcher sets `DS41_N1X_PREFETCH=1` by
default. This lets that worker read
the next prompt block's first Engram layer while the GPU finishes the
current block. Validate the declared token IDs before consuming the
buffer. Count time spent declaring and preparing the next block as
well as the waits at each layer. See the [BF16 prefill trials](../../benchmarks/ds41-hvq-n1x-1214-2026-12-16/prefill.md).

On N1X 1214 STC2, hash the current token and up to three prior IDs.
For a multi-tile pass, start one layer ahead. For single-tile compression
passes, prepare layers 1 and 14 for two consecutive tiles at once.
Drain both queues before a joined pass. The same 96 MiB host budget
covers either schedule. [Two fresh-manifest comparisons](../../evidence/experiments/n1x-1214-engram.md#across-single-tile-passes)
saved 15.68 and 28.87 seconds. Run `perf::engram_pipeline` for exact
rows across a cached boundary. Disable just the cross-pass schedule
with `DS4_STC_ENGRAM_PIPELINE=0`.

Four isolated Hy4 tables needed 373–390 ms for 2,048-token batches. Reading each table at its layer improved appends but hurt cold prefill in both initial pairs. The final schedule restored cold throughput and improved 2K append by 13.9% vs bulk on the final binary. Four rings on four threads did not improve one table's full-queue time (104 vs 100 ms).

On Windows N1X, DeepSeek 1017 UD-IQ2_XXS already merges page ranges across both Engram layers before prefetch. Repeated IDs accounted for 30.5–35.3% of lookups on two 8K+ prompts. The entire CPU gather took 0.10–0.15% of prefill time. Just one of 391 decode batches had any repeats with DSpark width three and cutoff 0.55. Keep the existing layout. [N1X measurements and output checks](../../evidence/experiments/n1x-1017-ssd.md#engram-row-reuse)

The N1X 1214 hVQ launcher defaults to asynchronous fetch and four
persistent decode readers per shard following the [24K comparison](../../benchmarks/ds41-hvq-n1x-1214-2026-12-16/serving.md#graph-measurements).
The [row cache](../../evidence/experiments/n1x-1214-session.md#engram-readers)
remains opt-in. In two orders the row cache avoided a third of logical reads.
The physical disk counters include unrelated work and cannot measure the
Windows file cache hit rate.

## Numerical constraints and performance bound

Changing read order must preserve mapped IDs, exact sidecar bytes, logit rows and continuation. All seven matched runs agreed on the measured frontier logits and eight greedy IDs. Bound queue throughput with the production rotation of files. A warm reread in 45 ms understated the cost of streaming four tables on the DRAM-less Phison E27T.

## Implementation and evidence

[Hy4 Engram reader](../../../crates/ds4-core/src/hy4/engram.rs) · [Release and row tests](../../../crates/ds4-core/tests/hy4.rs) · [Table layout](../../models/hy4-flash-mxq.md) · [Scheduling campaign](../../evidence/campaigns/2026-11/hy4-optimization-2026-11-19.md) · [Per-run timings](../../benchmarks/hy4-flash-mxq-2026-11-19/engram-reads.csv)
