# Engram demand latency on Windows N1X

Keep four readers per shard and leave the optional row cache off.
Neither extra readers nor the cache cut total request time. All 24
prefetched prompt blocks were used. The slowest waits coincided with
volume reads, while ordinary worker wakeups took microseconds.

## What can compete with a required read?

The [feed](../../../crates/ds4-core/src/v41_run.rs) submits one block
at a time. For each of its two layers, the worker hashes 24 row IDs
per position and gathers the rows before publishing a completion bit.
The [reader pool](../../../crates/ds4-core/src/engram/windows.rs)
uses persistent file handles and reads weights and scales separately.

Once both layers finish, the worker may read layer 1 of the next
**prompt** block. Decode has no such queued lookahead. Each draft
position in a verification batch needs its own target rows. Rejection
later rolls back the unused positions. Prioritizing required reads
over this verification work would require changing the batch itself.

## Measurement

On December 17, 2026, the N1X ran six fresh processes with the same
[12 calibration prompts](pricing.md#calibration), a separate warmup
and 112 greedy output tokens per request. The [request records](demand-requests.csv)
include the per-request hashes, clock, TTFT, prefetch and retirement
times. The [timing distributions](demand-summary.csv) include the
following measurements.

- Queue time runs from submission to the feed worker receiving the
  command. Work time covers gathering and publishing both layers, or
  just the second if a prompt block consumed a prefetched first layer.
- Wait is the sum of the two host waits for that block. The GPU can
  overlap this time with other work. Adding the wait to decode time
  would double count it.
- Row hits refer to the optional application cache. The reads column
  counts buffered weight and scale reads for decode only. Windows
  can satisfy those from its own file cache. Prefill uses a separate
  reader, so its hit and read fields are zero placeholders.
- The model volume's read byte counter was sampled approximately every
  2 ms. Each worker interval includes the bracketing samples. An
  `after_gap` interval contains the first read after at least 100 ms
  with no observed reads. `active` covers other intervals with reads.
  `none` means no observed read bytes. Other processes can contribute.
  These counters cannot identify the file, prove a device power state
  change or isolate the device's wakeup time.

## Results

| Run | Readers per shard | Cache per shard | Mean MHz | Queue p95 µs | Work p50 ms | Wait p95 ms | Decode s | Wall s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 4 | 0 | 2,278 | 85 | 2.321 | 3.745 | 35.501 | 46.858 |
| Cache | 4 | 4 MiB | 2,268 | 75 | 2.175 | 3.426 | 36.266 | 47.505 |
| Repeat | 4 | 0 | 2,248 | 72 | 2.325 | 4.037 | 35.996 | 47.433 |
| Eight A | 8 | 0 | 2,263 | 81 | 2.450 | 3.854 | 36.386 | 47.910 |
| Eight B | 8 | 0 | 2,241 | 73 | 2.473 | 4.055 | 36.305 | 47.818 |
| Four B | 4 | 0 | 2,226 | 74 | 2.354 | 3.755 | 36.433 | 47.706 |

Each row sums client times after warmup. Decode excludes time to first
token. Clocks are means of per-request decode averages. Timing
percentiles use the nearest rank across verification blocks. All 72
requests matched across runs on prompt IDs, generated IDs, output
text and first-token FP32 logits. This checks greedy parity on the
12 prompts only.

**Reader count.** In the last four runs, eight readers took 1.08%
longer to decode in one order and 0.35% less in the other. Pooled
decode rose 0.36% and wall time rose 0.62%. The last four-reader
pass also had the lowest maximum wait, 5.09 ms.

**Cache.** The cache served 10,264 of 78,672 decode rows (13.05%).
Buffered read calls fell to 136,816. The two surrounding controls
made 158,496 and 159,168 calls. Both controls finished sooner. Each
run chose widths independently, so the row counts vary slightly.

**Queue and lookahead.** Across all six runs the median and p95
worker wakeup times were 17 and 77 µs. Median work time was 2.348 ms.
Every prefetched prompt block was consumed (24/24, 6,684 positions
in total). No retirement wait was logged. No demand priority change
is warranted. Of 9,900 target positions verified, 1,806 fell outside
the committed prefix after verification. That represents 86,688 row
requests, including possible cache hits. Those positions contributed
to target verification. None came from unused cross-block lookahead.

**Storage stalls.** Nine of 3,285 decode blocks had a combined host
wait above 10 ms. Six overlapped the first observed volume read after
a quiet period, two overlapped other volume reads and one had no
observed volume reads. Only 16 blocks overlapped a first read after
a gap. Across the three uncached four-reader runs, six of 11 such
blocks exceeded 10 ms, with a median wait of 14.88 ms for those 11.
This is a small sample with changing Windows cache warmth. It supports
investigating occasional cold reads. It does not justify periodic disk
activity or changing laptop power settings.

## Reproduce

Build the Windows ARM64 server from this checkout. Keep port 8081
free and use a new output directory.

```powershell
python native/windows/hvq_demand.py target/hvq-demand --suite
```

The [harness](../../../native/windows/hvq_demand.py) uses
`DS41_N1X_IO_TRACE=1` and the greedy automatic verification trace.
It checks ordered block positions, two layer waits, logical row counts,
lookahead consumption, power, clocks, output IDs, text and first-token
logits. Use `--report-only` alongside `--suite` to validate saved logs.
Single runs take `--readers 4` or `--readers 8` and optionally
`--cache-mib 4`. Use `--server` for an isolated build. The measured
executable had SHA-256
`5dbbf885eb5ef89f655f53a87df6322b987494180da3a036c04fbc6c9064ad8f`.
