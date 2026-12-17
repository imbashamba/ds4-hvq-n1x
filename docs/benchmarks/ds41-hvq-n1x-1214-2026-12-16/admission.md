# Text request admission on Windows N1X

## How a 2,327-token prompt reached a 4,892 MiB threshold

A cold request for 256 output tokens stopped with 4,585 MiB available.
The server sets the threshold per request. It rounds the peak estimate
down to whole MiB, then doubles it to allow for backend scratch and
temporary indexer allocations. The old calculation used the model's
1,048,576-position maximum even when the allocator could reach only
2,327 + 256 + 10 = 2,593 positions. Ten positions cover speculative work.

| Component | Model limit | Request limit |
|---|---:|---:|
| KV including fixed buffers | 1,105.526 MiB | 203.761 MiB |
| Other prefill allocations | 1,340.639 MiB | 1,340.639 MiB |
| Estimated peak | 2,446.165 MiB | 1,544.400 MiB |
| Required available memory | 4,892 MiB | 3,088 MiB |

At the recorded 4,585 MiB, the revised threshold leaves 1,497 MiB
above the required amount. This changes the admission decision.
The threshold drops by 1,804 MiB. Actual memory use stays the same
because generation already allocated by request size.

## Cold and cached replay on 2026-12-17

The [46-request trace](text-admission.csv) comes from server SHA-256
`9a9809226853d15d0e8600cda64491f66bf1cb48280796aeb9cd0760e5a5f5bb`.

* With KV reuse disabled, the 12 [verification prompts](verification.md)
  matched all 3,072 output tokens, text hashes and first-token FP32
  logit hashes from the grouped baseline. The four full feeds used the
  smaller estimate. The other eight kept their original estimate.
  The 2,327-token case returned its first token in 2,347.7 ms with
  6,767 MiB available at admission. Minimum sampled host availability
  across the run was 5,281 MiB.
* Two 17-request passes matched [the previous trace](admission.csv)
  on prompt, output and first-logit hashes, cached lengths, state
  allocations and context sizes. Only the initial cold ledger request
  in each pass changed its threshold. The two warmups and 30 cached
  turns kept their old estimates. Minimum sampled availability was
  5.15 GiB. No live request crossed the previous threshold.

The [native gate](../../../tests/test_ds41_graph_feed.c) replays the
original 4,585 MiB reading. A separate local test isolated the Rust
admission block with simulated free memory and native byte estimates.
It rejected 3,087 MiB, accepted 3,088 MiB and recovered after a second
refusal for both cold and seeded text. With a simulated 32 MiB image
budget, it rejected 4,955 MiB and accepted 4,956 MiB. These tests did
not exhaust physical memory. The [attention reuse trial](attention.md)
repeated the pressure check with a releasable pair.

## Earlier cached request check

The 1214 hVQ [launcher checks](stream.md#launcher-check) twice refused
an 8,291-token resend even though the previous prompt was cached.
The old estimate budgeted the compressed KV cache for 1,048,576
positions on every request. With ten output tokens the actual state
only needs 8,311 positions, including ten positions of speculative
headroom. The estimate fell from 2,452 to 1,555 MiB in the server's
whole-MiB accounting. The 2× admission check initially required
**3,110 MiB** for that resend and 4,904 MiB for a cold request.
Both now use 3,110 MiB for that prompt and output budget.

## Safety and scope

The [Rust host](../../../crates/ds4-core/src/v41_run.rs) applies the
same estimate to Windows text requests with or without an Engram
prefix. The [native estimator](../../../ds4_ds41_forward.inc)
keeps the original reserve on short prompts, 512- and 1,024-row
configurations and parked workspaces. Images retain the full estimate
plus their separate budget. Only a full 2,048-row text feed qualifies.

For that case the estimate and [generation](../../../ds4_ds41_draft.inc)
share the same context bound. They add the prompt, nonnegative output
budget and speculative allowance in 64 bits, then clamp to the model's
limit. An exact cache hit still reserves all the rows, pinned Engram
feed, candidate lists and index scratch required for a **cold prefill**.
If the checkpoint is stale or a copy fails, the
[restore fallback](../../../ds4_ds41_kvreuse.inc) can release the short
allocation and retry from position zero. The model, precision, prefill
block boundaries and memory margin are unchanged.

The [host test](../../../tests/test_ds41_graph_feed.c) covers all prompt
lengths below 2,048, the model limit, a large output budget and a
failed restore. It checks that subtracting the respective KV accounts
leaves identical byte estimates. It also exercises a failed fallback
allocation. The failure injections use host tensors.

## 262K capacity estimate

The local model has KV sources at layers 2, 8, 14 and 20. The first
three compress by two, the fourth by one. Each group stores 288 bytes
of compressed KV and 72 bytes of index keys. This costs 900 bytes per
token on average, or **225 MiB per 262,144 tokens**. The native host
test also accounts for the sliding window, compressor buffers, draft
history and position storage.

| Estimate | One request | Three independent requests |
|---|---:|---:|
| Compressed KV and keys only | 225 MiB | 675 MiB |
| KV account with default prefill buffers | 428 MiB | 1.25 GiB |
| Cached prefill including KV, before margin | 1,904 MiB | 5.58 GiB |
| Cached admission with margin | 3.72 GiB | 11.16 GiB |
| Cold admission with margin | 5.04 GiB | 15.13 GiB |

Read each row separately. The prefill example uses 262,144
input tokens and a ten-token generation budget. The three-request
column is arithmetic for independent workspaces sharing one weight
set. No three-way decode ran. The live serving plan rejects
`--max-seqs 3` with `banks_unsupported` for V4.1. Queued requests and
concurrent GPU decoding have different throughput and memory behavior.

## Measured on 2026-12-17

Two fresh processes ran the [cached-turn workload](prefill.md#adaptive-sizing)
with the same 2,048-row chunk size, BF16 expert prefill, four readers
and prefix checkpoint enabled. The [34-request trace](admission.csv)
matched [the previous release run](release-cost.csv) on every prompt
and emitted token hash, first-token FP32 logit hash, cached count,
state bytes, row count and context size.

| Pass | Exact resend first token | Minimum available host RAM | Below previous threshold |
|---|---:|---:|---:|
| A | 55.8 ms | 3.34 GiB | 2 |
| B | 46.5 ms | 4.05 GiB | 0 |

The two affected appends added 64 and 2,048 tokens at 4,860 and
4,867 MiB free respectively. Both previously required 4,922 MiB.
They completed with the expected answer. The `old_refusal` column
applies the earlier formula to the same free-memory sample. It does
not assume that consecutive runs have identical memory pressure.
These measurements establish fewer admission refusals under those
conditions. They do not establish faster decoding or lower allocation
sizes. The benchmark executable had SHA-256
`8acc463e0f1a975619ac8275ef20efab2a2fb2d9badd91c74120099a2fabd1dd`.

The installed launcher then passed all four short checks and the
previously failing diagnostic sequence with 68 rollback checks.
First token took 6,104.5 ms on the 8,291-token retrieval and 37.4 ms
on the exact resend. The guide returned 128 tokens at 29.8 tokens/s.

Run the host gate from Linux and the model check from Windows in a
fresh output directory.

```bash
python3 tests/ds41_generate_boundary_gate.py
```

```powershell
python native/windows/hvq_prefill.py release-cost target/hvq-admission/check
```

The generated `release-cost.csv` includes the admission fields on
builds with `[v41-admit]` tracing. The published CSV keeps a subset
of columns for comparison.
