# Counting output steps on Windows N1X

The [V4.1 server](../../../crates/ds4-server/src/generate.rs) used to
divide all output tokens by the number of rounds that verified at
least one draft token. That omitted rounds where the scheduler picked
zero. The [generation loop](../../../ds4_ds41_draft.inc) now counts
each main token, including the first token from prefill, together with
its delivered draft suffix as one step. A terminal EOS on its own
contributes no step. The separate speculative round count still
measures verifications. The scheduler skip counter now counts zero
widths instead of predicted returns below break-even.

In the third [queued read run](startup-queued.csv), the 8K request
returned 128 tokens. Four verifications accepted two tokens in total.
Another 121 rounds used the single-token path. The last main token
needed no further forward pass. The previous ratio was 128 / 4 = 32.
The corrected ratio is **128 / 126 = 1.02**. Measured throughput and
latency do not depend on this counter.

A separate timer used the end of the last verification graph as the
start of every subsequent gap, even after a single-token step. The same
trace reported a spurious 2,508 ms average. The timer now pairs a
completed target graph with the draft immediately following it. The
eight new requests averaged 0.36–0.75 ms each for this interval.

## Archived runs

The [reporter](../../../native/windows/hvq_benchmark_report.py)
can recover the counts for runs with a turn checkpoint. Subtract
the prompt length from the checkpoint position to get committed rows.
Each is a main token or an accepted draft. A final main token may
be delivered without a commit. A rolled-back batch can also retain
accepted rows beyond a stop or the budget. Thus steps equal
`max(committed, output) - accepted`, using the full acceptance
histogram. This requires a checkpoint for the same request and a
complete histogram. The audit rejects missing or inconsistent records.
One-token requests already reporting 1.00 are omitted.

| Historical run | Multi-token requests | Changed at two decimals |
|---|---:|---:|
| [Context sweep](steps-sweep.csv) | 32 | 32 |
| [Two-hour run](steps-soak.csv) | 699 | 163 |
| [Three serving runs](steps-serving.csv) | 132 | 33 |

The sweep mean was 1.70516 using unrounded ratios. The original CSVs
retain the reported values. The correction does not extend to GB10.
Serving medians use each request rounded to the server's two decimals.

## Live scheduling comparison

A shape's first CUDA graph capture can make later replays appear too
expensive. The [previous trial](pricing.md) covered shorter prompts.
Here four new processes ran the [startup workload](startup.md) with
two queued reads, BF16, no warmup and no KV reuse. The experimental
fit removes one-time capture checks from historical verification
costs. All actual waits remain in the measured timings.

| Run | 8K single-token rounds | 8K decode | 8K total | 24K decode | 24K total |
|---|---:|---:|---:|---:|---:|
| Default | 100 | 5.61 s | 15.01 s | 4.91 s | 24.13 s |
| Exclude capture | 7 | 4.86 s | 15.46 s | 4.92 s | 24.39 s |
| Exclude capture | 10 | 4.89 s | 15.62 s | 5.16 s | 24.78 s |
| Default | 94 | 5.61 s | 16.35 s | 5.10 s | 24.50 s |

The [eight requests](steps-schedule.csv) matched the earlier server's
prompt, token, text and first-token FP32 logit hashes for each size.
The runner independently reconstructed every output step from the
logged positions and checked the HTTP ratio. Decode here means wall
time after first token, including the response tail.

At 8K, excluding capture reduced mean decode from 5.61 to 4.87 s
(13.1%). Time spent drafting before a zero-width decision fell from
723 to 66 ms. This includes time overlapping emission and cannot be
counted as independent savings. Total 8K time improved by only 0.14 s
on average. Mean 24K decode increased by 0.04 s and total time by
0.28 s. The 8K request always ran first, so size and cold-start effects
are confounded. The diagnostic logits dump also writes extra rows
on the single-token path. The [follow-up](pricing.md#follow-up-without-diagnostics)
removed both diagnostic paths and varied the prompts and their order.

## Reproduce

Build the Windows server from this checkout. Use a fresh directory
for the live run or add `--report-only` for existing traces.
For archived data, pass an original run directory with its
`requests.jsonl` and `server.log`. The serving file combines the three
runs excluding the recall probe. The host boundary test runs in Linux
or WSL and covers skipped rounds, cancellation and capped suffixes.

```powershell
python native/windows/hvq_startup.py schedule target/hvq-steps
python native/windows/hvq_benchmark_report.py target/hvq-sweep-1214 --audit-steps target/steps-sweep.csv
wsl -d Ubuntu-26.04 -- python3 tests/ds41_generate_boundary_gate.py
```
