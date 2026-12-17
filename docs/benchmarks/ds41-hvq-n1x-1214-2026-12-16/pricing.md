# DSpark verification cost on 1214 hVQ

Excluding graph capture time across all widths improved
predictions, but one unusually slow baseline request accounted for
almost the entire measured decode saving.
The [8K and 24K follow-up](steps.md#live-scheduling-comparison)
found faster cold 8K decode and mixed full-request results.
The later [recovery trial](recovery.md) limits the adjustment to
a single costly capture after sustained single-token decisions.
The Windows hVQ launcher now enables that narrower rule.

## Calibration

On December 17, 2026, the Windows ARM64 N1X ran 12 greedy requests
per process with 112 output tokens each. Each pass began with the same
24-token warmup. The four shortest prompts (21–22 tokens) restored a
parked workspace. Four prompts of 213–215 tokens used a fresh workspace
and four of 2,325–2,328 tokens crossed the 2,048-token prefill boundary.
KV reuse was off. Each length group included code and prose in each
split. The model used BF16 VQ, four Engram readers, prefetch and guarded
graph reuse. [Request records](pricing-requests.csv) include the split,
mean decode clock, TTFT and hashes. Across the three passes the request
means ranged from 2,143 to 2,346 MHz.

The [Windows trace](../../../ds4_ds41_draft.inc) cycled through 5, 1,
4, 2, 3 and 0 proposed tokens in each request, then reversed the cycle in
a second process. Verifying k proposals runs k+1 target rows. At zero the
draft still ran. A third process used the normal scheduler. The three
passes produced identical prompt IDs, output IDs, text and first-token
FP32 logit hashes on all 12 prompts. These are greedy parity checks.
They do not measure task accuracy or sampled generation.

The [median table](pricing-shapes.csv) uses 589 rounds from the six
training prompts in both forced schedules. The other six prompts test
the predictions. The live fit uses earlier steady rounds in each request,
including the first graph capture. The harness reproduced that fit from
the trace before scoring each prediction. Costs use the scheduler's
verification timer. This excludes drafting, and direct dispatch measures
the forward pass separately from snapshot and argmax.

**Mean absolute error in milliseconds** on rounds with a live estimate

| Schedule | Rounds | Live fit | Width median | Width and route median | Fit excluding checks | Fit excluding checks and launch |
|---|---:|---:|---:|---:|---:|---:|
| Forward | 261 | 4.13 | 3.68 | 4.13 | 3.92 | 4.88 |
| Reverse | 263 | 6.59 | 7.09 | 6.06 | 6.12 | 6.11 |
| Automatic | 274 | 5.37 | 9.35 | 7.51 | 4.50 | 4.01 |

The [error breakdown](pricing-errors.csv) separates direct dispatch,
capture and replay. Rows marked `matched=0` cover 30, 30 and 10 rounds
respectively before a live prediction was available. Route medians use
the actual dispatch route, giving them information the scheduler may
lack at decision time. The two adjusted fits remove only the indicated
host times from **previous capture samples**. The measured response
still includes all overhead.

In automatic mode excluding capture checks reduced replay error from
3.59 to 2.55 ms across 240 rounds. Capture error changed from 19.74 to
19.44 ms across 17 rounds. Direct error rose from 16.19 to 17.05 ms
across 17 rounds. Excluding launch time as well hurt the forward sweep.
A fixed width table missed the automatic timings even with the route
supplied, so the live test retained the linear model.

An initial automatic run stopped before request 11 when only 3,792 MiB
was available for a cold request requiring 4,892 MiB. The table uses
the complete retry with identical memory limits. No partial runs were
combined.

## Live comparison

The [paired runs](pricing-pairs.csv) used four fresh processes in
A/B then B/A order. A used the usual fit. B subtracted the time inside
`dg_capture` from each graph verification sample before updating the
fit. The offline check timer also included validity checks, so it was
an approximation. No launch time was removed in the live trial.
Each pass reused the 12 prompts. Times sum the client requests after
warmup. Decode time is wall time minus time to first token. Clock is
the mean of the 12 per-request decode clock averages.

| Run | Policy | Mean MHz | Rounds | Decode s | Wall s |
|---|---|---:|---:|---:|---:|
| 1 | A | 2,268 | 542 | 36.005 | 47.317 |
| 2 | B | 2,238 | 545 | 36.122 | 47.317 |
| 3 | B | 2,236 | 553 | 36.234 | 47.784 |
| 4 | A | 2,221 | 561 | 37.418 | 49.044 |

The adjustment took 0.32% longer to decode in the first pair and
3.16% less time in the reverse pair. Pooled decode fell 1.45% and
wall time fell 1.31%. All 48 requests matched on greedy tokens, text
and first-token logits, including against the calibration baseline.

| Input tokens | A decode s | B decode s | B time change | Faster with B |
|---|---:|---:|---:|---:|
| 21–22 | 22.228 | 22.436 | +0.93% | 3/8 |
| 213–215 | 23.089 | 23.190 | +0.44% | 6/8 |
| 2,325–2,328 | 28.105 | 26.730 | −4.89% | 8/8 |

One comparison accounts for 1.065 s of the 1.067 s overall decode
saving. On the sliding maximum prompt the final baseline needed 49
rounds at 2,049 MHz versus 29 at 2,194 MHz in run 3. Clocks and the
schedule both changed. The table retains this pair. As a sensitivity
check, omitting just that comparison leaves a **1.28%** saving on the
seven other longer requests and essentially equal decode time overall
(69.516 vs 69.514 s).

Keep the usual fit. The longer group covers only four distinct prompts
at one narrow length range. Before adding a length threshold, repeat
on independent prompts with comparable clocks and larger contexts.

## Reproduce

Build the Windows server from this checkout. With port 8081 free and
the 1214 hVQ model installed, run from the repository root.

```powershell
python native/windows/hvq_pricing.py target/hvq-pricing
python native/windows/hvq_pricing.py target/hvq-discount --paired
```

Use fresh directories for new runs. Pass `--server` for an isolated
build or `--report-only` to recheck existing traces. The
[harness](../../../native/windows/hvq_pricing.py) saves raw round data
locally. It checks the binary, settings, dispatch order, sampled clocks,
AC power, prompt and emission positions, output hashes and first-token
logits. Use the same executable within a comparison. The calibration
server SHA-256 was
`b67d1ff5fe40722a8e0cae7e23923a150166f4cd9c094ae136a1b7e5c710948a`.
The paired server added the experimental capture adjustment and used
`88dbd7428e6497d4fef2871e33b5def413973522479d233958d94b08e7d4f922`.

The Windows-only `DS41_N1X_VERIFY_TRIAL` modes require greedy text
and an unpinned scheduler without confidence bins. Traces
include input and output IDs. Use synthetic prompts. This test does
not start multiple streams or require a second model.

## Follow-up without diagnostics

The [plain HTTP comparison](pricing-plain.csv) removes both the
full-row logit dump and per-token tracing. Four fresh processes
tested the usual cost model and the adjustment in A/B then B/A order.
The first pair ran the prompts below from top to bottom. The second
pair reversed them, putting 24K first and 8K last. There was no warmup
or KV reuse. All runs used BF16 prefill, 2,048-row blocks, four Engram
readers, two outstanding weight reads and automatic verification.

Each request asked for up to 384 greedy tokens. The 8K novel stopped
after 129. All other prompts reached the cap. The [runner](../../../native/windows/hvq_pricing.py)
uses the HTTP response's token IDs, including any EOS, and hashes
the output text separately. The prompt hash covers UTF-8 user text.
It also checks AC power, GPU clocks, output lengths, finish reasons
and the number of verification rounds against the server's step
ratio. This tests output parity on the chosen prompts. It does not
establish quality on sampled tasks.

The four runs matched all output IDs and text hashes, with 1,281
output tokens per run. The table gives two observations per mode for
each prompt. Decode includes client time after the first token. Wall
time covers the whole request, excluding process startup.

| Input tokens and task | Default decode | Exclude capture | Default wall | Exclude capture |
|---|---:|---:|---:|---:|
| 8,449 novel | 5.000 s | 4.991 s | 13.795 s | 14.235 s |
| 8,226 Python ledger parser | 8.482 s | 8.710 s | 14.531 s | 14.717 s |
| 2,326 duplicate parcel procedure | 12.136 s | 12.212 s | 14.441 s | 14.440 s |
| 24,651 novel | 15.158 s | 13.898 s | 36.112 s | 35.261 s |
| **All four** | **40.776 s** | **39.812 s** | **78.878 s** | **78.653 s** |

The traced 13.1% gain on the 8K novel fell to 0.18%. The new run
also changed the token cap and order, so the difference cannot be
attributed to logging alone. Excluding capture increased total wall
time by 1.35 s in the first pair and decreased it by 1.80 s in the
second. Free host memory stayed above 5.3 GiB.

One cold 24K comparison dominated the 2.36% mean decode improvement.
The default scheduler verified five batches and used single-token
steps on 374 more rounds. This took 16.63 s at 2,319 MHz. Excluding
capture produced 167 verifications and 67 single-token rounds in
13.90 s at 2,253 MHz. Lower clock speed does not explain the slower
baseline. With 24K last, the default instead took 13.69 s versus
13.89 s. Omitting only the cold 24K pair as a sensitivity check,
the other seven comparisons took 64.93 s of decode by default and
65.72 s excluding capture. Keep the default scheduler. The narrow
problem to investigate is sustained single-token dispatch after
only a handful of verification samples.

The [benchmark](../../../native/windows/hvq_pricing.py) uses
`DS41_N1X_VERIFY_TRIAL=discount` for the adjustment on Windows
greedy text. Forced widths and per-round logs still require tracing.
The comparison used one binary throughout. Its SHA-256 is included
in every row. Run the following from the repository root with the
Windows build. Use a fresh directory or append `--report-only` to
check an existing run.

```powershell
python native/windows/hvq_pricing.py target/hvq-plain --plain
```

## Simplified decode loop

After the timing comparison, the [generation loop](../../../ds4_ds41_draft.inc)
merged the wait paths for the first draft and subsequent drafts
launched during output. A failed launch is consumed once. A client
disconnect still drains any pending graph before cleanup. The pure
decode path also lost a redundant timer and unreachable scheduler
update. No default verification rule changed.

The [host tests](../../../tests/test_ds41_generate_boundary.c)
passed all 55 cases. Eight new cases cover unavailable draft launches,
failed waits and cancellation with a target or draft graph in flight.
Run `python3 tests/ds41_generate_boundary_gate.py` in Linux or WSL.
One [post-change pass](pricing-simplified.csv) in the original order
matched the baseline on all 1,281 output tokens, finish reasons and
text hashes. This pass checks correctness and is excluded from the
timing comparison.
