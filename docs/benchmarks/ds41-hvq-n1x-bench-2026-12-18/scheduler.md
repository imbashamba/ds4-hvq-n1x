# Draft scheduling on 1214 hVQ, Windows N1X

**Keep the current automatic policy.** Pausing low-yield drafts saved
1.33% of total decode time across four passages. The gain reversed
with run order. A separate timing experiment reproduced a large
slowdown, but avoiding that failure does not raise typical throughput.

## Pausing before draft launch

In automatic greedy mode, pause for five target steps if the last six
drafts earned at most three extra tokens and the latest earned none.
Then draft again. Skipped launches leave the draft history unchanged.
Normal target verification and draft window refill remain in place.

The [16 requests](draft-pause.csv) used four fresh processes in
control, pause, pause, control order. At each size all four prompts
and all 128 generated token IDs matched. The 2K and 8K passes also
matched the [plain controls](width.md). The 4K and 16K passages were
additional prefixes of the same book. This checks greedy parity only.
No sampled, tool or arithmetic requests were tested in this trial.

| Prefix | Pooled tok/s, control → pause | Decode time saved, first pair | Reverse pair | Mean draft launches, control → pause | Mean accepted drafts, control → pause |
|---|---:|---:|---:|---:|---:|
| 2K | 38.84 → 38.43 | −3.40% | +1.21% | 57 → 56 | 71 → 72 |
| 4K | 30.56 → 31.18 | +6.65% | −3.16% | 76.5 → 33 | 55.5 → 34 |
| 8K | 30.71 → 30.91 | +0.64% | +0.64% | 86 → 33 | 42 → 20 |
| 16K | 31.80 → 32.89 | +6.90% | −0.53% | 67.5 → 37 | 59.5 → 40 |
| All | 32.66 → 33.10 | +3.12% | −0.51% | 71.75 → 39.75 | 57 → 41.5 |

Pooled rates divide total timed tokens by total decode time. Decode
fell from 31.111 to 30.696 s. The mean of the request SM clocks rose
from 2,227 to 2,249 MHz. Five of 244 decode samples indicated software
power capping, none indicated software thermal slowdown. Minimum
available RAM was 5.27 GiB. The runner stopped after the first control
because it counted a warmup log line. All four measurements survived.
The remaining three processes ran after correcting the check.

At 2K the rule never fired. At 8K, bypassing 75 launches per request
cut the number of drafts that ran and offered zero proposals from
33 to 12. Losing 22 accepted tokens required more single-token target
steps. Total decode fell by only 53 ms across the two 8K requests.

## Common verification widths

In the two unperturbed 8K timing controls below, 151 of 173 batches
had one or two target rows. The [fixed-width traces](width.md#where-the-extra-gpu-time-went)
covered four and six. An additional CUDA-only trace of the original
automatic benchmark matched both plain outputs. At the two common
sizes, `v41_q4k_gemv1_stage_kernel` had the most exclusive time of
any individual kernel.

| Prefix | Target rows | Graph launches | Median graph ms | Q4_K stage exclusive ms, total |
|---|---:|---:|---:|---:|
| 2K | 1 | 10 | 30.4 | 80.8 |
| 2K | 2 | 21 | 40.8 | 188.6 |
| 8K | 1 | 42 | 34.4 | 359.0 |
| 8K | 2 | 28 | 43.3 | 279.3 |

For these 70 graphs at 8K, start with grid sizes **1280×1×1**
(5,488 launches, 268.8 exclusive ms) and **128×8×1** (2,758 launches,
183.7 exclusive ms). Together they covered 452.5 ms of a 5,617 ms
traced decode. Cutting those intervals by 10% with everything else
fixed would save about 45 ms, or 0.8%. A larger gain would require
improvements across more shapes or kernels.

The [graph CSV](automatic-graphs.csv) uses the width study's interval
union method. Repeat its Nsight command without the fixed width.
Group target graphs by argmax count. For each kernel or grid, subtract
the union of all other target kernel intervals from the target union.
Overlaps across grid sizes count only in the combined kernel metric.
One 8K single-row graph spanned 549 ms, with overlapping RoPE and
Q4_K pipe kernel intervals of 512 ms. That overlap contributes to
neither kernel's exclusive time. The trace ran at 2,095 MHz mean SM
clock at 8K. Use the unprofiled controls for throughput.

## Effect of an early timing outlier

In a separate diagnostic build, the third measured two-row verification
at 8K contributed either its actual cost or that cost plus 500 ms to
the scheduler. No sleep was introduced. The delay changed only the
estimate used to choose future widths. The earlier [577 ms gap](width.md#engram-waits-and-an-automatic-scheduling-outlier)
was between Engram requests. Its source and the original scheduler's
cost sample remain unknown.

| [Run](scheduler-runs.csv) | Extra ms | Selected round | Target rows | Final consecutive five-proposal choices | Decode ms | tok/s | SM MHz |
|---|---:|---:|---:|---:|---:|---:|---:|
| Forward control | 0 | 9 | 156 | 0 | 4,033 | 31.49 | 2,289 |
| Forward delayed | 500 | 6 | 404 | 64 | 6,528 | 19.46 | 2,247 |
| Reverse delayed | 500 | 9 | 384 | 58 | 6,517 | 19.49 | 2,228 |
| Reverse control | 0 | 6 | 158 | 0 | 4,241 | 29.95 | 2,253 |

The reverse delayed run reproduced the original 58-round streak.
The [scheduler](../../../ds4_ds41_draft.inc) fits verification cost
as a line against the number of proposals. Both delayed runs ended
with negative slopes (−32.32 and −7.47 ms per proposal). In that
regime predicted yield cannot decrease as width increases and each
additional row reduces the predicted cost. With positive costs the
widest batch wins even at low confidence. Only new six-row samples
arrive, leaving the slow two-row observation unchallenged.

The [offline replay](../../../native/windows/hvq_scheduler_replay.py)
reproduced all 314 width decisions and fitted coefficients from the
[round data](scheduler-rounds.csv). Replacing the added delay with
zero changed all 122 choices in the two final streaks to narrower
widths. At 150 ms the forward delayed trace still picked five on
63/64 subsequent decisions, while the reverse delayed trace picked
five on 1/62. The effect depends on the sample history. These replays
hold all later measurements and confidences fixed, so they cannot
predict alternate elapsed time. The live comparisons above measure it.

```powershell
python native/windows/hvq_scheduler_replay.py docs/benchmarks/ds41-hvq-n1x-bench-2026-12-18/scheduler-rounds.csv
```

`p1` through `p5` are sigmoid confidence values. `predicted` and `hits`
are cumulative first-position estimates and matches before the decision.
`draft` is the current draft cost estimate. `ms` is the measured cost
before adding `extra`. Zero means the round did not update the fit.
`trigger` marks the selected sample in both arms.

## Reproduce the live experiments

Both probes used Windows ARM64 on N1X, source `5e08b96c` plus the
[width benchmark changes](width.md#reproduce), the same 1214 hVQ
files, [settings](windows-settings.json), BF16 expert prefill and four
asynchronous readers per shard. Each process ran a 2K warmup and
generated 128 greedy tokens per prefix. Decode measures the 127
transitions from first to last emission. Keep raw token IDs local.

The [pause patch](pause.patch) and [timing probe](probe.patch) are
independent experiments. Apply **only one** to a disposable copy of
the source. Rebuild the [benchmark](../../../native/windows/README.md)
with that copy and follow the [raw corpus command](README.md#reproduce-the-workload).
Keep the same AC and 2 GiB memory guards as the [width runner](../../../native/windows/hvq_width.py).
Use a new CSV and `--token-log` path per run.

| Experiment | Maximum context | Step multiplier | Process variable in launch order |
|---|---:|---:|---|
| Draft pauses | 16384 | 2 | `N1X_TEST_PAUSE` = 0, 1, 1, 0 |
| Timing probe | 8192 | 4 | `N1X_PROBE_EXTRA_MS` = 0, 500, 500, 0 |

The timing probe changes only the 8K pass. Each `[probe-pick]` line
records the decision and pre-decision state. Join `[probe-cost]` by
round to get the measured cost and added delay. The pause probe's
`[pause]` line counts bypasses before launch. Subtract those from
the native skip count to count drafts that ran but offered zero
proposals. The pause counter for drafted rounds is only active in
the experimental arm.

Measured benchmark SHA-256 hashes

- Pause trial `f17c942d749b71816d88b12e32f10bbb3a899bdf39b382d160c2eda436fde0df`
- Timing probe `2e8782020644dec99249de0ec71a523d821bbe2a7db848449cef447cc8f2bad2`
