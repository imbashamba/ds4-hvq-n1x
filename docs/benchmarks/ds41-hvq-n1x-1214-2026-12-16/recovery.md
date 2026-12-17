# Recovery after repeated single-token rounds

When the scheduler asks the target to check five draft tokens it
processes six rows. The first graph capture can dominate that sample.
If only single-row steps follow, more samples refine the one-row cost
while the expensive six-row estimate persists.

In the first 8K [traced run](steps-schedule.csv), the six-row sample
took 247.62 ms, including 153.94 ms in capture checks. The two-row
sample took 59.33 ms. After eight single-row decisions, seven of
them measured, the live fit predicted 41.93 ms per additional row.
Subtracting the 153.94 ms from that one sample reduced the slope
to 11.61 ms. The [host fixture](../../../tests/test_ds41_generate_boundary.c)
uses these rounded times and holds confidence at 0.5 with an 8 ms
draft. The preferred width moves from zero to one.

The [guarded correction](../../../ds4_ds41_draft.inc) waits
for eight consecutive single-row decisions. The widest batch must
still have just one measured cost, with a graph capture that took at
least as long as an average single-row step. Only the time spent
inside graph capture is removed from that sample. The wall clock
and reported verification times stay intact. The adjustment runs
at most once per request. Every proposed token still goes through
the target. Sampling, penalties, pinned widths and confidence bins
remain outside this experiment.

The [first series](pricing-recovery.csv) used eight fresh processes,
four starting with 24,651 tokens and four with 8,449. Each set
used observation, recovery, recovery, observation. The [second series](pricing-recovery-baab.csv)
repeated the comparison starting with recovery,
observation, observation, recovery. Observation
logs when the rule would fire without editing the fit. Every
process followed the cold novel with the same 8,226-token Python
task. No trace or logit dump ran. In the CSVs, trigger gives the
one-based output position at the end of the qualifying streak.
Zero indicates that the condition was never met.

## Results

Each row below compares equal numbers of runs in both modes. Cold
prompts have four launches per mode, followed by eight code requests
per mode across both lengths. Decode includes the client response tail.
Total time starts at the HTTP request and excludes server startup.

| Task | Observe decode | Recover decode | Observe total | Recover total |
|---|---:|---:|---:|---:|
| Cold 24K novel | 14.712 s | 13.812 s | 37.569 s | 36.223 s |
| Cold 8K novel | 4.764 s | 4.493 s | 14.013 s | 13.887 s |
| Subsequent code | 8.050 s | 8.054 s | 13.986 s | 13.999 s |
| All requests, mean | 8.894 s | 8.603 s | 19.888 s | 19.527 s |

The 24K decode time fell 9.11% in the first series and 2.89% in
the second, averaging **6.12%**. Its median fell from 14.19 to
13.73 seconds. The 8K mean improved 14.92% in the first series
and regressed 5.35% in the second. Its median rose from 4.38 to
4.41 seconds. No code request met the trigger.

| Cold novel | Series | Observe trigger positions | Recover trigger positions |
|---|---|---|---|
| 24K | First | 15, 78 | 78, none |
| 24K | Second | 78, none | 19, none |
| 8K | First | 14, none | none, none |
| 8K | Second | none, none | 17, none |

Only three of 16 requests with recovery enabled actually changed the
fit. In the first 24K control the initial capture took 166.7 ms.
Only four rounds verified any proposals and 376 used a single row.
Decode took 16.62 s at 2,298 MHz. In the second series the early
24K correction at token 19 removed a 147.7 ms capture from the fit.
This run verified proposals on 160 rounds and used a single row on
78. Decode took 13.74 s at 2,232 MHz. These runs had different
initial costs. They illustrate the failure and recovery paths and
cannot isolate the exact saving from the adjustment.

The first series also began each novel length with a particularly
slow control. Removing those two comparisons and their matched
experimental requests leaves a 0.54% decode saving and 0.03% more
total time on the other 14 comparisons. All runs are retained above.
The result supports protecting against unusually slow decode. It
does not establish a routine speedup. Differences before the first
token cannot be caused by this decode-only change.

The 32 responses matched the [previous untraced comparison](pricing-plain.csv)
on prompt text, token counts, output IDs, finish reasons and output
text. The 10,248 generated tokens cover three distinct greedy prompts.
General model accuracy remains unmeasured. Host memory
stayed above 5.6 GiB available, and peak reported GPU use was 98,229 MiB.

## Scope and reproduction

The Windows 1214 hVQ launcher sets `DS41_N1X_VERIFY_TRIAL=recover`
when the setting is absent. Set `$env:DS41_N1X_VERIFY_TRIAL='0'`
before launch to disable it. The standalone server requires an
explicit setting. The broader [capture adjustment](pricing.md#follow-up-without-diagnostics)
remains experimental.

Build the Windows server from this checkout. The [runner](../../../native/windows/hvq_pricing.py)
uses BF16, a 2,048-row prefill block, four Engram readers, two weight
reads, automatic verification and no KV reuse. Each request allows
384 output tokens. Use fresh directories or append `--report-only`
to validate recorded runs. The host gate exercises the production
scheduler with fixed confidence and checks the guard conditions.

```powershell
python native/windows/hvq_pricing.py target/hvq-recover --recovery
python native/windows/hvq_pricing.py target/hvq-recover-baab --recovery-baab
wsl -d Ubuntu-26.04 -- python3 tests/ds41_generate_boundary_gate.py
```
