# 1214 hVQ serving and Engram measurements on N1X

**The hVQ launcher now defaults to four asynchronous Engram readers
per shard.** A final, single
BF16 check kept the original weight layout and matched the original
128-token novel continuation byte for byte. It reached 812.7 prefill
and 24.8 decode tokens/s on the novel, against 633.7 and 17.9 across
the two original BF16 controls. The ledger ran at 1,131.2 tokens/s.
This extra check is the last row of [trace.csv](trace.csv). Treat it
as preliminary. FP8 gave additional prefill speed and changed generated
text. Leave the choice of precision explicit.

## What matches Spark

The [Spark 1214 report](../../evidence/experiments/deepseek41-1214-spark-2026-12-15.md#serving)
gives the task mix, temperature and scores. The [original benchmark
description](../../evidence/experiments/deepseek41-hvq-evaluation-2026-11-11.md)
places the fact one eighth of the way into the prompt. Neither gives
the full prompts and seeds. The [local fixture](../../../native/windows/hvq_serving.py)
reconstructs those conditions. Only comparisons **within N1X** use the
same input bytes, seed list, runtime and hardware.

Every fresh process answers a short warmup and a 24,027-token greedy
retrieval. A clerk logs 1,499 parcels. After 187 records the prompt gives
the sapphire tracking number. The server must report zero cached tokens
and return exactly `72519` with a normal stop after trimming whitespace.

## Seeded requests

The serving run then issues 44 serial requests to Chat Completions at
temperature 1.0 with seeds 1215 through 1258 and a 256-token cap.
The two languages share 12 multiplication problems. Each answer must show
nonempty reasoning in the reasoning field, stop and return the integer
alone in the answer field. Twelve calls must specify the weather function
with the exact city and unit. The remaining eight require a nonempty
answer and normal stop in multilingual chat, code or translation.
No generated code runs. These last checks measure completion only.

| 1214 hVQ run | Retrieval tok/s | First token s | Median decode tok/s | Median tokens/step | Mean math output tokens |
|---|---:|---:|---:|---:|---:|
| GB10 Linux, upstream inputs | 1,828 | — | 43.7 | 3.1 | 75 |
| N1X Windows, original BF16 | 1,158.0 | 20.77 | 28.10 | 2.73 | 20.04 |
| N1X Windows, aligned BF16, four async readers | 1,156.2 | 20.81 | 27.20 | 2.765 | 19.96 |
| N1X Windows, aligned FP8, four async readers | 1,554.0 | 15.48 | 28.45 | 2.67 | 20.58 |

Each [N1X run](serving.csv) completed the recall, 24 arithmetic, 12 tool
and eight completion checks. All [132 sampled requests](serving-requests.csv)
had zero cached tokens. Decode and tokens per step are medians of the
44 requests per run, excluding warmup and retrieval. Each pair used
identical request hashes. The response hash includes the whole assistant
message, including reasoning and generated tool call IDs.

The [step audit](steps.md) corrected 33 of the 132 readings. The three
overall medians above stayed the same using the server's two-decimal
precision. The task medians below use the corrected counts.

With alignment and readers held fixed, FP8 cut 5.32 seconds from the
retrieval wait. Small differences in sampled decode rates are harder to
interpret. The sampled continuations vary and the Spark arithmetic outputs
averaged over three times as many tokens. A platform speed ratio from
these figures would conflate input, output length and runtime differences.
These easy tasks cannot establish general quality parity.

### Why the workload matters

The FP8 run used the same model and settings across all three groups.
Medians come from [individual requests](serving-requests.csv).
The last column counts speculative rounds from the server log that
did not use a verification graph, divided by all rounds with drafts.

| Task | Requests | Output tokens | Tokens/step | Decode tok/s | Direct verification |
|---|---:|---:|---:|---:|---:|
| Arithmetic | 24 | 19 | 2.47 | 26.60 | 48.7% |
| Tool calls | 12 | 53 | 4.82 | 50.15 | 22.0% |
| Chat, code and translation | 8 | 37.5 | 2.12 | 25.55 | 17.8% |

Short answers have fewer chances to reuse graphs. The [verification
path](../../../ds4_ds41_draft.inc) warms a new batch width by dispatching
directly before replay can start. Across these tasks the largest decode
rates occurred on the structured calls with the most tokens per step.
The Spark report gives no matching breakdown for 1214.
The [CUDA graph follow-up](graphs.md) compares replay with direct
dispatch under both automatic and fixed-width verification.

## Graph measurements

The separate trace runs follow retrieval with the original sweep's
calibration and 24K target from the Italian novel (24,651 actual tokens,
zero KV reuse, 128 greedy output tokens). Only the novel contributes to
the graph breakdown. The [reporter](../../../native/windows/hvq_serving_report.py)
matches the logged graph widths to each speculative verification, keeps
single-token graphs separate and checks that the combined average agrees
with the engine. Verification includes pre-launch work and device waits.
Asynchronous preparation can finish on the host while reads are still in
flight. Judge the effect by verification time and decode throughput.

The five configurations below ran top to bottom and then in reverse
order, with a fresh process per row per pass. The three seeded runs
between passes ran in [CSV order](serving.csv). Values below are arithmetic
means of the two [individual runs](trace.csv). Rates are in tokens/s.
The last two columns include only graphs verifying one or more drafts.
Each reader count is per Engram shard.

| Precision | Readers | Retrieval prefill | Novel prefill | Novel decode | Graph prep ms | Graph verify ms |
|---|---|---:|---:|---:|---:|---:|
| Original BF16 | 1 sync | 992.10 | 633.70 | 17.90 | 31.65 | 89.59 |
| Aligned BF16 | 1 sync | 1,066.55 | 694.90 | 18.45 | 33.16 | 87.29 |
| Aligned FP8 | 1 sync | 1,257.40 | 761.45 | 19.75 | 35.68 | 89.15 |
| Aligned FP8 | 4 sync | 1,260.70 | 776.60 | 23.85 | 14.63 | 70.76 |
| Aligned FP8 | 4 async | 1,491.05 | 997.45 | 27.05 | 0.008 | 61.41 |

- **Precision.** With alignment and synchronous reads fixed, FP8 raised
  retrieval prefill 17.9% and novel prefill 9.6%. The layer trace shows
  39 FP8 layers. Layer 2 used its BF16 fallback. The first differing
  greedy novel token was number seven. The BF16 and FP8 continuations
  each repeated within their own precision. Different continuations
  can change draft acceptance and the scheduler's choice of graph width.
- **Readers.** Holding FP8 fixed also holds the novel output hash fixed.
  Four synchronous readers improved decode 20.8%. Asynchronous dispatch
  added 13.4%, for a combined 37.0% over one reader. Only the asynchronous
  change materially accelerated long prefill in this comparison. The
  [reader pool](../../../crates/ds4-core/src/v41_run.rs) handles up to
  six positions, while large blocks already use parallel reads.
- **Timing.** The 0.008 ms figure measures host submission. Graph
  verification still took 61.41 ms. Including direct steps, drafting,
  rollback and token selection, whole speculative rounds averaged 73.95 ms.
  The archived 59.18 ms on GB10 covers 32 lengths on 1017. Comparing it
  to a single 1214 length cannot isolate platform overhead.

Combining alignment, FP8 and four async readers reduced the novel's
mean time to first token from 38.96 to 24.75 seconds. The same process
settings produced different retrieval rates across the traced and
untraced runs. Caches and clocks were uncontrolled, and tracing logs
every input token. Use the paired measurements within each table.

## Prefill chunk size and memory

A separate FP8 check used the same server, four asynchronous readers
per shard, aligned weights and the 24,027-token ledger. Each fresh
process generated up to 24 tokens for `Give me the first hundred digits of pi.`
before timing the ledger. Between ledger requests it answered
`Reply with one digit.` with a one-token cap. Every successful ledger
request reported zero KV reuse. File caches remained warm. Rates are
server prefill tokens/s, and the free memory column is the lowest
physical memory available in MiB sampled every 250 ms.

| Run order | Rows | First | Second | Min free MiB |
|---|---:|---:|---:|---:|
| 1 | 1,024 | 1,306.8 | 1,619.0 | 4,526 |
| 2 | 2,048 | 1,535.5 | HTTP 500 | 3,425 |
| 3 | 2,048 | 1,524.8 | 1,632.0 | 3,099 |
| 4 | 1,024 | 1,675.4 | 1,678.9 | 5,854 |

The [admission check](../../../crates/ds4-core/src/v41_run.rs) needed
twice a 2,675 MiB peak estimate on run 2. It saw 5,201 MiB available
and refused the second request. The process remained above the separate
2 GiB stop threshold. Available RAM increased during the experiment.
The larger chunk did not consistently increase throughput. Setting
`DS41_N1X_CHUNK=1024` before starting hVQ reduces scratch requirements
on machines with little free memory. Without that override the launcher
allows up to 2,048 rows.

After more RAM became available, a separate 2,048-row process completed
three ledger requests at 1,676.7, 1,695.7 and 1,699.1 tokens/s. Free
memory just before each request was 7,846, 6,357 and 6,095 MiB, with a
4,497 MiB minimum during the run. The extra headroom covered the admission
requirement. Differences in cache warmth make the effect on speed uncertain.

## Reproduction

Use the [sweep prerequisites](README.md#reproduction), the same 1214
artifacts and the same Windows executable as [the sweep](sweep.json).
One GPU, one server at a time, automatic DSpark, 1,024-row chunks,
parallel prefill and a 2 GiB free-memory stop threshold. No OS cache
flush, application row cache, layer replay or forced GPU clocks.
The original 14 serving and graph runs had a 3.88 GiB minimum free
memory reading. The later chunk tests are reported separately above.
The Spark report used disk KV. The local process uses live exact reuse
with disk KV disabled.

From the repository root, use a new directory per process. The examples
below compare the aligned BF16 and FP8 serving runs with the same Engram
settings. Use `trace` in place of `serving` for the separate corpus run.
Use `--precision flat` for the original layout. Omit `--async-engram` for
synchronous reads and omit `--readers 4` for a single reader.

```powershell
python native/windows/hvq_serving.py serving target/bf16 --precision aligned --readers 4 --async-engram
python native/windows/hvq_serving.py serving target/fp8 --precision fp8 --readers 4 --async-engram
python native/windows/hvq_serving_report.py target/serving.csv target/bf16 target/fp8
python native/windows/hvq_serving.py trace target/flat-async --readers 4 --async-engram
```
