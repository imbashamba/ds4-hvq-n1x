# Reusing attention storage across 1214 hVQ requests

The [release profile](prefill.md#rollback-storage-and-request-teardown)
found that freeing the attention tensors took about 96 ms after a
full append. Two of those allocations dominate the byte count. At
2,048 rows, each has 64 heads × 512 floats × 2,048 rows × 4 bytes,
or 256 MiB. The experiment retains one pair per Windows engine.

## What the engine keeps

The [state release path](../../../ds4_ds41_forward.inc) destroys CUDA
graphs and all views before it transfers the two allocations. It keeps
the query and attention output storage only. The next full state
recreates its views. Every request still allocates and initializes its
own attention windows and other state. This is independent of both
prefix checkpoints and short verification graph reuse.

[Generation](../../../ds4_ds41_draft.inc) permits retention only after
a completed, successful greedy text request with the native Engram
feed and full 2,048-row state. A short **cached suffix** in a long
prompt allocates its own smaller buffers. It leaves the full pair idle
without extending the five-second deadline. A truly short prompt,
incompatible generation mode or engine shutdown releases the pair.
A [failed restore](../../../ds4_ds41_kvreuse.inc) can use the pair
when it retries with the full state.

The serial owner checks the deadline at idle and checkout. While
generation is busy, eviction can wait for the owner to regain control.
Parking and checkout require at least 4,096 MiB available, or the
higher reserve set by `DS41_N1X_GRAPH_RESERVE_MB`. The engine releases
the idle pair on a failed memory query. The
[admission check](admission.md) keeps the full cold allocation and
2× margin. Before refusing for insufficient memory it releases any
idle pair and samples available physical memory again.

## What changed during testing

The first prototype released the pair as soon as a smaller cached
suffix arrived. That moved the free into the next request. In the
[first 85 requests](attention-first.csv), exact resends averaged
123.2 ms versus 60.6 ms with fresh allocation. Mean attention release
time after full appends fell from 80.95 to 18.33 ms, but each pass
got only five hits. A completed baseline pass with a 519 ms gap in GPU
telemetry was excluded and repeated under the same 350 ms limit.

The revised [comparison](attention.csv) used five new processes on
AC power, the same binary, four readers, BF16 prefill, packed queries
and grouped verification. Each process handled 17 requests including
a short warmup, two ledger prompts, an exact resend, a follow-up and
12 appends. Each append sequence visits 1,025, 2,048, 2,048, 64,
2,048 and 2,048 new tokens twice. The first four processes alternated
fresh, reuse, reuse and fresh. The last one raised the reserve to
32,768 MiB to suppress retention. Its timings are excluded.

## End-to-end results

| Measurement | Fresh | Reuse |
|---|---:|---:|
| Total wall time for 12 appends, first pair | 29.149 s | 28.484 s |
| Total wall time for 12 appends, reverse order | 30.368 s | 28.563 s |
| Mean first token across appends | 2,168 ms | 2,118 ms |
| Exact resend, mean first token | 60.9 ms | 50.6 ms |
| Full append, mean state allocation | 85.44 ms | 48.66 ms |
| Full append, mean attention release | 81.76 ms | 11.32 ms |
| Full append, mean total teardown | 215.63 ms | 139.94 ms |
| Full append, mean first token | 2,802 ms | 2,722 ms |

Each enabled process reused the pair nine times. The append sequence
took 1.235 seconds less on average (4.15%). The first second of full
append requests averaged 1,590 MHz with fresh allocation and 1,733 MHz
with reuse. Later clocks averaged 2,172 and 2,174 MHz respectively.
The timing includes that variation. Two passes per arm do not predict
a fixed speedup for another workload.

Both builds matched the [earlier baseline](admission.csv) on every
prompt and output token hash, first-token FP32 logit hash, cached
length, state row count, state bytes and context size across 170
requests. The reserve checks declined all ten opportunities to park
per run. A separate local test of the Rust admission block simulated
the 2,327-token request with and without a releasable pair. The
32 checks included a 3,087 MiB refusal and 3,088 MiB acceptance after
rechecking available memory. No test deliberately exhausted RAM.

The revised engine released the pair after the last turn during a
seven-second idle period. Windows process private memory, sampled
at 2–4 s and 5.8–6.8 s, fell by 681 and 275 MiB in the two reuse
runs. The final readings were still 192 and 384 MiB above their
fresh counterparts. The engine calls `cudaFree` for both tensors.
Process-wide memory counters also include other allocations and
driver behavior. They cannot establish how much physical RAM a
specific free restored.

## When to use it

Leave reuse off for mixed conversations. For rapid long appends,
set `$env:DS41_N1X_ATTN_REUSE='1'` before launching the Windows hVQ
server. The default is off. A single cold prompt gets no reuse benefit.

In a separate 14-request comparison with KV reuse disabled, each
process alternated 11-token and 2,327-token prompts. All prompt and
generated tokens, response text and first-logit hashes matched.
The full requests reused the pair once. A seven-second pause caused
expiry and a fresh allocation. The two unrelated short prompts after
a full request paid for immediate eviction. Their first tokens took
282 and 230 ms with reuse versus 159 and 155 ms with fresh allocation.
Those two observations explain why this remains opt-in.

## Reproduce

Build the Windows server and use a fresh directory for the
[comparison runner](../../../native/windows/hvq_attention.py).
The [host tests](../../../tests/test_ds41_graph_feed.c) also cover
isolation, late pressure, malformed and partial states, deadline
handling and recovery after a stale prefix hint.

```powershell
python native/windows/hvq_attention.py target/attention-check
python native/windows/hvq_attention.py target/attention-check --report-only
```

```bash
python3 tests/ds41_generate_boundary_gate.py
```
