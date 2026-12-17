# CUDA graph reuse on 1214 hVQ

**Keep CUDA graphs enabled for mixed requests.** The 128-token Python
generation finished about 454 ms sooner with graphs. Short answers had
little opportunity to replay graphs. A persistent graph cache would
require changes to how the engine owns memory across requests.

## Automatic DSpark

Each cell gives the median of eight [requests per mode](graphs.csv)
except the last column, which counts verification rounds across all
eight requests with graphs enabled. A replay means a previously captured
verification graph ran again. The first launch after capture is separate.
The table excludes scheduler skips and the draft graphs from these counts.

| Request | Graphs wall ms | Direct wall ms | Graphs tok/s | Direct tok/s | Replays / verified rounds |
|---|---:|---:|---:|---:|---:|
| Thinking arithmetic | 996 | 967 | 26.90 | 32.40 | 0 / 48 |
| Python, 16 tokens | 798 | 728 | 32.95 | 39.00 | 1 / 40 |
| Weather tool | 1,999 | 2,039 | 49.35 | 46.90 | 50 / 88 |
| Python, 128 tokens | 3,092 | 3,545 | 46.00 | 39.55 | 191 / 271 |

The arithmetic and tool cases use sampling with fixed seeds. Arithmetic
outputs had median lengths of 16 tokens with graphs and 19 with direct
dispatch. The greedy Python outputs matched byte for byte across modes
at each cap. Automatic scheduling changed the work even for matching
outputs. At the 16-token cap, six of eight direct requests finished in
four rounds. Every graph-enabled request took five. Among the five-round
requests the median time after the first token was 469 ms with graphs
and 471 ms without, with only two direct observations.

## Fixed-width control

The [second comparison](graphs-width3.csv) repeated the four-process
sequence with `--dspark-verify 3`. Each request now warmed one verification
width, captured it once and reused it from round three onward. The graph
and direct arms used the same number of verification rounds on each case.

| Request | Graphs wall ms | Direct wall ms | Graphs tok/s | Direct tok/s | Replays / verified rounds |
|---|---:|---:|---:|---:|---:|
| Thinking arithmetic | 835 | 878 | 37.70 | 34.45 | 24 / 40 |
| Python, 16 tokens | 662 | 680 | 47.85 | 44.30 | 16 / 32 |
| Weather tool | 1,990 | 2,174 | 48.55 | 41.20 | 96 / 112 |
| Python, 128 tokens | 2,883 | 3,334 | 49.85 | 42.20 | 264 / 280 |

At fixed width the short code advantage for direct dispatch disappeared.
The longer Python generation still saved 452 ms with graphs enabled.
Across the fixed-width graph requests the median verification timers
were 72.4 ms on a direct warmup, 74.7 ms on a first graph launch and
61.3 ms on replay. These are different positions within a response.
Direct timing excludes the snapshot, while graph timing includes it.
Use the matched wall times above to assess user-visible differences.

The two comparisons ran sequentially. The same Python token IDs appeared
at each cap across both schedules and modes. The tool tokens matched
as well. The arithmetic reasoning varied. A coding-specific experiment
can use `-DSparkVerify 3` on the Windows launcher. Keep automatic
scheduling for general use given the [earlier mixed workload results](../../evidence/experiments/n1x-1214-hvq.md#option-measurements).

## What recurs on each request

The [verification path](../../../ds4_ds41_graph.inc) warms each batch
width with a direct dispatch. Its next use captures and launches a graph.
Later uses replay it while the position bucket and buffer addresses remain
valid. In these short requests every verification graph capture was new.
No bucket crossings or invalidations caused recaptures.

Across the 32 graph-enabled requests with automatic scheduling, 112 verified rounds ran directly,
93 launched a new graph and 242 replayed one. Capture of verification
and draft graphs accounted for 816 ms in 57.31 s of wall time. First
verification launches added 557 ms of host time. A first launch took
5.234 ms at the median versus 0.022 ms on replay. Together these setup
timers amount to roughly 2.4% of wall time. They cannot predict how much
a persistent graph cache would save. The graph-off arm bypasses
both graph families and also changes the scheduler's cost observations.

For a longer conversation, the [earlier synchronous endurance run](README.md#two-hour-run)
had a median of 14 ms in draft and verification capture during the
50 tool retries, each taking 2.74 seconds at the median. Even with
17,228 cached prompt tokens, graph capture started again on every retry.
KV reuse and graph reuse have different lifetimes.

## Cross-request constraints

The [request teardown](../../../ds4_ds41_forward.inc) destroys graphs
before releasing their token slots, KV and snapshot tensors. The
[draft tower](../../../ds4_ds41_draft.inc) owns separate graph instances
and buffers that it also releases. A verification graph references the
pinned Engram feed, device scratch and request sampling parameters.
Saving only the executable graph would leave references to freed or
stale state. Even identical prompt lengths cannot guarantee compatibility.

Any cross-request experiment should start with one serial greedy
workspace with stable allocations, reset its history and counters, and
invalidate captures on incompatible positions, shapes, feeds or scratch
generations. Sampling, vision and changes in decoding settings need
separate checks. This experiment leaves graph lifetimes unchanged.

## Reproduction

Use the [Windows sweep prerequisites and server](README.md#reproduction).
The [probe](../../../native/windows/hvq_graph_probe.py) uses the original
BF16 layout, four asynchronous readers per shard, up to 2,048 prefill rows,
automatic MTP and per-round traces. Each comparison starts four fresh
servers in graph, direct, direct, graph order. Direct sets
`DS41_NO_GRAPH=1`. One unmeasured warmup precedes four cycles per
process. Prompts alternate so every measured request has zero cached
tokens. OS caches and clocks are uncontrolled. The trace adds logging
overhead. Each command needs a fresh output directory.

```powershell
python native/windows/hvq_graph_probe.py target/hvq-graph-probe
python native/windows/hvq_graph_probe.py target/hvq-graph-width3 --verify-width 3
```
