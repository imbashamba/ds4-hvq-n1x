# Verification width and cross-request CUDA graphs on 1214 hVQ

**Keep automatic DSpark and CUDA graphs enabled on N1X.** The engine
already keeps one verification graph per width within a request. A switch
can be cheap if the graph is warm. Forcing one width eliminated switches
but made the mixed workload slower on average. Retaining a workspace
across short greedy requests is more promising. The [prototype](graph-reuse.patch)
is an experiment for a single serial server and remains outside the launcher.

## Width selection in the regular server

The [17-request workload](widths.csv) starts with a simulated five-turn
OpenCode session through 17,414 prompt tokens. It then alternates code,
arithmetic and prose twice for each of two coding topics. All 12 short
requests have zero prefix hits. Each process produced the same 1,387
output tokens with identical emitted IDs per request. The edit turn
reused 516 prompt tokens with bins and 517 otherwise.

| Schedule | Wall A / B (s) | Mean after first token (s) | Width changes A / B | Captures A / B | Mean setup (ms) |
|---|---:|---:|---:|---:|---:|
| Automatic | 62.74 / 58.50 | 38.08 | 241 / 223 | 55 / 56 | 871 |
| Fixed three | 61.43 / 61.71 | 39.27 | 0 / 0 | 16 / 16 | 217 |
| Confidence bins | 58.63 / 59.02 | 37.25 | 176 / 176 | 36 / 36 | 504 |

The [scheduler](../../../ds4_ds41_draft.inc) measures different widths to
fit its cost model on each request. The first direct dispatch of a width
warms the engine and the next captures its graph. Switching back can replay
it. Fixed three saved about 654 ms of setup per pass, yet time after the
first token rose by 1.19 s. In particular, the five tool turns needed 66
verification rounds with fixed three, 50 with automatic and 45 with bins.

The existing `DS41_N1X_VERIFY_BINS=1` selects one, three or five proposals
using fourth-position confidence. It averaged 58.83 s against 60.62 s
automatic. The fastest automatic pass beat both bins passes. A 3% mean
gain falls inside the observed 4.24 s spread between automatic passes.

## Retaining the verification workspace

The [fixed-width comparison](workspace.csv) uses 21 requests per process.
Twelve alternating code prompts have 16- and 96-token limits. The rest
exercise exact resend, a changed limit, number reversal, one sampled
arithmetic fallback and reentry into greedy decoding. The 20 greedy
responses matched by emitted token ID in every run. The sampled answer
passed its numerical check. This is a regression check on these prompts.

| Workspace | Wall A / B (s) | Direct rounds | Captures | Replays | Mean setup (ms) |
|---|---:|---:|---:|---:|---:|
| Fresh | 23.03 / 20.55 | 21 | 21 | 142 | 322 |
| Retained | 19.72 / 19.70 | 2 | 6 | 176 | 85 |

Each retained pass restored 19 workspaces. Both had 184 verification
rounds, including four recaptures when scratch storage changed. The
sampled request and the first greedy request after it started fresh.
The two retained passes averaged 4.1% less time than the faster fresh pass.
GPU SM clocks averaged 2,054 and 2,176 MHz fresh versus 2,253 and
2,270 MHz retained, sampled once per second between warmup and completion.
This confounds the wall comparison. The 237 ms drop in measured setup
explains only part of the difference.

## Variable widths with the prototype

The [last four passes](prototype.csv) repeat the 17-request workload.
The experimental `DS41_N1X_STABLE=1` policy starts at three and estimates
accepted tokens per millisecond for widths one, three and five. It adds
13 ms to the estimated cost of a cold width. These constants come from
local traces. The only change between arms is `DS41_N1X_GRAPH_REUSE=1`,
which keeps both allocations and warmed widths.

| Workspace | Full wall A / B (s) | Short requests A / B (s) | Short direct / captures / replays | Short changes |
|---|---:|---:|---:|---:|
| Fresh | 60.07 / 58.15 | 35.88 / 35.85 | 24 / 24 / 410 | 114 |
| Retained | 57.67 / 57.16 | 34.69 / 34.81 | 3 / 10 / 454 | 144 |

Both retained passes restored the workspace on 11 of 12 short requests.
Four recaptures handled position ranges and one handled invalidation.
With the cold-width penalty paid less often, the policy switched
more and ran nine additional verification rounds. Mean time for the 12 short requests
fell from 35.87 to 34.75 s (3.1%). Mean setup fell from 372 to 198 ms.
Mean SM clocks across the full passes were 2,129 and 2,196 MHz fresh
versus 2,183 and 2,217 MHz retained. Frequency variation and the
changed schedule limit how precisely we can isolate graph savings.
The five tool turns were all outside the size limit. They had zero
restores. Differences on those turns cannot be attributed to graph reuse.

All ten mixed passes matched the same 17 emitted token sequences.
These results leave the long-context prefill gap to GB10 open.
A useful next test would compare fresh and retained workspaces using the
stock scheduler with matched SM clocks, including cancellation and
alternating users before any rollout.

## Scope and reproduction

The patch keeps one verification state and its pinned Engram buffers,
detaches request callbacks, resets logical history and clears sliding
windows before reuse. It targets greedy text prompts of 9-64 tokens with
at most 512 allocated positions including generation headroom. Draft
graphs remain request-local. Existing checks still enforce valid
positions, buffer addresses and scratch generations. This experiment
does not test overlapping requests, cancellation, memory pressure,
multi-user isolation or long-lived retention. Keep it out of shared
servers until those cases are covered.

Each comparison ran in forward then reverse order with new processes
and one excluded warmup each. The [runner](../../../native/windows/hvq_graph_trials.py)
uses the [Windows prerequisites](README.md#reproduction), original BF16
layout, four asynchronous readers per shard, 1,024-row prefill chunks and
`--emit-trace`. The base source was `0dbefdd3`. Executable SHA-256
prefixes were `a09b13233348` for the regular server and `5b32b32ca203`
for the experiment. The latter reused the local CUDA objects and
recompiled the C host with the patch.

Times are sums of individual request durations, excluding server startup.
After-first-token time subtracts each request's TTFT. Setup sums host
`check_us` and `launch_us` on first verification launches including
recaptures. This excludes direct warmups, draft graphs, single-token
steps and GPU execution after launch. Changes compare consecutive
positive verification widths within a request. Counters are per pass.
Clocks and OS caches were uncontrolled. Only two passes ran per mode.

Run the regular comparison in the unpatched checkout. Use fresh output
directories. Append `--report-only` to regenerate a CSV from existing logs.

```powershell
python native/windows/hvq_graph_trials.py widths target/hvq-mixed-graph
```

In a **separate disposable checkout** containing these benchmark files,
build the prototype and run both comparisons there. The build writes to
that checkout's regular server path. Each command assumes the prior one
succeeded.

```powershell
git apply docs/benchmarks/ds41-hvq-n1x-1214-2026-12-16/graph-reuse.patch
pwsh -NoProfile -File native/windows/build.ps1
Copy-Item target/n1x/ds4-server.exe target/n1x/hv-replay.exe
python native/windows/hvq_graph_trials.py workspace target/hvq-workspaces
python native/windows/hvq_graph_trials.py prototype target/hvq-mixed-graph
```
