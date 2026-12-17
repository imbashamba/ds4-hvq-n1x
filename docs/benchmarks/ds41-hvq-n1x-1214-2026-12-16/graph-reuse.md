# Verification width and cross-request CUDA graphs on 1214 hVQ

**Keep automatic DSpark and CUDA graphs enabled on N1X.** The engine
already keeps one verification graph per width within a request. A switch
can be cheap if the graph is warm. Forcing one width eliminated switches
but made the mixed workload slower on average. Retaining a workspace
across short greedy requests reduced wall time by 2.9% in the
[engine-owned workspace comparison](#one-workspace-per-engine).
The updated Windows server supports `DS41_N1X_GRAPH_REUSE=1` for a
single serial engine. The Windows 1214 hVQ launcher enables retention
by default. Set `$env:DS41_N1X_GRAPH_REUSE='0'` before starting to disable it.
The original [prototype](graph-reuse.patch) is archived for comparison.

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

## Automatic DSpark with a persistent workspace

On December 17 we ran [four more passes](persistent.csv) with the original
automatic scheduler on the same prototype executable. We changed only
`DS41_N1X_GRAPH_REUSE` and used fresh, retained, retained, fresh order.
Neither the fixed-width override nor the experimental scheduler was active.
All 17 prompts and emitted token sequences matched across the four passes.
Each pass included five tool turns that could never restore this workspace.
The comparison below isolates the following **12 short requests** with
1,132 generated tokens and zero cached prompt tokens per pass.

| Pass | Wall (s) | After first token (s) | Direct | Captures | Replays | Setup (ms) | Mean SM (MHz) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fresh A | 35.59 | 31.03 | 52 | 48 | 338 | 704 | 2,176 |
| Retained A | 35.09 | 30.56 | 5 | 18 | 438 | 287 | 2,169 |
| Retained B | 35.02 | 30.60 | 5 | 19 | 437 | 267 | 2,142 |
| Fresh B | 36.40 | 31.75 | 52 | 47 | 336 | 878 | 2,180 |

Mean wall time fell from 35.99 to 35.05 s (2.6%). Mean setup fell
from 791 to 277 ms. Code and prose took 3.6% and 3.4% less time
respectively, while arithmetic took 3.4% longer. Each group contained
four requests per pass. The clock column averages one-second GPU samples from the end
of the tool session through the last request. Clock rates varied naturally.

Both retained runs restored 11 times. Each had one invalidation when the
index scratch allocation grew. Eight or nine recaptures were for position
ranges. A graph first captured partway through one answer can be too far
ahead for the next prompt. The [launch check](../../../ds4_ds41_graph.inc)
recaptures if the next position is below the graph's lower bound.

The first four proposal counts were typically 5, 5, 1, 1 with a fresh
workspace. Restored requests could measure both widths immediately,
starting with 5, 1. The [scheduler](../../../ds4_ds41_draft.inc) fits
costs again on each request, so reusing a graph can change how much
verification the model does.

In the [earlier two-hour run](soak.csv), only 250 of 798 requests had
both their own and the previous prompt in the 9 to 64 token range. Those
250 requests took 941 of 7,215 seconds (13%). This is an upper bound
on the share of that workload exposed to reuse. A prompt also needs a
compatible workspace, decoding settings and enough context headroom.

### Disconnects during streaming

The [disconnect probe](../../../native/windows/hvq_graph_disconnect.py)
first generated a 192-token reference, then closed a streaming client
after 12, 40 and 80 nonempty content events. The native trace stopped
at [16, 46 and 82 emitted tokens](disconnect.csv), each an exact prefix
of the reference. The server retained the workspace in all three cases.
After every interruption an unrelated Python request restored it with
zero cached prompt tokens. Its 51-token response matched the uninterrupted
control by text and emitted token sequence.

The [emit callback](../../../crates/ds4-server/src/generate.rs) can stop
for EOS, a stop string or an I/O failure. The [native loop](../../../ds4_ds41_draft.inc)
can finish with a zero return code in all three cases. The [bridge](../../../native/bridge/ds4_bridge.c)
also closes the feed before checking the provider drain result. The
prototype therefore lacks an explicit distinction between safe completion
and cancellation when it decides whether to retain state.

### Guarding the workspace

The [follow-up patch](graph-guard.patch) separates ordinary teardown
from successful completion. The decode loop accepts EOS or a delivered
token budget for retention. A non-EOS callback stop, a failed draft wait
or an engine error drops the workspace. The bridge commits it only after
the reader drain succeeds. The model-free bridge test exercised all four
combinations of generation and drain status under WSL.

In the [guarded run](guard-disconnect.csv), the uninterrupted reference
kept its workspace. Each interrupted stream restored a previous good
workspace, stopped after 16, 46 or 82 emitted tokens and released its
own workspace. The following client started fresh in all three cases.
Its 51-token answer matched the original control by text and emitted
IDs, with zero cached prompt tokens.

On Windows the prototype checks available physical memory before saving
and restoring a workspace. It requires at least 4,096 MiB free. In a
[second run](guard-reserve.csv) we set the reserve to 131,072 MiB to
force the low-memory path without exhausting the host. All five completed
requests discarded their workspaces, none of the eight requests restored
one and the same answer checks passed. This simulated a failed headroom
check. It does not exercise an allocation failure or release idle storage
while the server is waiting for a request.

#### Timing with the guard enabled

The [21-request fixed-width comparison](guard-workspace.csv) used one
executable (SHA-256 prefix `2f3e225bc4b7`), with only cross-request reuse
changing between passes. Every greedy response matched the original
fresh workspace by emitted ID. The sampled arithmetic answer passed all
four times. Each retained pass restored 19 times. Sampling and the next
greedy request both started fresh. Each new request used its own HTTP
connection to one serial engine.

| Pass | Wall (s) | After first token (s) | Captures | Replays | Setup (ms) | Mean SM (MHz) |
|---|---:|---:|---:|---:|---:|---:|
| Fresh A | 21.72 | 14.70 | 21 | 142 | 289 | 2,147 |
| Guarded A | 19.76 | 13.66 | 6 | 176 | 79 | 2,276 |
| Guarded B | 19.73 | 13.54 | 6 | 176 | 105 | 2,256 |
| Fresh B | 20.37 | 14.18 | 21 | 142 | 321 | 2,227 |

Mean wall time fell from 21.05 to 19.74 s (6.2%). The retained passes
averaged 3.1% less time than the faster fresh pass. The measured setup
saving of 213 ms accounts for part of the gap. Higher GPU clocks on both
retained passes limit attribution. Across the four passes the monitor
recorded 762 samples on AC, at least 6.56 GiB free and a peak of 98,219
MiB of GPU memory. These figures cover short fixed-width requests.

### Automatic scheduling with the guard

The [four passes](guard-automatic.csv) used the guarded binary
`2f3e225bc4b7` in fresh, retained, retained, fresh order. The 17 prompts
and emitted IDs matched the [original automatic trial](persistent.csv).
Each pass restored zero workspaces on the five tool turns. The table
covers the 12 short requests with zero cached prompt tokens.

| Pass | Wall (s) | After first token (s) | Direct | Captures | Replays | Setup (ms) | Mean SM (MHz) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fresh A | 37.90 | 32.46 | 50 | 45 | 344 | 795 | 2,158 |
| Guarded A | 35.09 | 30.65 | 5 | 18 | 437 | 281 | 2,220 |
| Guarded B | 35.10 | 30.59 | 5 | 18 | 435 | 308 | 2,219 |
| Fresh B | 36.56 | 31.96 | 53 | 46 | 340 | 822 | 2,197 |

Mean wall time fell by 5.7%, from 37.23 to 35.09 s. Setup fell by
514 ms. All 1,412 power samples reported AC connected. Clocks were
higher in the retained runs. A host-only test under WSL overlapped the
end of the second retained pass and the start of the final fresh pass.
Minimum free RAM in that final pass was 3.37 GiB. Treat the wall times
as observations on this machine. The capture counts give a clearer
signal. Both retained passes restored 11 workspaces but recaptured
eight graphs for earlier positions and invalidated one when the index
scratch buffer moved.

#### Combined smoke test

With automatic widths, guarded reuse and next-block Engram prefetch,
[one workload cycle](guard-combined.csv) completed 16 requests in
94.20 s after startup. The one-minute timer prevents starting another
stage and lets the active sweep finish. The session runner now records
each request immediately instead of reconstructing completion times
from rounded durations. All 475 samples reported AC connected.

The ledger returned `72519` twice, reusing all 8,291 tokens on resend.
The five tool turns and six short requests matched the emitted IDs in
the [automatic reference](persistent.csv). Five of the six short
requests restored a workspace. The final 32,749-token prompt had zero
prefix hits, used prefetched rows at all 31 transitions and reached its
first token in 32.04 s. Its 128-token continuation matched the first
cycle of the [original soak](soak.csv) by SHA-256. This single pass
checks compatibility. It cannot establish the speed of either option
in isolation or accuracy on unseen inputs.

### One workspace per engine

The Windows implementation keeps one verification workspace
with its owning engine. It reserves index scratch for the full short
request range before capture. The score buffer uses 128 KiB. Admission
also accounts for the candidate buffer. This avoids moving the graph's
index pointers when the next prompt is longer.

For this 512-position workspace, a verification graph can start as
early as position nine. The kernels read each batch's live position
from a device slot. A capture with a skipped window prefix keeps its
original lower bound. The engine still checks the upper position bound,
the two scratch generations and the pinned row addresses. Other
requests retain their original graph bounds.

The [automatic comparison](slot-automatic.csv) used the same executable
(`01a30d6483ec`) for all four passes with graph retention off, on, on,
off. All 17 prompts and greedy outputs matched the earlier reference
by token IDs. The table covers the 12 short requests after the five
tool turns. All had zero cached tokens.

| Pass | Wall (s) | After first token (s) | Direct | Captures | Replays | Setup (ms) | Mean SM (MHz) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fresh A | 35.80 | 31.34 | 54 | 48 | 340 | 666 | 2,222 |
| Retained A | 34.89 | 30.47 | 5 | 5 | 451 | 96 | 2,216 |
| Retained B | 34.89 | 30.45 | 5 | 5 | 453 | 75 | 2,235 |
| Fresh B | 36.10 | 31.50 | 54 | 48 | 340 | 749 | 2,229 |

Mean wall time for the 12 requests fell from 35.95 to 34.89 seconds
(2.9%). The mean SM clocks differed by less than 1 MHz between arms. Setup
fell from 707 to 85 ms. Both retained passes restored 11 workspaces and
captured each verification width once, with no index invalidations or
position recaptures. There were 94 and 81 replays at positions earlier
than that width's original capture. The automatic scheduler ran 461
and 463 verification rounds with retention versus 442 in both fresh
passes, so a large reduction in setup translated into a modest overall
gain. Code and prose accounted for nearly all of it. Arithmetic times
differed by less than 10 ms over four requests.

All 1,349 power samples showed AC connected. Minimum host headroom was
5.11 GiB and reported peak GPU use was 98,251 MiB. Two passes per arm
cannot establish a general throughput improvement. The two experiments
used different executables and clock rates. Compare arms within a table.

#### Boundary and teardown checks

In the [fixed-three boundary test](slot-bounds.csv), both modes
processed ten prompts and produced 483 completion tokens each. They
matched on every emitted ID and response hash, as well as all 129,280
FP32 logits for the first token of each request. The dump checks the
first decision only. We did not compare every speculative row.

The test alternates 64 and 9 prompt tokens. Each 9-token request after
a 64-token request replayed the same graph 16 times with no new capture.
An 8-token prompt, a 65-token prompt and a request with a 512-token
output limit each cleared the workspace. The first 64-token request
after warmup triggered a backend scratch invalidation as expected.
All 327 AC samples reported connected.

The [disconnect test](slot-disconnect.csv) again showed no retention
after three interrupted streams. The [high-reserve test](slot-reserve.csv)
blocked every restore. The model-free [feed test](../../../tests/test_ds41_graph_feed.c)
uses two engine instances, a new callback context and simulated low
memory at checkout. Run it through `python3 tests/ds41_generate_boundary_gate.py`
on Linux. The bridge test checks success and failure at teardown.

#### Idle memory and prefill cancellation

The [idle comparison](slot-idle.csv) alternated a 65-token prompt that
released the workspace and a 29-token prompt eligible for retention.
Each prompt produced the same 51-token Python answer. The runner waited
seven seconds between requests and measured the median from one to six
seconds after the response. Each arm used a fresh process.

| Prompt | Private off / on (MiB) | Reported GPU off / on (MiB) |
|---|---:|---:|
| 65, initial | 108,110 / 108,119 | 98,104 / 98,138 |
| 29, first | 107,982 / 108,183 | 98,152 / 98,194 |
| 65, release | 108,164 / 108,158 | 98,155 / 98,137 |
| 29, second | 107,982 / 108,198 | 98,150 / 98,186 |

After eligible requests, retention added 209 MiB of process private
memory and 39 MiB of reported GPU memory on average. The counters can
overlap on unified memory. The private memory difference fell to 6 MiB
in the other direction after the intervening 65-token request. These
measurements cover two short idle intervals per mode. That build
checked headroom only on return and checkout.

The runner then closed a 24,027-token stream at its first prefill
heartbeat. The native loop stopped at 7,168 tokens off and 8,192 on,
before emitting any output. Neither run restored a workspace on the
following 29-token request. Both reused the previous complete 29-token
KV checkpoint. All ten completed responses matched by emitted IDs and
text hash. KV reuse and verification graph reuse have separate lifetimes.

## Idle reclamation and client labels

The Windows serial server checks free RAM every five seconds while a
verification workspace is parked. The inference thread releases it
below the reserve (4 GiB minimum) and goes back to waiting for work.
It also checks on return and checkout. To cap retention, set
`$env:DS41_N1X_GRAPH_IDLE_SEC='60'` before launch. Each return restarts
the timer. The default of zero keeps the memory checks without a time
limit. The timer affects only the verification workspace.

[Six fresh servers](retention.csv) ran on AC with build `e5b7403ecd2d`,
automatic DSpark, BF16, 2,048-row chunks and four readers per shard.
Two synthetic client labels alternated 29-token Python prompts asking
for different constants. After the second prompt, the runner checked
the log during an idle gap, repeated the same prompt under the other
label, then switched back to the first prompt. Each run ended with
24,027-token recall and a final short request.

| Mode | Idle gap | Graph restores in six requests | KV tokens on identical prompt | Identical TTFT |
|---|---:|---:|---:|---:|
| Default | 9 s | 3 | 29 | 24.1 ms |
| Expire after 4 s | 9 s | 2 | 29 | 30.5 ms |
| Reserve 131,072 MiB | 9 s | 0 | 29 | 30.2 ms |
| Graph reuse off | 9 s | 0 | 29 | 23.2 ms |
| `--no-kv-reuse` | 9 s | 3 | 0 | 236.7 ms |
| Expire after 60 s | 120 s | 2 | 29 | 23.7 ms |

Both timers released the workspace before the next request. In the
two-minute gap the workspace was still parked at 50 seconds. Median
process private memory went from 108,027.4 to 107,947.3 MiB, a drop of
80.1 MiB between seconds 45–55 and 100–110.
Reported GPU use went from 98,192.0 to 98,177.5 MiB.
These counters can overlap. The nine-second runs include startup
effects. Private memory fell even with graph reuse off. Each mode ran
once, so the timings do not establish a speed difference.

Raising `DS41_N1X_GRAPH_RESERVE_MB` prevented parking without exhausting
physical RAM. The host test separately simulated a drop from 4,096 to
4,095 MiB while parked. Real sustained pressure remains untested.

All six runs matched on prompt IDs, emitted IDs, first-token logits
and response hashes for corresponding requests. The ID hashes include
the stop token, which HTTP usage excludes. All retrieved `72519`.
Changed prompts had zero cached tokens. Identical prompts could reuse
the KV checkpoint across `user` labels, even with graphs disabled or
expired. The server flag `--no-kv-reuse` disabled that hit. Treat
`user` as a label only. These serial tests do not establish isolation
between tenants or support a shared-server recommendation.

## Combined launcher defaults

The Windows 1214 hVQ launcher now enables both Engram prefetch and
guarded graph reuse. The [paired comparison](defaults.csv) used one
server build (`01a30d6483ec`) with both settings off, on, on and off.
Each fresh process used the launcher's normal 2,048-row chunks, flat
BF16 layout, four asynchronous readers per shard and automatic DSpark.
The benchmark added token and Engram timing traces in both modes.

| Pass | Ready (s) | 24K recall (s) | Five tool turns (s) | 12 short requests (s) | All 18 (s) | Mean SM (MHz) |
|---|---:|---:|---:|---:|---:|---:|
| Off A | 20.84 | 19.57 | 22.89 | 38.32 | 80.77 | 2,097 |
| On A | 20.85 | 18.23 | 21.91 | 35.00 | 75.14 | 2,159 |
| On B | 20.87 | 18.24 | 21.80 | 34.79 | 74.83 | 2,160 |
| Off B | 20.85 | 18.43 | 22.38 | 35.90 | 76.72 | 2,182 |

The 18 requests took 78.74 s on average with both features off and
74.99 s with both on (4.8% less). Including startup and a 24-token
warmup, elapsed time fell from 102.59 to 98.82 s (3.7%). The first
baseline ran at lower clocks. Even in the reverse order the enabled
pass took 1.88 s less. Two pairs establish a gain on this mix only.

All passes returned `72519` from 24,027 tokens, passed the OpenCode
tool checks and matched on prompt IDs and all 1,389 emitted tokens.
Each enabled pass used all 19 prefetch opportunities and restored the
workspace 11 times. All 1,646 AC samples reported connected. Available
RAM stayed above 4 GiB and reported GPU use peaked at 98,226 MiB.

These timings predate the short sampled-request fix. Admission and
pinned rows still allow 64 rows. Requests that cannot retain a graph
now allocate their ordinary state using the actual generation cap, so
small output budgets can fit contexts shorter than 64 positions.
The rebuilt server (`9108a757acb8`) passed the launcher's four
short checks and one-token replies with temperatures 0 and 0.6. It
returned `72519` on retrieval and full 8,291-token resend. The log
confirmed four prefetch hits and a restored graph workspace.

### Where time goes with both features enabled

Across the two enabled passes, 36 requests took 149.97 s. Time to first
token accounted for 75.64 s. Four long prefills (24K recall and the
OpenCode edit twice each) accounted for 60.02 s of that. Of the 74.33 s
after the first token, the [verification timer](../../../ds4_ds41_draft.inc)
reported 58.89 s across 1,024 positive-width rounds. This interval includes
graph preparation, launch and waiting on the graph route. We have no
per-kernel attribution yet. First graph checks and launches accounted
for about 0.39 s. These timers overlap.

The following experiments are hypotheses for N1X. None of the timing
shares is a predicted speedup.

1. **Size temporary buffers for the uncached suffix.** The last three
   OpenCode turns added 24, 14 and 21 tokens to 17K prompts. The mean
   TTFT across six such requests was 717 ms. The [allocator](../../../ds4_ds41_forward.inc)
   still sizes temporary rows for 2,048 tokens. Time allocation, restore
   and forward separately. Try a 64-row temporary state while preserving
   the full context, verification width and chunk boundaries. Reallocate
   normal capacity on a stale hint or failed restore. Check exact resend,
   rejected edits, full-prefix sampling and cold fallback.
2. **Profile two- and three-row verification.** These widths accounted
   for 652 rounds and 29.57 s. The [persistent VQ kernel](../../../cuda/ds41_vq_persist.cuh)
   already groups tokens by expert. The gate/up stage reads inputs from
   global memory. For a 64 KiB codebook, two or three 5,120-element BF16
   input vectors bring the total to 84 or 94 KiB before the group table.
   Check the device limit and kernel occupancy. If this stage is hot,
   test loading those inputs into shared memory before the existing
   barrier, preserving the reduction order. The extra copy may lose to
   L1 cache. A 10% reduction in the *entire* 29.57 s would save 2% of
   total request time.
3. **Separate long prefill costs by layer.** Profile the flat BF16
   path for the 24K ledger and 17K edit. Split expert, attention,
   indexer and Engram waits before trying a selective layout change.
   [Full alignment](prefill.md) cost more at startup than it saved on
   the original mix. Include startup and peak memory in any retest.
4. **Check whether skipping a draft can pay.** The eight prose requests
   logged 256 of 542 decisions below estimated break-even, yet only 25
   used zero proposals. The scheduler already computed the draft in
   both cases. Tool turns had zero below-break-even decisions. Replay
   a policy using prior observations only, with periodic probes to
   detect recovery. A decision based on the current draft's confidence
   cannot save its cost. Keep automatic verification as the control.

Reproduce these totals by filtering [defaults.csv](defaults.csv) to
`default-a` and `default-b`. Sum `wall_s`, `ttft_ms`, `verify_ms`
and `verify_2_3_ms` with unit conversion. `rounds` counts positive
widths. Add `zero_width` for all draft decisions. `below_break_even`
counts printed scheduler values below 1.000. The clocks in the table
use only the interval from the end of warmup through completion.

## Scope and reproduction

The patch keeps one verification state and its pinned Engram buffers,
detaches request callbacks, resets logical history and clears sliding
windows before reuse. It targets greedy text prompts of 9-64 tokens with
at most 512 allocated positions including generation headroom. Draft
graphs remain request-local. Existing checks still enforce valid
positions, buffer addresses and scratch generations. These experiments
do not test overlapping requests, real allocation failures, multi-user
isolation or long-lived retention. Keep it out of shared
servers until those cases are covered.

Each comparison ran in forward then reverse order with new processes
and one excluded warmup each. The [runner](../../../native/windows/hvq_graph_trials.py)
uses the [Windows prerequisites](README.md#reproduction), original BF16
layout, four asynchronous readers per shard, 1,024-row prefill chunks
(2,048 for the combined launcher defaults) and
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

Use fresh output
directories. Append `--report-only` to regenerate a CSV from existing logs.

To test the current Windows implementation, build the updated server
using the [Windows prerequisites](README.md#reproduction). The runners
set process-local switches and select the regular server explicitly.

```powershell
$server = 'target/n1x/ds4-server.exe'
python native/windows/hvq_graph_trials.py defaults target/slot-defaults --server $server
python native/windows/hvq_graph_trials.py persistent target/slot-auto --server $server
python native/windows/hvq_graph_trials.py bounds target/slot-bounds --server $server
python native/windows/hvq_graph_disconnect.py target/slot-disconnect --mode guarded --server $server
python native/windows/hvq_graph_disconnect.py target/slot-reserve --mode reserve --server $server
python native/windows/hvq_graph_disconnect.py target/slot-idle --mode idle --server $server
python native/windows/hvq_graph_disconnect.py target/hvq-retention --mode retention --server $server
python native/windows/hvq_graph_disconnect.py target/hvq-retention --mode retention --report-only
```

### Historical prototypes

For the earlier comparisons use a **separate disposable checkout** at
`28a189c0` with the current Python runners and archived patches copied
into it. The prototype patches predate the engine-owned implementation
and conflict with it.

```powershell
python native/windows/hvq_graph_trials.py widths target/hvq-mixed-graph
```

Build the prototype and run the comparisons there. The build writes to
that checkout's regular server path. Each command assumes the prior one
succeeded.

```powershell
git apply docs/benchmarks/ds41-hvq-n1x-1214-2026-12-16/graph-reuse.patch
pwsh -NoProfile -File native/windows/build.ps1
Copy-Item target/n1x/ds4-server.exe target/n1x/hv-replay.exe
python native/windows/hvq_graph_trials.py workspace target/hvq-workspaces
python native/windows/hvq_graph_trials.py prototype target/hvq-mixed-graph
python native/windows/hvq_graph_trials.py persistent target/hvq-persistent-auto
python native/windows/hvq_graph_disconnect.py target/hvq-persistent-disconnect
```

For the guarded experiment, continue in that **disposable checkout**.
Rebuild the bridge as well as the engine. The guarded patch applies
on top of the original prototype.

```powershell
git apply docs/benchmarks/ds41-hvq-n1x-1214-2026-12-16/graph-guard.patch
pwsh -NoProfile -File native/windows/build.ps1
Copy-Item target/n1x/ds4-server.exe target/n1x/hv-guard.exe
python native/windows/hvq_graph_disconnect.py target/guard-disconnect --mode guarded
python native/windows/hvq_graph_disconnect.py target/guard-reserve --mode reserve
python native/windows/hvq_graph_trials.py workspace target/guard-workspace --server target/n1x/hv-guard.exe
python native/windows/hvq_graph_trials.py persistent target/guard-automatic --server target/n1x/hv-guard.exe
```

To repeat the combined smoke test, run this Python block at the
repository root after building the guarded server. The number of
completed stages depends on the machine's speed.

```python
import argparse
from pathlib import Path
import sys

sys.path.insert(0, "native/windows")
import hvq_benchmark as bench
import hvq_benchmark_report as report

bench.SERVER = bench.ROOT / "target/n1x/hv-guard.exe"
args = argparse.Namespace(action="soak", port=8081, model_dir=bench.DEFAULT_DIR,
                          output=Path("target/guard-combined"), minutes=1, chunk=1024)
bench.run(args, trace=True, track_power=True, overrides=dict(
    DS41_N1X_ASYNC="1", DS41_N1X_READERS="4", DS41_N1X_PREFETCH="1",
    DS41_N1X_IO_TRACE="1", DS41_N1X_GRAPH_REUSE="1"))
report.report(args.output)
```
