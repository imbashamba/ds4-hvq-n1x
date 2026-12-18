# Target-verified retries on Windows N1X

The [offline replay](../../evidence/experiments/n1x-1214-mia.md#6-copy-drafting-is-workload-specific)
found repeated tool arguments after a rejected edit. Normal tool calls
also shared ten opening tokens. The [live experiment](../../../ds4_ds41_draft.inc)
therefore requires 16 matching tokens, including the next one already
predicted by the target. This threshold was chosen on the same coding
session used here.

The [follow-up](#follow-up-with-substitutions-and-shifts) describes the
current launcher default. In the first trial, automatic greedy text decode looked back
at most 2,048 prompt tokens for the immediately preceding assistant
reply with the same header and a terminating EOS. It can propose full
blocks of five tokens from that reply in place of running the draft
model. The target still checks every token. Only the matching prefix
survives rollback. A mismatch, short tail or tight output budget ends
copying for the turn. The usual drafter catches up from committed
target states. The rule uses the current prompt alone. It can also
match repetitive prose, since it does not inspect tool names.

## Workload

The [driver](../../../native/windows/hvq_retry.py) starts four fresh
servers with the same binary in off, on, on, off order. Each processes
the five-turn in-memory coding session with a 17K edit and a rejected
edit retry. A separate 40-item note is followed by three independent
retries from the same original call. One repeats it exactly. The others
replace item17 with item97 or item32 with item92. No tool executes.
The driver checks tool arguments, the resulting edit, the test command
and the reported run ID.

The [request data](retry.csv) includes SHA-256 hashes of returned token
IDs. Decode time is client wall time minus server time to first token,
so it includes response delivery. Mean SM clocks cover each full request.
Free RAM minima and GPU memory peaks cover each process. All timed trials
use AC power, 100 ms GPU sampling, 2,048-token chunks, four readers,
guarded recovery, KV reuse and automatic DSpark without tracing.

## Results

Each row averages two launches per mode. The last two columns include
the first-token wait. Times are in milliseconds. The last row sums all
nine requests per launch before averaging.

| Request | Decode off | Decode on | Wall off | Wall on |
|---|---:|---:|---:|---:|
| Exact edit retry | 1,594 | 1,498 | 2,054 | 1,949 |
| Exact note retry | 1,955 | 1,834 | 2,399 | 2,270 |
| Change item17 | 1,993 | 2,030 | 2,978 | 3,049 |
| Change item32 | 2,002 | 2,009 | 2,976 | 2,977 |
| All nine | 13,215 | 13,109 | 32,388 | 31,915 |

The two exact retries together saved **6.15% of decode time** and 5.27%
of wall time. Decode savings were 199 and 238 ms across the two run
orders. Combined decode for the two changed notes took **1.10% longer**.
The middle correction lost time in both orders, while the late one
changed direction. The five controls used no copies. Their combined
decode varied by 69 ms between mode means. Across all nine requests,
decode fell just 0.80%. First-token variation accounts for most of
the 473 ms wall-time difference and occurs before any copies.

The five-turn coding session alone used 5.319 s of decode with copying
off and 5.290 s with it on, a 0.55% reduction. Both orders improved
(24 and 34 ms). The repeated edit saved 97 ms on average. The other
four turns never copied and took 68 ms longer in aggregate on average.
With two runs per mode, that variation makes the session gain uncertain.

Across 36 requests and 2,892 completion tokens, output token hashes,
finish reasons, prompt lengths and cached counts matched by case. Each
enabled run accepted 55/55 edit proposals, 80/80 exact note proposals,
36/40 middle and 61/65 late proposals. Each correction discarded the
wrong proposal and three following tokens before returning to DSpark.
The requested text and subsequent arguments were intact. A long gap
between draft launches can require rebuilding the draft window after
a rejection.

The initial rule remained opt-in while testing the cost of a correction.

## Follow-up with substitutions and shifts

The Windows hVQ launcher now enables the revised rule. Set
`$env:DS41_N1X_COPY_RETRY='0'` before starting the server to opt out.
The native server alone needs an explicit `1`. Sampled decoding,
penalties, images, pinned verification widths and calibration runs
stay on their existing paths.

Two changes address the cost of restarting DSpark. The preceding
reply's EOS can fill the last slot of a verification block. Once
copying is under way and at least 32 tokens match, the target may
supply **one** different token. The next block tries the same offsets
in the old reply. A second difference stops copying, including when
an insertion or deletion shifts the suffix. The target still verifies
each proposal and rolls back rejected rows.

Four more launches in off, on, on, off order added changes to items
00, 08 and 26, an insertion after item15, a deletion of item23 and
two replacements at items 20 and 31. Each run starts from the same
five-turn coding session and original note. The [60 requests](retry-changes.csv)
used one binary (SHA-256 `c065ffead811b563752a7b429dbb3b68b57053a078d3150f2e9580113faef463`).
The table sums decode times within each group, then averages the
two launches per mode. Positive savings favor copying.

| Group | Off | On | Saved in pair A | Saved in pair B |
|---|---:|---:|---:|---:|
| Two exact retries | 3.642 s | 3.314 s | 281 ms | 374 ms |
| Five single replacements | 10.289 s | 9.876 s | 409 ms | 419 ms |
| Insert, delete and double replacement | 6.313 s | 6.141 s | 323 ms | 23 ms |
| All ten retries | 20.245 s | 19.330 s | 1,012 ms | 816 ms |

Exact retries used 9.00% less decode time. All eight changed retries
together used 3.53% less. Across the ten retries, mean combined client
time fell from 29.271 to 28.173 seconds. Insert and delete were each
slower in the second pair. The final control also slowed down on
unrelated requests, including a 436 ms decode difference on the
original note where copying never ran. Treat the percentages as
workload observations. The two experiments used separate baselines
and cannot isolate the effect of each code change.

All 5,700 completion tokens matched by case, as did prompt and cache
counts and finish reasons. The target accepted 1,228 of 1,300 proposals.
A separate traced run passed 267 rollback checks. These tests cover
greedy tool calls with substantial repetition. They do not measure
general model quality or how often an ordinary coding session benefits.

## Committed token history

The retry check and the turn checkpoint both use the IDs committed by
the target, including accepted rows that may outlive a client stop.
After the timing trials the [history buffer](../../../ds4_ds41_kvreuse.inc)
changed from manually copying the prefix every 64 additional slots to
doubling capacity with checked reallocation. It can reserve close to
twice the live size. At 262,144 committed IDs the buffer occupies 1 MiB.

An isolated WSL ARM64 C benchmark appended consecutive IDs through
the old and new functions and checked the resulting arrays. The median
of five CPU times at 262,144 IDs fell from 39.652 to 0.520 ms for
singletons (4,033 growths to 13) and from 36.577 to 0.182 ms for groups
of six (3,972 growths to 13). This measures host bookkeeping alone.
The [KV test](../../../tests/test_ds41_kv_import.c) also alternates
one and six IDs through 229,376 entries.

After this change, the combined Windows build ran all 15 cases with
the launcher defaults. All 1,425 output tokens, finish reasons and
prompt and cache counts matched the first control. The sanitized KV
import test and the model lifetime test both passed.

## Reproduce

Build the Windows ARM64 server with these changes, free port 8081 and
use an unused output directory. The driver defaults to
`target/n1x/ds4-server.exe`. The follow-up ran with
`--server target/n1x/hv-correct.exe`. The first trial used
`--server target/n1x/hv-copy.exe` with the earlier rule
(SHA-256 `d5395d742c850259bb9e98e1566366e43349f27c72a05441f0f616c08d6f15ef`).

```powershell
python native/windows/hvq_retry.py target/hvq-copy/changes --changes
python native/windows/hvq_retry.py target/hvq-copy/changes --changes --report-only
wsl -d Ubuntu-26.04 -- python3 tests/ds41_generate_boundary_gate.py
```

Omit `--changes` to run the original nine prompts with the current rule.
The first traced pilot with `DS41_ROLLBACK_CHECK=1` passed 136
rollback checks. Power changed during that pilot, so its timings are
excluded. The host suite passed all 57 cases, including prefix length,
wrong next token, mismatched history, header, EOS, search bounds and
remaining output budget.
