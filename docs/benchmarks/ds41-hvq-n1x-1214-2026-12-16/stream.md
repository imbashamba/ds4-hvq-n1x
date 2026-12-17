# Streaming latency and tool-call cutoffs on N1X

On 2026-12-17 the 1214 hVQ server returned an error on two streamed
requests where the same non-streamed request returned a valid tool
call. The [Rust fix](../../../crates/ds4-server/src/stream.rs) lets the
[DSML parser](../../../crates/ds4-server/src/tool_stream.rs) finish the
JSON object after a complete parameter when the invocation closing tag
is cut short. It first checks that adding exactly one brace makes every
call match the authoritative final parse. It never fills in a value.

## Seven cutoffs

A greedy synthetic `save_note` request copies 40 labels into one string.
The normal response used 117 tokens. The same prompt was sent whole
and streamed at each budget, with KV reuse off. No tool ran.

| Budget | Whole response | Stream before | Stream after |
|---|---|---|---|
| 58, 104, 105 | length, no call | length, partial JSON | length, partial JSON |
| 109, 112 | exact call | stream error | exact call |
| 113, 114 | exact call | exact call | exact call |
| 256 (control) | exact call | exact call | exact call |

At 109 and 112, the argument bytes after the fix matched the old
fragments plus `}`. The full prompt and emitted token traces were
identical across builds for all uninterrupted requests. At 105 tokens,
the value ended with the correct final label but the parameter had
not closed. Clients must wait for `finish_reason=tool_calls` and
validate the assembled arguments before using a call.

Closing the socket after eight nonempty argument deltas stopped
generation at token 36 of 117. The next text request returned the
same 192 tokens as the reference. A separate reasoning request
answered 391. The 24,027-token ledger returned 72519.

## What the client saw

| Stream | First generated delta ms | p95 gap ms | p99 gap ms | Worst gap ms | Gaps over 100 / 200 / 500 ms |
|---|---:|---:|---:|---:|---:|
| Text | 253.0 | 94.1 | 104.2 | 136.3 | 5 / 0 / 0 |
| Full tool call | 1,237.2 | 104.9 | 254.0 | 254.0 | 11 / 1 / 0 |
| Text after disconnect | 403.7 | 96.7 | 109.1 | 115.8 | 7 / 0 / 0 |
| Reasoning and answer | 434.2 | 85.3 | 85.3 | 85.3 | 0 / 0 / 0 |

The full tool call became usable at **3,084.6 ms**. Its longest gap
fell between the opening brace and the first field name. The longest
gap across all generated deltas was 267.1 ms at the same point in
the 109-token case. The long ledger prefill sent six heartbeats,
starting at 5.05 s. The first text arrived at **19.88 s**. Heartbeats
show that the connection is alive and do not count as generated output.

[Request timings and hashes](stream.csv) include the final finish
event, first text and first usable call. [Per-channel gaps](stream-gaps.csv)
use nearest-rank percentiles between complete SSE events read by a
local Python client. The combined channel excludes role, usage,
heartbeat, finish and DONE events. Initial wait and the delay to
finish are separate. A single delta has no gap percentile. The trace
includes EOS when present, while completion usage excludes it.
This is one traced run on AC with BF16 prefill, 2,048-row chunks and
four readers. It measures delivery and correctness. It cannot establish
a throughput improvement.

## Launcher check

With normal launcher settings the four short checks passed, retrieval
took 6,484.5 ms to first token and an exact 8,291-token resend reused
the entire prompt with a 51.3 ms first token. The 128-token guide ran
at 27.0 decode tokens/s. Two earlier checks with extra rollback and
prefill diagnostics passed retrieval but failed the resend admission
check. Available memory was 4,782 and 4,691 MiB against 4,904 MiB
required. Memory varied between runs. The guard is unchanged.

## Reproduce

```powershell
python native/windows/hvq_stream.py target/hvq-stream/check
python native/windows/hvq_stream.py target/hvq-stream/check --report-only
```

Use an empty output directory for live runs. The [probe](../../../native/windows/hvq_stream.py)
starts and stops the local server. Use `--server` for an isolated
binary. The pre-fix run fails validation with an SSE error at 109.
The two release executables used the same native engine objects.

- Before SHA-256 `3592582426bd9a87011626b5072f2c1d08e322e6e55c375e929e790bad757e41`
- After SHA-256 `a165348c218739fd6ab317327d76739588e10b4d9a5f0ce1535fbeb04f6f23f1`
