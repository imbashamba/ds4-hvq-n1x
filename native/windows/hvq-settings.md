# Windows N1X settings for 1214 hVQ

Start with the [launcher defaults](../../README.md#quick-start). Use
`-MtpMode off` on start for plain decode. Change one option at a time,
then restart the server. The results below come from separate trials.

Automatic DSpark (`-DSparkVerify 0`) is the default. The
[adaptive policy](../../docs/benchmarks/ds41-hvq-n1x-bench-2026-12-18/adaptive.md)
starts sampled text at three proposals. Set `$env:DS41_N1X_ADAPTIVE='0'`
before launch for the previous policy. Use `-DSparkVerify 3` to pin
the width. Layer looping is unavailable on the native hVQ path.

## OpenCode prompt caching

The Windows hVQ launcher keeps one active chat and can park one more
between requests. Each chat has its own prompt, committed turn and
optional checkpoint for edits. Requests still run one at a time.

Parking requires a prompt of at least 2,048 tokens and at least 3.5 GiB
of available Windows memory. The 384 MiB parking limit includes all
three checkpoints. If they exceed the limit, the server drops the edit
checkpoint first. Under memory pressure it can restore a parked chat
and release the spare buffers. Parking uses memory only.

For a short final user turn, the server saves an edit checkpoint at
an existing prefill boundary before the user role marker. This
uses the loaded model's user token and leaves batch boundaries intact.
It applies to text prompts up to 131,072 tokens with the last user marker
in the final chunk's worth of input. Exact sampled repeats need a fresh
suffix to initialize the sampler. Exact greedy repeats can reuse all
prompt tokens.

To inspect a local request, look for `[v41] KV reuse` in
`target/n1x/ds41f-1214-hVQ.stderr.log`. The numerator counts reused
tokens and the denominator counts the full prompt. OpenAI-compatible
clients get `usage.prompt_tokens_details.cached_tokens`. For streaming,
request `stream_options.include_usage` and read the last usage event.
An early system prompt or tool schema edit can legitimately give zero.
Reuse checks token IDs, image identities and model state. Keep this
single-user endpoint local. Chat names do not isolate cache entries.

Set `$env:DS41_N1X_CHAT_CACHE='0'` to disable parking or
`$env:DS41_N1X_PREFIX='0'` to disable partial checkpoints before a
fresh start. Rebuild older servers to use these launcher defaults.
Run the [synthetic check](hvq_chat_cache.py) with the server stopped.

```powershell
python native/windows/hvq_chat_cache.py target/chat-cache-check --long-chat --agent
```

Add `--shared-server <path-to-previous-exe>` to include the older build
with one shared edit checkpoint. The [N1X results](../../docs/benchmarks/ds41-hvq-n1x-bench-2026-12-18/chat-cache.csv)
show cached tokens over total prompt tokens for two alternating chats.

| Request | Parking and edits off | Shared edit checkpoint | Per-chat checkpoints |
| --- | ---: | ---: | ---: |
| A follow-up | 0 | 4,720 / 4,737 | 4,720 / 4,737 |
| B follow-up | 0 | 2,830 / 2,847 | 2,830 / 2,847 |
| A edited question | 0 | 0 | 4,096 / 4,718 |
| B edited question | 0 | 0 | 2,048 / 2,828 |

The new build reused 104,040 of 104,057 tokens after two intervening
requests. In a separate API check, a parent called a lookup tool and a
worker chat supplied its result. The parent processed just 12 fresh tokens
on return and the worker processed 17 on its follow-up. Changing the start
of a system instruction forced a full prefill in all three configurations.

## Engram and GPU settings

The N1X hVQ launcher uses [asynchronous Engram reads with four decode
readers per shard](../../docs/benchmarks/ds41-hvq-n1x-1214-2026-12-16/serving.md).
BF16 remains the default. To restore the previous single-reader mode,
set `$env:DS41_N1X_ASYNC='0'` and `$env:DS41_N1X_READERS='1'` before
restarting the profile. The two settings are independent. The runtime
accepts one to eight readers per shard. `DS41_FEED_SYNC` forces synchronous
fetch when present. Remove the overrides and restart to use the defaults.

The settings below apply to the Windows `ds41f-1214-hVQ` launcher.
Rebuild older servers to pick up the changes.

- [Engram prefetch](../../docs/benchmarks/ds41-hvq-n1x-1214-2026-12-16/prefill.md)
  reads the next prompt block's first layer while the GPU finishes the
  current block. It requires asynchronous reads. Set
  `$env:DS41_N1X_PREFETCH='0'` to disable it.
- [Guarded CUDA graph reuse](../../docs/benchmarks/ds41-hvq-n1x-1214-2026-12-16/graph-reuse.md#one-workspace-per-engine)
  reduced wall time by 2.9% over 12 short requests. The serial server
  can keep one verification workspace for greedy text prompts of 9–64
  tokens with at most 512 positions including generation headroom.
  This cost about 209 MiB of private memory while idle. The server
  checks for 4 GiB of free RAM on return, on reuse and every five
  seconds while the workspace is parked. For [idle cleanup](../../docs/benchmarks/ds41-hvq-n1x-1214-2026-12-16/graph-reuse.md#idle-reclamation-and-client-labels)
  after one minute, set `$env:DS41_N1X_GRAPH_IDLE_SEC='60'` before
  starting the server. The default has no time limit. Releasing a
  graph leaves the prompt KV cache intact.
  Set `$env:DS41_N1X_GRAPH_REUSE='0'` to disable it.
- [Adaptive buffer sizing](../../docs/benchmarks/ds41-hvq-n1x-1214-2026-12-16/prefill.md#adaptive-sizing)
  sizes temporary buffers for the uncached part of a greedy text
  prompt. Three cached OpenCode turns took 24.9% less time. Set
  `$env:DS41_N1X_SUFFIX='0'` to disable it.
- [Attention buffer reuse](../../docs/benchmarks/ds41-hvq-n1x-1214-2026-12-16/attention.md)
  is optional for rapid large appends. Set `$env:DS41_N1X_ATTN_REUSE='1'`
  before launch. Keeping one 512 MiB pair for up to five seconds of
  idle time saved 1.24 seconds across 12 appends. Unrelated short
  prompts can be slower, so the default is off.
- [VQ verification](../../docs/benchmarks/ds41-hvq-n1x-1214-2026-12-16/verification.md)
  stages BF16 inputs in shared memory for eligible gate/up batches.
  A 17-request mix took 4.3% less time on average. Warm repeats saved
  0.5%. Set `$env:DS41_N1X_VQ_STAGE='0'` to disable it.
- [Grouped verification](../../docs/benchmarks/ds41-hvq-n1x-1214-2026-12-16/verification.md#grouped-verification-on-n1x)
  groups routed experts in parallel and shares down projection inputs.
  Decode time fell 1.30% and 5.17% in opposite run orders. Set
  `$env:DS41_N1X_VQ_GROUPS='0'` to disable it.
- [DSpark recovery](../../docs/benchmarks/ds41-hvq-n1x-1214-2026-12-16/recovery.md)
  corrects an unusually expensive first CUDA graph sample after eight
  consecutive single-token rounds. Cold 24K decode averaged 14.71 s
  before and 13.81 s after. Gains at 8K varied by run order. This
  applies to greedy text with automatic verification. Set
  `$env:DS41_N1X_VERIFY_TRIAL='0'` to disable it.
- [Verified retries](../../docs/benchmarks/ds41-hvq-n1x-1214-2026-12-16/retry.md#follow-up-with-substitutions-and-shifts)
  reuse matching parts of the preceding assistant reply as proposals.
  Automatic greedy decode checks each token. In a 60-request comparison
  exact retries used 9.0% less decode time and changed retries used 3.5%
  less. Set `$env:DS41_N1X_COPY_RETRY='0'` to disable it.
- [BF16 expert prefill](../../docs/benchmarks/ds41-hvq-n1x-1214-2026-12-16/prefill.md#bf16-prefill-on-flat-hvq-weights)
  uses 8-byte transfers to run the register-direct CUDA kernel on
  eligible flat GGUF layers. A 24K recall and five OpenCode turns took
  5.0% less wall time. Set `$env:DS41_N1X_FLAT_MMA='0'` to disable it.
- [BF16 scratch reuse](../../docs/benchmarks/ds41-hvq-n1x-1214-2026-12-16/prefill.md#bf16-scratch-reuse)
  saves 268 MiB of temporary buffers at 2,048 rows. First-token time
  on the first 8K retrieval fell from 7.38 to 6.39 seconds. Repeat
  retrieval was about 1% slower in the traced test. Set
  `$env:DS41_N1X_PACK_MMA='0'` to restore separate buffers.
- [Query buffer reuse](../../docs/benchmarks/ds41-hvq-n1x-1214-2026-12-16/prefill.md#reusing-the-attention-query-buffer)
  saves another 214 MiB of temporary storage at 2,048 rows. The full
  appends ran 2.19% faster and a 24K retrieval plus five OpenCode turns
  took 2.85% less time. Set `$env:DS41_N1X_PACK_Q='0'` to disable it.

Prefetch and graph reuse together [reduced wall time by 4.8%](../../docs/benchmarks/ds41-hvq-n1x-1214-2026-12-16/graph-reuse.md#combined-launcher-defaults)
on an 18-request mix with identical output tokens. Adaptive sizing was
tested separately. Restart the profile after changing any setting.
Remove the overrides and restart to restore the defaults. For direct executable launches, see the [launcher settings](../../ds4-n1x.ps1).

Optional [attention output reuse](../../docs/benchmarks/ds41-hvq-n1x-1214-2026-12-16/prefill.md#reusing-the-attention-output-buffer)
saves another 77.25 MiB at 2,048 rows. The 24K retrieval and five
tool turns took 2.19% less time on average, but the separate 8K
retrieval took 4.55% longer. Set `$env:DS41_N1X_PACK_O='1'` before
starting the server to try it.

The Windows hVQ launcher queues two direct reads of the base weights
and keeps Engram rows in the Windows file cache. In a [four-launch
comparison](../../docs/benchmarks/ds41-hvq-n1x-1214-2026-12-16/startup.md), mean time to
readiness fell from 22.54 to 19.37 seconds. The default is
`DS4_N1X_DIRECT_WEIGHTS=2`. Set `$env:DS4_N1X_DIRECT_WEIGHTS='1'` for
one direct read at a time or `'0'` for buffered reads. Set
`$env:DS41_N1X_ENGRAM='0'` to disable parallel Engram prefill reads.
The benchmark scripts set their own reader and prefill options.
