# Windows N1X settings for 1214 hVQ

Start with the [launcher defaults](../../README.md#quick-start). Use
`-MtpMode off` on start for plain decode. Change one option at a time,
then restart the server. The results below come from separate trials.

Automatic DSpark (`-DSparkVerify 0`) is the default. The
[adaptive policy](../../docs/benchmarks/ds41-hvq-n1x-bench-2026-12-18/adaptive.md)
starts sampled text at three proposals. Set `$env:DS41_N1X_ADAPTIVE='0'`
before launch for the previous policy. Use `-DSparkVerify 3` to pin
the width.

## Trained LoopLoRA for 1214

This experimental Windows ARM64 path accepts the [Unpopulist step-60
adapter](https://huggingface.co/unpopulist/DS4.1-Flash-1214-LoopLoRA/tree/b09508b3b070349a92ed81fc6881da58ae30bda6)
with the standard Baekpica hVQ model. Extract `v41-1214-step000060.tar.gz`
under `$HOME\models\unpopulist\DS4.1-Flash-1214-LoopLoRA`. The server
checks the SHA-256 of `loop.json` and all three safetensors files before
loading the model. Keep `entry.safetensors`, `core` and `coda` beside
the manifest. Use a current source build and start from a stopped server.

```powershell
$adapter = "$HOME\models\unpopulist\DS4.1-Flash-1214-LoopLoRA\v41-1214-step000060"
.\ds4-n1x.ps1 start -Profile ds41f -LoopDir $adapter
.\ds4-n1x.ps1 status -Profile ds41f
```

Check for `LoopAdapter` set to `step000060`, `LoopLayers` set to `24-35`,
`LoopPasses` set to `3` and `LoopCD` set to `0.15`. Override the last two
with `-LoopPasses 2` or `-LoopCD 0` for comparisons. Leaving out all
loop options returns to ordinary single-pass inference after restart.

The [trained recipe](https://github.com/unpopulist/Looped-DeepSeek-v4.1-Flash-1214-2x-DGX-Sparks/blob/loop/LOOP.md)
runs layers 24–35 once without updates. Each extra pass starts from a
learned blend of the layer 23 output and the preceding pass. Low-rank
updates affect attention and shared experts on the extra passes and
layers 36–37. Layers 38–39 keep their original weights. Guidance compares
the last two passes and matches the final RMS separately for each of the
four streams. The adapter replaces the 15–18 experiment below.

Depth stays fixed across requests, including direct answers. Two and
three passes use 52 and 64 window histories respectively. The adapter
uses about 120 MiB of GPU weights plus temporary storage that scales with
prefill size. In-memory checkpoints include every window. Disk KV and
other adapters cannot be combined with this mode. Results from the
publisher's dual-Spark EXL3 deployment do not establish hVQ accuracy or speed.

The N1X three-pass smoke test checked generation, a structured tool call
and chat switching. Returning to the first chat reused all 2,178 prompt
tokens. All 27 DSpark rollback checks passed. The [eight-case quality
comparison](../../docs/benchmarks/quality.md#n1x-1214-hvq-two-pass-comparison)
covers only the adapter-free modes.

## Experimental two-pass LoopCD

Use a source build of the native hVQ server. From a stopped server,
choose one startup command per run.

| Mode | PowerShell |
|---|---|
| Standard (default) | `.\ds4-n1x.ps1 start -Profile ds41f` |
| Two passes | `.\ds4-n1x.ps1 start -Profile ds41f -LoopPasses 2` |
| Two passes with hidden guidance | `.\ds4-n1x.ps1 start -Profile ds41f -LoopPasses 2 -LoopCD 0.15` |

Run `.\ds4-n1x.ps1 status -Profile ds41f` to verify the active settings.
Run `.\ds4-n1x.ps1 stop -Profile ds41f` before switching modes. Restarting
clears the in-memory chat cache.

The second pass repeats layers 15–18 for every prompt and generated token.
It shares the weights and layer 14's compressed KV and index selection.
Each repeated layer gets its own sliding window. DSpark still drafts
normally and verifies against the repeated target. The four windows add
1 MiB per saved checkpoint. In-memory prompt, edit and turn reuse remain
available. Replay disables disk KV import and export because the existing
format cannot identify the guidance setting or store the extra windows.

`-LoopCD` accepts 0 through 1. Zero leaves the second pass unchanged.
Positive values apply `second + weight * (second - first)` across the four
hidden streams before layer 19, keeping the second pass's pre-mix.
Guidance adds 80 KiB of scratch per prefill row (160 MiB at 2,048 rows).
This follows the [1214 replay experiment](stc/README.md#replaying-layers-on-1214).
It needs no extra weights. Automatic depth and thinking-only replay
are unsupported.

Use the [quality suites](../../docs/benchmarks/quality.md) to compare
scores, generated tokens and output-cap hits on matching prompts.
A shorter answer that hits the cap or fails grading is not a quality win.

## OpenCode prompt caching

The Windows hVQ launcher keeps up to four chat histories in memory.
One chat runs at a time. The other three can retain their prompts,
committed turns and optional checkpoints for edits. A returning chat
becomes the most recently used. When all slots are full, a new history
replaces the least recently used one.

Parking requires an outgoing prompt of at least 2,048 tokens. Two agents
can share a system prompt or tool definitions. A partial match lets the
second agent reuse that work while the first keeps its own history, subject
to the slot and memory limits. A full prompt or turn match resumes its slot.

With four chats the default [ExpertPager](README.md#hvq-weight-paging)
can retain up to 1,280 MiB of parked checkpoints when headroom permits.
The active request has a separate budget. Set `-ParkingLimitMiB 768`
to match the fully resident server's parking ceiling.
At restore, the engine budgets half the available Windows RAM above
2,048 MiB. For example, 2,900 MiB available allows 426 MiB for parking.
Prompts get space first, then committed turns, then edit checkpoints,
most recent first within each group. Below 3,584 MiB the engine drops
edit checkpoints. At 2,048 MiB or less it can finish a matching restore
and then releases all parked chats.

To limit histories, set `$env:DS41_N1X_CHAT_SLOTS='2'` or `'3'` before
starting the server. Two slots retain the original 384 MiB parking cap.
A directly launched binary with parking enabled and no slot setting uses
two slots.

For a short final user turn, the server saves an edit checkpoint at
an existing prefill boundary before the user role marker. This
uses the loaded model's user token and leaves batch boundaries intact.
It applies to text prompts up to 131,072 tokens with the last user marker
in the final chunk's worth of input. Exact sampled repeats need a fresh
suffix to initialize the sampler. Exact greedy repeats can reuse all
prompt tokens.

To inspect a local request, look for `[v41] KV reuse` in
the log reported by `(.\ds4-n1x.ps1 status).ServerLog`. The numerator counts reused
tokens and the denominator counts the full prompt. OpenAI-compatible
clients get `usage.prompt_tokens_details.cached_tokens`. For streaming,
request `stream_options.include_usage` and read the last usage event.
A change near the start of the system prompt or tool schema can give zero.

Check `[kv-chat]` in the same log for a miss. `common/active=100/4000`
means the new prompt shares the first 100 tokens of the 4,000-token
active prompt. `common/parked1` measures the most recently parked chat.
The `parked` field shows reserved memory versus the current budget.
`borrow` marks a partial match. A `drop` removes a checkpoint while
`evict` removes a history.
The log reports lengths and available RAM without token IDs or text.

| Log reason | What happened |
| --- | --- |
| `replacement` | A new history needed a slot. |
| `low-memory` | Below 3,584 MiB for edits, at or below 2,048 MiB for parking, or the memory query failed. |
| `parking-budget` | The remaining shared budget could not fit this checkpoint or chat. |
| `short-prompt` | The outgoing prompt had fewer than 2,048 tokens. |
| `no-prompt` | No valid prompt checkpoint was available to park. |

A high dedicated GPU memory reading alone does not trigger these rules.
The launcher sets `DS41_N1X_CHUNK=auto`. Before allocating text prefill
scratch, the engine caps each chunk at 512 rows below 5,120 MiB available,
1,024 rows below 5,632 MiB, and 2,048 rows otherwise. This leaves context
length and slot count unchanged. Smaller chunks can slow prefill and
change floating-point rounding. For repeatable comparisons set
`$env:DS41_N1X_CHUNK='2048'` before starting, or pin `1024` or `512`.

Reuse checks token IDs, image identities and model state. Keep this
single-user endpoint local. Chat names do not isolate cache entries.

Set `$env:DS41_N1X_CHAT_CACHE='0'` to disable parking or
`$env:DS41_N1X_PREFIX='0'` to disable partial checkpoints before a
fresh start. Rebuild older servers to use these launcher defaults.
Run the [synthetic check](hvq_chat_cache.py) with the server stopped.

```powershell
python native/windows/hvq_chat_cache.py target/chat-workers --shared-prefix --agent
python native/windows/hvq_chat_cache.py target/chat-cache-check --long-chat --agent
python native/windows/hvq_chat_cache.py target/chat-slots --compare-slots --agent
python native/windows/hvq_chat_cache.py target/chat-slots --large-slots
```

The [slot comparison](../../docs/benchmarks/ds41-hvq-n1x-bench-2026-12-18/chat-slots.csv)
cycled through four synthetic conversations and then continued each one
in the same order. Times cover the four follow-ups in one run per mode,
excluding startup and initial prefill. The fifth chat displaced the
least recently used history in the four-slot run.

| History limit | Cached tokens | Fresh tokens | Follow-up time |
| --- | ---: | ---: | ---: |
| 2 | 0 | 16,878 | 21.63 s |
| 4 | 16,810 | 68 | 1.93 s |

With automatic chunk sizing, four synthetic histories of 17K, 36K, 113K
and 46K tokens reused 212,360 of 212,428 tokens on return. The four
follow-ups took 2.12 seconds combined in one run. Parked allocations
peaked at 732.4 MiB. One edit checkpoint was dropped and all four full
histories survived. The initial 113K request took 106.3 seconds. The
graph idle timer starts after a request finishes and leaves chat
checkpoints intact.

In the shared-prefix check, the second worker reused 4,096 tokens of
common instructions. The first worker then reused 4,708 of 4,725 tokens,
and the second reused 7,588 of 7,605. Each returned its own project
number. These are synthetic checks. A changed tool schema, a rewritten
history or memory pressure can still cause a cold prefill.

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
  can keep one verification workspace for greedy text prompts of 9â€“64
  tokens with at most 512 positions including generation headroom.
  This cost about 209 MiB of private memory while idle. The server
  checks for 4 GiB of free RAM on return, on reuse and every five
  seconds while the workspace is parked. The launcher sets
  [idle cleanup](../../docs/benchmarks/ds41-hvq-n1x-1214-2026-12-16/graph-reuse.md#idle-reclamation-and-client-labels)
  to 60 seconds. Set `$env:DS41_N1X_GRAPH_IDLE_SEC='0'` to disable the
  timer. Releasing a graph leaves the prompt KV cache intact.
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

## First-use weight loading

The Windows hVQ launcher queues two direct reads of the base weights
and keeps Engram rows in the Windows file cache. In a [four-launch
comparison](../../docs/benchmarks/ds41-hvq-n1x-1214-2026-12-16/startup.md), mean time to
readiness fell from 22.54 to 19.37 seconds. The default is
`DS4_N1X_DIRECT_WEIGHTS=2`. Set `$env:DS4_N1X_DIRECT_WEIGHTS='1'` for
one direct read at a time or `'0'` for buffered reads. Set
`$env:DS41_N1X_ENGRAM='0'` to disable parallel Engram prefill reads.
The benchmark scripts set their own reader and prefill options.

Startup can defer weights even in eager mode. On the first prompt the
engine copies some of these weights to CUDA memory and registers other
GGUF ranges for direct access. The split depends on available memory.
Both remain available to later prompts. The Windows V4.1 server releases
the four 64 MiB upload buffers after a successful request, including
when it keeps a verification workspace.

The [first-use comparison](../../docs/benchmarks/ds41-hvq-n1x-bench-2026-12-18/first-use.csv)
uses four fresh launches with the default copy size, reversing the
order for the second pair. The staging pool fell from 256 MiB to zero
after the first response. This reduces idle pinned RAM. The weights
still occupy memory and uploads still need the pool while in progress.

Run the [probe](hvq_first_use.py) with the server stopped. Its output
directory must be new. The optional `--copy-mib` accepts 16, 64 or 128
for comparison with the [earlier trials](../../docs/evidence/experiments/n1x-1214-hvq.md#option-measurements).

```powershell
python native/windows/hvq_first_use.py target/first-use
```

In `requests.jsonl`, `device_mib`, `mapped_mib` and `staging_mib` come
from the server's `/metrics` counters two seconds after each response.
The older Windows binary reported zero registered model memory. Use
the `CUDA mapped` entries in `server.log` to check that number. The
trace columns in the CSV sum mapped and copied weight payloads since
readiness. Allocation counters include alignment padding.
