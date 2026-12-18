# DeepSeek V4.1 Flash 1214 STC on Windows ARM64

Experimental N1X profiles based on `0a88925b`. Rust owns the text graph,
tokenization, cache, generation and localhost HTTP. CUDA 13.5 runs the
matrix operations, rANS and fixed-width decoders, routed experts, sparse attention and
index scoring. No Python process, conversion or additional drafter download
is required for inference.

## Native launcher

Use ARM64 Rust, Visual Studio with ARM64 C++ tools and CUDA 13.5. Keep
the [OhRats checkpoint](https://huggingface.co/OhRats/DeepSeek-V4.1-Flash-1214-STCQuant)
under `$HOME/models/OhRats/DeepSeek-V4.1-Flash-1214-STCQuant`, or pass
`-Model` with that parent directory. Both profiles require the official
1214 `config.json`, `tokenizer.json` and `chat_template.jinja` under `base`.
Run only one model at a time. One build supports both profiles.

| Profile | Shards | Wire model ID |
| --- | --- | --- |
| `ds41f-1214` | 1–46 in `stc-1.5`, 47–48 in `stc2-2.19` | `DeepSeek-V4.1-Flash-1214-STC-1.5` |
| `ds41f-1214-2.19` | 1–48 in `stc2-2.19` | `DeepSeek-V4.1-Flash-1214-STC2-2.19` |

```powershell
$variant = 'ds41f-1214-2.19'
.\ds4-n1x.ps1 build -Profile $variant
.\ds4-n1x.ps1 test -Profile $variant
.\ds4-n1x.ps1 bench -Profile $variant
.\ds4-n1x.ps1 start -Profile $variant
.\ds4-n1x.ps1 status -Profile $variant
pwsh -NoProfile -File tests/stc_1214/live.ps1 -Profile $variant
pwsh -NoProfile -File tests/stc_1214/quality.ps1 -Profile $variant
.\ds4-n1x.ps1 stop -Profile $variant
```

Pass the selected profile name or its wire ID in chat requests.
Use `http://127.0.0.1:8081/v1` as the OpenAI base URL. The host offers
`GET /health`, `GET /v1/models` and `POST /v1/chat/completions`.
Chats run serially. Health and model queries can answer while a chat is
running, so `Ready` means the server is available and may still be busy.
See [cold and warm timings with one and three clients](../../../docs/evidence/experiments/n1x-1017-vs-1214.md).
Chat accepts text and function calls, ending with
a user message or tool result. Streaming uses SSE. The server defaults to
temperature 1 and top-p 0.95. Pass `temperature: 0`
for greedy decoding. One-shot CLI and answer tests are greedy.

OpenCode uses `ds4-drm-rs/DeepSeek-V4.1-Flash-1214-STC2-2.19`.
An active HTTP/1.1 stream flushes each event and sends an SSE comment
every 15 idle seconds during prefill or generation. Queued chats wait
for the previous chat to finish before sending headers. For long queues,
set the local OpenCode provider's `settings.headerTimeout` in milliseconds
(for example, `5400000` for 90 minutes).
With `stream_options.include_usage`, the last chunk before
`[DONE]` reports token counts and prefix reuse. OpenCode 2.5.1 sent
`max_completion_tokens: 32000` even with no output limit in this config.

Both 1214 profiles default to 262,144 positions for the rendered prompt
and output combined. With no explicit limit, replies can use all remaining
positions. An API `max_completion_tokens` or `max_tokens` value takes
precedence over the launcher's optional `-MaxTokens` default. The server
rejects requests that exceed the available context or 16 MiB body limit.

## Function calls

Both formats follow the [1214 encoder](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/encoding.py#L143-L187)
for literal text. Quoting a reasoning or DSML marker in a user message,
tool result or schema leaves it as text. The template and validated replay
supply control tokens. Assistant text also permits eight grounding markers.
The template still rejects image placeholders in text.

Send OpenAI function definitions in `tools`. Omit `tool_choice` or use
`auto` to allow calls. Use `none` to disable them. Forced choices are
unsupported. The official 1214 template renders the definitions and
prior calls. The [Rust parser](tools.rs) holds a DSML block until the
model finishes. The two newlines before the block belong to the template.
JSON and SSE omit that separator from prose so replay adds it only once.
Both return `tool_calls` with IDs, names,
JSON argument strings and a `tool_calls` finish reason. Partial calls
are never dispatched. A malformed block or unknown function returns
an error.

The server keeps up to 1 MiB of recent sampled call text in memory.
Replay matches the ordered IDs, names and typed arguments, even if the
client reorders JSON keys. Results follow call order. Edited calls,
unrecognized IDs and evictions use the pinned template. Restarting
clears the history. See the [parallel replay checks](../../../docs/evidence/experiments/n1x-1214-tool-replay.md).

The client validates arguments, handles permissions and runs the tool.
Send the assistant message back with one `role: tool` text result per
call, matching its `tool_call_id`. Preserve `reasoning_content` when
present. The server runs no commands. Test a running 2.19 server with
`python tests/stc_1214/tools.py`. The test supplies a fixed clock value.
At effort 90 on STC2 2.19, JSON and SSE returned the declared call.
Returning the streamed message and result reused all 323 prior tokens.
Only the 16 new tokens required prefill (1.35 s).

## Reasoning controls

Both profiles default to High (75) for chat and one-shot generation.
Pass `-ReasoningEffort` to `start` or `run` to change it. Check
`default_reasoning_effort` at `GET /v1/models`. A request's top-level
`reasoning_effort` overrides the server default. Omitted or null uses
the server default. Effort changes the prompt, so switching levels may
require fresh prefill. The value describes thoroughness in the
[1214 template](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/chat_template.jinja).

| OpenCode suffix | API and launcher values | Template |
| --- | --- | --- |
| `#none` | `none` | Direct answer |
| `#low` | `minimal`, `low` | 50 |
| `#medium`, `#high` | `medium`, `high`, `xhigh` | 75 |
| `#max` | `max` | 100 |
| | Integer from 1 to 100 | Exact value |

Select the variant in OpenCode or append it to the model ID.
`opencode run --thinking` shows the reasoning separately. In JSON and
SSE, `reasoning_content` carries thinking and `content` carries the final
answer. The one-shot launcher prints only the final answer. Both phases
share the reply budget. If it runs out during thinking, `finish_reason`
is `length` and the answer is empty. Usage includes
`completion_tokens_details.reasoning_tokens`. The closing delimiter
counts toward total completion tokens. Short answer checks, the 8K
benchmark and the historical quality suite explicitly use direct answers.

## Context storage

The native test path supports one live text prefix.
Above 16,384 keys, layer 20 selects 2,048 eight-key blocks per query,
pinning the newest visible block. Layers 24, 28, 32 and 36 rescore
those candidates. Indexers retain up to 512 compressed rows, and each
layer also reads its causal 128-token window. The four FP32 compressed
banks use about 1.56 GiB at full capacity. Raw history trims in chunks,
keeping at least 4,096 recent rows after trimming. Earlier edits can
require fresh prefill. The score buffer stays bounded at 128 MiB.
It uses FP32 activations, index scoring and KV. It does not implement the
publisher's simulated low-precision activations, vision, disk KV,
parallel banks or the full production serving contract. Use
`ds41f-1017` for the original 1017 GGUF server. The short name changes
in the N1X PowerShell launcher and the STC2 HTTP API. The separate
GGUF executable retains its legacy internal profile name.

## Long context checks

On N1X, CUDA 13.5, base `f68286bc` plus these changes, `ds41f` reported
262,144 positions and three draft tokens. A request without a token
limit stopped naturally after 148 tokens. The 16,977-token ledger
returned `72519` on first send, resend and continuation. Prefill took
184.26 s, 0.28 s and 1.73 s respectively. The last two requests reused
16,976 and 16,979 tokens. Repeat with the running server using
`pwsh -NoProfile -File tests/stc_1214/live_long.ps1 -Profile ds41f-1214-2.19 -Extended`.

The GPU test `long_rank` checks selection at 262,144 synthetic keys
against the [reference algorithm](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/inference/model.py#L570).
Full-window generation and retrieval remain untested. The 8K speed
comparisons below used a 16,384-token context.

### Sparse index selection

`DS4_STC_SELECT=1` enables [CUDA selection](select.cuh). This is the
default on STC2 2.19. STC-1.5 retains CPU selection. Use `0` to disable
the CUDA selector. Only tiles of at least 32 queries with more
than 512 keys qualify. The host still builds layer 20's 2,048-block
shortlist beyond 16,384 keys. Subsequent selectors can use that map
directly. Narrow verification and decode stay on the CPU selection path.

The rank kernel produces the same FP32 scores. Four byte histograms
determine the cutoff in Rust `total_cmp` order. A scan emits winners and
the earliest ties in increasing key order. The 512 IDs per query reuse
the consumed query buffer. No additional persistent GPU allocation.

With `DS4_STC_PROFILE=1`, `rank_us` includes ranking, any device selection
and readback. `select_us` covers host processing after readback. Sum them
for a fair comparison. `index_bytes` counts logical readback, separate
from SSD traffic. Run ignored tests `index_screen`, `filtered_selection`
and `long_rank` serially on an idle GPU. The
[N1X comparison](../../../docs/evidence/experiments/n1x-1214-select.md)
measured 630 to 72 MiB of index readback and 2.68 to 2.12 s for ranking
and selection on the 8K ledger. Total prefill varied more than this saving.

## Source-based tests

Run `perf::ffn_prompt_shape` with `STC_ROOT` before `perf::ffn_scores`.
The tokenizer check needs no GPU. The fixture trims the middle of the
source to retain 9,177 tokens and a 6,144-token compressed prefix.
Rebuild both timing arms from the same source. Source edits can change
the token IDs even when the dimensions match.

## Execution

The [publisher's packer](https://github.com/OhRats-Technologies/stcquant/blob/d9540abddae17736971b36685ff13ce941e14b71/scripts/hf_job_dsv41_pack_stc2.py)
stores each fixed-width expert matrix as eight planes of 32-bit words,
one signed FP16 scale and one starting state per 128 weights. The
[CUDA decoder](fixed.cuh) walks the trellis, checks the closing state
and uses the 128-wide transform. Engram keeps its row-contiguous layout.
The dense trunk uses native BF16 and FP8 E4M3 with 32 × 32 E8M0 scales.
It expands to FP32 at load. The expert cache retains packed weights.

The direct reader fetches three spans per STC2 expert and two per rANS
expert. Two intervening shape tensors stay in the fixed code span to
avoid a host copy. A fixed slot occupies 9,676,816 bytes including those
16 bytes. An rANS slot occupies 8,156,160 bytes. Cache pressure and
admission use the active format. Set `DS4_STC_PROFILE=1` to log payload
bytes and direct-read time per phase. Payload excludes page alignment.
STC2 passes of at least 1,024 tokens [prepare Engram rows ahead](../../../docs/evidence/experiments/n1x-1214-engram.md)
at layers 0 and 13 for use at layers 1 and 14. Up to four CPU workers
hold at most 96 MiB of row data. For single-tile compression passes,
the same workers [prepare both layers for two tiles](../../../docs/evidence/experiments/n1x-1214-engram.md#across-single-tile-passes).
Set `DS4_STC_ENGRAM_PIPELINE=0` before launch for the one-layer
lead only or `DS4_STC_ENGRAM_AHEAD=0` for synchronous lookup.
Short appends, decode and STC 1.5 stay synchronous.

With profiling, `engram_lookup_us` measures the wait on the model thread,
including inline gathers. `engram_worker_us` sums overlapping worker
times, including page faults. Do not add these counters to estimate wall
time. `engram_mix_us` measures the projection and residual update.

* [Official inference reference](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/main/inference).
  Check the base files and normalized Engram lookup by SHA-256. Dense
  matrices expand at load. Packed experts enter a shared LRU on demand.
* [Batched prefill](route.rs) groups rows by selected expert at 32 or
  more tokens, up to 1,024 per chunk. Pick the kernel by the number of
  rows assigned to each expert. Narrow appends use packed dot products.
* The native cache ceiling defaults to 48 GiB. Set `DS4_STC_CACHE_GIB`
  to 1–54 before launch. The pool checks CUDA free memory before routing.
  At 7 GiB or less it trims toward 8 GiB, then permits growth past
  10 GiB free. A layer can request almost 3 GiB. These checks cannot
  reserve memory or respond to new allocations while idle.
* [DSpark](generate.rs) uses the three local stages and Markov head.
  Auto and on request three proposals by default, configurable from one
  to five. Use `-MtpMode off` for plain decoding. The draft is greedy.
  The target samples each verify row at the request settings and commits
  only the matching prefix. Every rejected suffix is discarded, including
  its compressor rows. No external sidecar is needed.
  On 2.19 with three proposals, set `DS4_STC_ADAPTIVE=1` before launch
  to experiment with verifying shorter prefixes. It uses the checkpoint's
  confidence head and recent SSD read time. This can change seeded text.
  [The 8K test](../../../docs/evidence/experiments/n1x-1214-dspark.md)
  saved 4.5% across three sampled decodes but slowed warm greedy replay.
  The default remains fixed depth.
* [Checks](checks.rs) cover pair boundaries, rotary positions, sampling
  and prefix acceptance. After building, run the following from the repo root.

```powershell
$env:Path = "$PWD/target/stc-test;$env:CUDA_PATH/bin/arm64;$env:Path"
cargo test --release --locked --manifest-path native/windows/stc/Cargo.toml --target-dir target/stc-build
# Run after stopping any model server.
$dir = "$HOME/models/OhRats/DeepSeek-V4.1-Flash-1214-STCQuant"
.\target\stc-test\ds4-stc.exe long $dir 3 16384 10
```

## N1X CUDA changes for both 1214 profiles

Windows ARM64 RTX Spark N1X, CUDA 13.5, driver 621.47, 2026-12-15.
Base `f68286bc` plus the 1214 STC2 changes. The [original comparison](#stc2-versus-stc-15-on-n1x)
below used the earlier build. We repeated the same greedy 8K fixture
in fresh processes with 48 GiB of expert slots and DSpark depth three.
The first pair ran 1.5 then 2.19, the second 2.19 then 1.5. Automatic
clocks, five-second sampling, one active model. Times exclude load.
Follow-up includes 20 new input and eight output tokens. The 128-token
writing column covers decode alone.

| Version | 8K prefill s | Expert GiB | Follow-up s | Writing s | Writing t/s | Median SM MHz |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.5 earlier, two-run mean | 115.94 | 58.30 | 4.610 | 43.644 | 2.93 | 2,002 / 2,041 |
| 1.5 with sweep | 101.44 | 56.42 | 5.077 | 42.160 | 3.04 | 2,051 |
| 1.5 default, no sweep | 100.84 | 58.30 | 4.514 | 42.159 | 3.04 | 2,070 |
| 2.19 earlier, two-run mean | 114.17 | 161.83 | 3.296 | 28.870 | 4.43 | 1,963 / 1,982 |
| 2.19 default 1 | 92.08 | 70.55 | 3.361 | 25.192 | 5.08 | 1,983 |
| 2.19 default 2 | 92.83 | 70.55 | 3.350 | 25.431 | 5.03 | 2,047 |

All runs passed retrieval, resend and the three-number continuation.
Each version matched its own earlier 128-token answer and draft counts.
The 2.19 default averaged 88.61 prefill and 5.06 decode tokens/s.
The short cached follow-up took 0.06 s longer. The earlier 2.19 decode
times ranged from 26.60 to 31.14 s. Treat the gain over their mean
as workload-specific. Profiling adds logit readback and hashing.

The 1.5 sweep saved 1.88 GiB in prefill reads but added 0.56 s to the
follow-up versus the new default. Without it, all 71 logit hashes
matched the earlier 1.5 run. On 2.19 the sweep changed logit hashes,
but both final runs matched all 59 hashes from the sweep-only change
on top of GPU attention. Peak sampled GPU use stayed at 82.13 GiB
for 1.5 and 84.77 GiB for 2.19, within 0.05 GiB of the original peaks.

Set controls before launch. Use `0` to disable a path. Only 2.19
enables layer sweeps by default.

### What changed

* `DS4_STC_HEADS` keeps the query projection, both RoPE calls, sparse
  attention and grouped output projection on device. The same host
  frequencies feed the new CUDA rotation. A 64 × 512 FP32 row crosses
  the host boundary four fewer times. This saves 110 GiB of logical
  transfers on this fixture. The 1,024-row layer-2 test took 88.23 ms
  versus 163.46 ms. On 2.19, enabling this alone reduced 8K attention
  time from 49.86 to 35.48 s and prefill to 99.64 s. All 59 target
  logit hashes matched.
* `DS4_STC_SWEEP` visits the last two or three 1,024-row tiles one
  layer at a time. Disabling it also prevents a joined prefix.
  Each tile retains its own causal selection. The full tail needs up
  to 280 MiB extra host storage for hidden states and draft taps, plus
  selection lists. The expert pool and CUDA batch width stay fixed.
  On 2.19 the first sweep took 96.11 s. Misses fell from 17,957 to
  7,828 and direct reads from 25.77 to 11.77 s. Reads overlap GPU
  work. The saving in elapsed time is smaller than the read delta.
* `DS4_STC_PREFIX_SWEEP=2` is the 2.19 default. When five or six
  compressed tiles remain and the full tail fits one pass, the
  [joined schedule](../../../docs/evidence/experiments/n1x-1214-prefix.md)
  shares experts across both parts through layer 19. It needs prompt
  skipping and the tail sweep. Allow up to 480 MiB of extra host
  activations plus selections and window history. The CUDA tile, expert
  budget and minimum full tail are unchanged. Use `0` for single prefix
  tiles or `1` to test a separate sweep of up to six tiles.
  With an idle GPU and `STC_ROOT` set to the checkpoint directory, run
  the ignored `perf::prefix_scores` test to compare an 8K code prompt
  against single tiles and a 512-row control with cold expert slots.
* Set `$env:DS4_STC_PREFIX_SWEEP = '3'` before starting 2.19 to try
  the [wider sweep](../../../docs/evidence/experiments/n1x-1214-prefix.md#wide-sweep).
  With at least five compressed tiles and up to 17 total remaining,
  it also joins a tail that spans four tiles. The full pass holds up to
  1.33 GiB of host activations plus selections and history. It cut 16K
  expert loads by 70%. Timing varied, particularly on the first run.
  Remove the override with `Remove-Item Env:DS4_STC_PREFIX_SWEEP`
  before the next start to restore the default. For the GPU checks,
  use `perf::wide_session` and `perf::wide_scores` on an idle device.
* Set `$env:DS4_STC_FFN_BATCH = '1'` before launching 2.19 to
  [share expert expansion across up to three tiles](../../../docs/evidence/experiments/n1x-1214-ffn.md).
  This works with the default prefix schedule and requires device
  gathering. It adds 232 MiB of GPU scratch. Warm prefill took 21.8%
  less time on a 9,177-token request. A 16K guide changed wording.
  Leave it unset or set it to `0` to use the original execution order.
  In profiles, compare `tile_groups` with the sum of `groups` to see
  how many expert groups merged. `expansions` counts full STC2 expert
  expansions for SGEMM, excluding small packed groups.
* `DS4_STC_SHORTLIST` uses one warp per row to select seven candidates
  from 384 experts at 32 or more rows. Rust recomputes the scores and
  six weights, fetching a full row when the cutoff is close. Layer 0
  routing for 1,024 rows fell from 9.59 to 1.55 ms on 2.19 and 9.67
  to 1.44 ms on 1.5. Candidate order, final weights and tie tests passed.
* `DS4_STC_DEFER_SHARED` issues confirmed expert reads before downloading
  the shared FFN output in verification. `DS4_STC_GREEDY` keeps Markov
  draft bias addition and greedy token selection on the GPU. Temperature
  sampling stays on the host. Profiling still downloads target logits to
  cross-check greedy IDs and calculate hashes.
* Only 2.19 has fixed 128-weight expert blocks. The CUDA decoder derives
  signs and the next state for eight symbols using binary parity masks.
  The scalar comparison matched on 6,150 blocks. The isolated four-row
  verification time changed from 2.18 to 2.13 ms in one screen. The
  combined results cannot isolate a speedup from this change.

### Accuracy and rejected trials

On the 2.19 fixed ledger continuation, the hot-first ordering of expert
sums changes with LRU state. The 2,631-token test compared 31 positions
against 1,024-row prefill. All three comparisons kept all 31 top tokens.

| Change | Frontier KL | Mean KL | Mean NLL change |
| --- | ---: | ---: | ---: |
| 512-row control | 8.056e-4 | 3.042e-4 | +0.00816 |
| Three tiles | 8.056e-4 | 3.043e-4 | +0.00815 |
| TF32 output projections | 1.776e-3 | 1.734e-3 | +0.01440 |

TF32 took 3.53–3.67 ms versus about 11.2 ms for 1,024-row output
projections. Keep FP32 given the extra drift. Enabling BF16x9 had
little effect. CUDA Graph replay of the two output projections had mixed
timings at widths 4, 5 and 1,024. No production capture was added.

In the 2.19 warm 48-token writing test, baseline decode took 5.607/5.650 s,
deferred readback 5.573/5.603 s and both decode changes 5.562/5.575 s.
These runs had no misses. The test does not isolate cold read overlap.
Depth two took 6.314 s including 77 misses. All produced the same text.
Keep three proposals. On a separate 128-token trace a 0.55 confidence
cutoff would have skipped 42 of 151 proposals, including 10 of 76
accepted tokens. A previous-layer prediction of the next router's top
two experts per row would have covered 459 of 2,090 cold selections
at the cost of 229 unused reads. Neither speculative policy was enabled.

Use the ignored tests `attention_path`, `router_screen`, `token_selection`,
`fixed_parity`, `dense_screen`, `sweep_scores` and `fixed_tail` with the
environment below. Run them serially. The last two load the full 2.19
model. The score test also runs the test-only TF32 comparison.

### Sampling at effort 90

The [paired check](../../../tests/stc_1214/sampling.py) uses the local
OpenAI endpoint at temperature 1 with top-p 0.95 and 1.0. It records
completed answers, valid tool arguments, task success, truncation and
latency. The [measurements and commands](../../../docs/evidence/experiments/n1x-1214-sampling.md)
separate capped runs from longer retries. Reasoning consumes the same
request budget as the final answer.

### 1214 cache and decoder trials

The [Balanced measurements](../../../docs/evidence/experiments/n1x-1214-battery.md)
cover STC2 2.19 only. Batching, overlap and pruning are on by default.
Set the corresponding variable to `0` before starting the server to
disable a path. STC 1.5 keeps its existing schedule.

* `DS4_STC_READY` starts cached experts during reads for missing ones
  on mixed STC2 verification batches. It needs resident inputs and batched
  verification. `DS4_STC_OVERLAP` adds a second pinned upload buffer
  (about 56 MiB). Both default on for 2.19. The
  [8,520-token comparison](../../../docs/evidence/experiments/n1x-1214-ready.md)
  measured 26.53 to 22.42 s for a 128-token continuation with unchanged
  expert payload.
* `DS4_STC_BATCH` groups confirmed verification misses into reads of
  up to six experts, keeping shared LRU and the original route order.
* `DS4_STC_MIX` overlaps shifted mHC input preparation and coefficient
  work for 256 or more rows. It uses up to two additional CPU workers.
* `DS4_STC_PRUNE` skips entire decoder tiles before the earliest required
  raw window. The compressed bank, prefix reuse floor and 128 draft rows
  remain intact.
* `DS4_STC_COPY=1` tries matching eight committed tokens to propose the
  next tokens before calling DSpark. The target verifies both sources.
  Copying is off by default. It can change the number of random draws.

### Compressed prefix trial

These results describe the earlier four-tile test. See the
[joined schedule](../../../docs/evidence/experiments/n1x-1214-prefix.md)
for the current default.

2026-12-15, N1X CUDA 13.5, base `f68286bc` plus the 1214 changes.
Two fresh STC2 2.19 processes ran `bench` at 262,144 context with 48 GiB
of expert slots, greedy sampling, DSpark depth three and automatic clocks.
The full tail sweep stayed enabled. Median SM MHz uses five-second samples
above 20% GPU utilization.

| 8K ledger | Prefill s | Expert misses | Read s | Follow-up s | 128-token decode s | SM MHz |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Single tiles | 94.29 | 7,828 | 11.65 | 3.268 | 24.372 | 2,002 |
| Four tiles | 95.02 | 7,828 | 11.64 | 3.265 | 24.214 | 1,937 |

Through position 5,120 both runs needed only 3,830 loads for 5,326 slots.
Retrieval, resend, follow-up and the writing sample matched. Both accepted
76 of 151 writing proposals. With equal reads and one pair, the small
timing differences do not justify enabling the switch.

The separate `perf::prefix_scores` probe used 8,192 tokens of Rust code,
no drafter and 16,384 context. It cleared expert slots between arms.
Prefill took 168.18 s for single tiles and 121.23 s grouped, but the second
arm could reuse mapped pages. Misses rose from 17,916 to 18,651 and
expert reads from 25.67 to 26.66 s. The fifth tile alone needed 2,345
loads after a four-tile sweep versus 647 with single tiles.
All 25 forced positions retained their top token. Frontier KL was
7.07e-6, mean KL 7.49e-5 and mean NLL change −0.00337.
The initial 512-row control gave 3.30e-7 mean KL but started the full
tail at 4,608 instead of 5,120. The probe now fixes that boundary before
splitting. Repeat the aligned control before any adoption.

In reverse order, `perf::prefix_profile` isolated those first 5,120 rows
in fresh processes with the same code prompt. Set `DS4_STC_PREFIX_SWEEP`
to 1 then 0. Both runs could reuse OS file pages. Times exclude loading.

| Prefix | Wall s | Expert misses | Read s | Staging s | Engram lookup s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Four tiles then one | 55.24 | 8,797 | 12.55 | 23.42 | 0.938 |
| Single tiles | 55.12 | 8,052 | 11.51 | 23.33 | 0.944 |

The speedup did not repeat. Reads are included in staging. The first
four tiles saved 953 loads but the last cost 1,698 extra. Keep single
tiles for the compressed prefix.

## STC2 versus STC-1.5 on N1X

Windows ARM64 RTX Spark, CUDA 13.5, 2026-12-15, base `f68286bc` plus
this change. The 48 local STC2 shards totaled 217,664,852,100 bytes.
Each run launched the same release executable in a fresh process with
a 48 GiB expert cache, greedy sampling, DSpark depth 3 and automatic
clocks. Run `bench` with `$env:DS4_STC_PROFILE = '1'` for the extra
counters. The OS file cache was not flushed.

| Run order | Load s | 8K prefill s | Read s | Follow-up s | 128-token decode s | Tokens/s | Median SM MHz |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2.19 first | 16.81 | 114.43 | 25.84 | 3.304 | 31.141 | 4.11 | 1,963 |
| 1.5 second | 7.31 | 116.15 | 10.56 | 4.585 | 43.784 | 2.92 | 2,002 |
| 1.5 first | 7.56 | 115.72 | 10.55 | 4.635 | 43.504 | 2.94 | 2,041 |
| 2.19 second | 17.29 | 113.91 | 25.83 | 3.288 | 26.599 | 4.81 | 1,982 |

Mean times and pooled throughput over both orders. Read time is inside
prefill and can overlap work. Load covers model initialization. The
first answer sums load, prefill and decode. Follow-up includes 20 new
prompt tokens and eight generated tokens. Device samples every five
seconds include startup and teardown.

| Measurement | STC-1.5 | STC2-2.19 | Change |
| --- | ---: | ---: | ---: |
| Load | 7.44 s | 17.05 s | +9.62 s |
| 8,192-token prefill | 115.94 s | 114.17 s | −1.5% |
| Prefill rate | 70.66 t/s | 71.75 t/s | +1.5% |
| First answer including load | 124.20 s | 131.99 s | +6.3% |
| Resend, 8,191 cached | 0.789 s | 0.595 s | −24.6% |
| Follow-up, 8,194 cached | 4.610 s | 3.296 s | −28.5% |
| Writing, 8,173 cached, decode only | 43.644 s | 28.870 s | −33.9% |
| Decode rate | 2.93 t/s | 4.43 t/s | +51.2% |
| 8K expert payload | 58.299 GiB | 161.833 GiB | +177.6% |
| Writing decode expert payload | 24.634 GiB | 33.462 GiB | +35.8% |
| Peak sampled GPU use | 82.12 GiB | 84.81 GiB | +2.69 GiB |

Both returned `72519` on retrieval and resend, then repeated it three
times as requested. Each version repeated its own 128-token answer.
The two versions wrote different prose. DSpark accepted 64/186 drafts
on 1.5 and 76/151 on 2.19. That reduced target passes from 63 to 51.
Decode time per pass, including drafting, fell from 693 to 566 ms.
Routed expert time fell from 25.81 to 12.25 s. Draft acceptance and
routing depend on the output. The 4.54 s spread between 2.19 runs
remains unexplained despite matching answers, misses and acceptance.
Both runs beat 1.5. The difference measures the full generation path.

### Cache sensitivity

At 48 GiB, 2.19 incurred 17,957 expert misses versus 7,675 for 1.5.
Of these, 11,040 versus 1,187 came in the last two 1,024-token
chunks. One extra 2.19 run with `$env:DS4_STC_CACHE_GIB = '54'`
reduced misses to 8,777 and prefill payload to 79.10 GiB. Reads took
13.20 s within a 108.81 s prefill. The same writing answer took
25.436 s (5.03 tokens/s), reading 29.01 GiB of experts. Peak sampled
GPU use was 91.26 GiB with 14.44 GiB CUDA free at completion.
Keep the 48 GiB default pending repeats on more prompts. Clear the
override with `Remove-Item Env:DS4_STC_CACHE_GIB`.

### Answer checks

Run [quality.ps1](../../../tests/stc_1214/quality.ps1) once per running
profile. Each JSON line contains the expected value, full answer, finish
reason and exact match. The 16 independent, non-thinking requests used
greedy sampling, DSpark depth 3 and a 192-token limit. The first three
questions were known diagnostics.

| Scoring | STC-1.5 | STC2-2.19 |
| --- | ---: | ---: |
| Completed, correct final value by inspection | 5/16 | 10/16 |
| Completed, trimmed output exactly equals key | 4/16 | 8/16 |
| Correct completed values on the 13 new cases | 4/13 | 7/13 |

Both got ledger (93), clock (38), mapping (green), revision (9417)
and allocation (7) right. Only 2.19 got tolls (25), schedule (14),
percentage (96), weighted mean (74) and LRU misses (6) right. Both
explained the ledger, and 2.19 explained the schedule despite the
format instruction. STC-1.5 reached the right Python loop value (3)
at the length cap without finishing. STC2 returned 7.

Both missed shipping, pipeline, list slicing, SQL join and interval
overlap. The shipping and pipeline prompts were variations on tolls
and schedule. The extra successes warrant further testing on real
tasks. This small set cannot establish general reasoning or coding quality.
Both profiles passed the [HTTP checks](../../../tests/stc_1214/live.ps1)
including streaming, prefix reuse and a sampled request.

### Fixed-width CUDA checks

Run the ignored `perf::fixed_parity` test with the environment below.
The CUDA decoder matched the scalar reference on 6,150 blocks across
W1, W2 and W3 in layers 0 and 42. The test also compares packed and
expanded expert outputs and serial versus batched routing. Three
layer-0 trials put 12-row packed dots at 1.435–1.651 ms versus
1.893–1.909 ms expanded. At 16 rows the ranges were 2.168–2.260
and 1.875–2.165 ms. Switch to expansion above 12 rows for STC2.

## STC-1.5 performance probes

### Retained STC-1.5 defaults on N1X

Enable packed dots through 16 rows, device-resident intermediates,
batched verification and forward activation transforms. Keep parallel
softmax and the second upload stage opt-in. No weight conversion,
larger expert cache or change to the sampling policy is needed.

On the 8K fixture below, the two final default runs and the additional
all-off control used the same rebuilt release-mode test binary.

| Run | Prefill s | Routed prefill s | Direct read s | 128-token decode s | Routed decode s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Defaults 1 | 124.19 | 54.74 | 10.02 | 50.111 | 26.15 |
| Defaults 2 | 122.44 | 54.69 | 10.45 | 43.369 | 25.89 |
| Control 3 | 175.88 | 105.62 | 10.35 | 47.880 | 29.25 |

Including controls 1 and 2 below, mean prefill fell from 179.32 to
123.32 s (45.68 to 66.43 tokens/s). Mean decode fell from 48.71 to
46.74 s, but the ranges overlap. Both default runs accepted 64/186
drafts and produced the same answer as all three controls. Expert
and attention times together differed by about 0.55 s between defaults.
Lower sampled clocks coincided with the slower decode. The remaining
variation outside those two timers is unresolved.

The default fixed continuation had frontier KL 9.04e-13, mean KL
9.05e-13, mean NLL change +2.89e-7 and no top-1 changes in 34 rows.
The last two score differences slightly exceeded the width comparison
in magnitude. Retrieval, cached continuation, the writing sample and
all four CLI smoke answers passed. No wider accuracy claim follows.

Run one ignored test at a time with `STC_ROOT` set to the checkpoint
directory and the build output and CUDA runtime on `Path`. For example,
after running the build above, use the following from the repository root.

```powershell
$env:STC_ROOT = "$HOME/models/OhRats/DeepSeek-V4.1-Flash-1214-STCQuant"
$env:Path = "$PWD/target/stc-test;$env:CUDA_PATH/bin/arm64;$env:Path"
$env:DS4_STC_PROFILE = "1"
cargo test --locked --release --manifest-path native/windows/stc/Cargo.toml --target-dir target/stc-build perf_long -- --ignored --test-threads=1 --nocapture
```

| Test | Coverage |
| --- | --- |
| `perf_long` | Cold 8K retrieval, identical resend, continuation and a 128-token greedy writing branch |
| `warm_tail` | Rewind to the same long prefix for each 32-token comparison, including parallel softmax. Set `DS4_STC_REVERSE=1` for reverse order |
| `perf::forced_scores` | Fixed continuation with a local chunk and decode width comparison. Inspect KL, NLL and top-1 changes |
| `perf::kernel_screen` | Real layer 0 weights and synthetic inputs, serial and batched routing, attention with sink and shared projections |
| `perf::cold_groups` | Six slots, 144 cold experts per trial. Compare hashes and elapsed times across staging modes |

### How work is scheduled

For this earlier comparison, disable the
[later controls](#what-changed) before launching a new process.
Use `0` for all six controls below to
reproduce the previous paths. For the combined experiment use `16`
for the small-group threshold and `1` for the other five. Unset the
variables to restore normal dispatch.

| Control | Default | Effect |
| --- | ---: | --- |
| `DS4_STC_SMALL` | 16 for 1.5, 12 for 2.19 | Maximum rows per expert for tiled packed dots during grouped prefill, adjustable from 0 through 24 |
| `DS4_STC_RESIDENT` | 1 | Keep projection intermediates, expert gathering and the weighted sum on the GPU |
| `DS4_STC_VERIFY` | 1 | Batch one to six routed rows and reuse duplicate lookups |
| `DS4_STC_PARALLEL` | 0 | Opt in to reducing the attention softmax across warps |
| `DS4_STC_FORWARD` | 1 | Move Hadamard transforms to activations in the expanded expert path |
| `DS4_STC_OVERLAP` | 0 for 1.5, 1 for 2.19 | Alternate two event-protected upload stages |

* For small groups, decode one STC block per thread and accumulate
  multiple FP32 dot products before discarding its 256 signed codes.
  Larger groups reuse the expanded codes in SGEMM. Rotate each gathered
  input once for gate and up, then rotate the gated result for down.
  This uses the transpose of the weight transform and changes rounding.
* The shared expert and both attention output projections keep intermediate
  rows in device scratch. Prefill gathers router inputs on the GPU. The
  same rows become expert outputs after their last read. The final sum
  visits experts in the host's order, beginning with the shared result.
* Up to six verification rows share one set of distinct cache slots.
  Keep each row's route weights and addition order. The five DSpark
  positions still attend bidirectionally. Revert to serial calls if the
  pressure limit cannot hold all selected slots.
* Each 512-thread attention block reduces maxima and sums across 16 warps.
  Count the sink once and leave the chronological value accumulation alone.
* With overlapping transfers, a second pinned stage costs 46.77 MiB of
  host RAM on 1.5 and about 56 MiB on 2.19. Each stage's event follows
  its last upload on the default stream. The CPU may read into the other
  stage while GPU work is pending.
  Slot overwrites and consumers stay on the same stream. The staging
  timer measures CPU waiting and submission, excluding queued GPU work.

### Isolated measurements

Windows ARM64, RTX Spark N1X, CUDA 13.5, 1214 STC-1.5. Synchronized
wall times in milliseconds. The expert screen alternated the order
across three trials on a single packed layer 0 expert. Each cell is
the median of eight-launch averages. Sizes refer to rows assigned to
an individual expert within a wider prompt chunk.

| Rows | Inverse on weights | Packed dots | Forward on activations |
| ---: | ---: | ---: | ---: |
| 1 | 2.913 | 0.344 | 2.229 |
| 4 | 2.937 | 0.552 | 2.239 |
| 8 | 2.805 | 0.895 | 2.153 |
| 16 | 3.332 | 1.789 | 2.698 |
| 24 | 3.092 | 2.795 | 2.429 |
| 128 | 3.288 | — | 2.618 |
| 512 | 5.372 | — | 4.846 |

On synthetic inputs, four-row verification took 7.96 vs 9.18 ms with
identical outputs. Shared FFN at 1,024 rows took 8.74 vs 20.24 ms
including output readback. Attention at 128 rows and 640 keys took
7.83 vs 8.99 ms. The latter two relative L2 differences were 9.0e-8
and 4.0e-7. These checks isolate operations from storage and routing.

For 144 cold experts cycling through six device slots, mean total
time across four trials per process was 200.31, 195.94, 194.82 and
200.24 ms in single, double, double, single stage order. Direct reads
alone took 178.76–179.83 ms. All 16 result hashes matched. The test
checks early stage reuse and device slot eviction under pressure.

### 8K full-model comparison

2026-12-15 on RTX Spark N1X, Windows ARM64 and CUDA 13.5. Compare
the paths from `f74b3b03` with the six changes above in one release-mode
test binary. Each row is a fresh process with automatic GPU clocks, 48 GiB
expert cache, greedy target, DSpark depth three and profiling enabled.
The writing request reused 8,173 tokens after the three retrieval checks.
Decode time excludes prefill. The expert and direct read timers overlap.

| Run order | Prefill s | Tokens/s | Expert s | Read s | Misses | 128-token decode s | Tokens/s | Accepted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Optimized 1 | 120.51 | 67.98 | 53.63 | 10.34 | 7,678 | 43.512 | 2.94 | 65/183 |
| Control 1 | 180.81 | 45.31 | 106.56 | 9.96 | 7,684 | 49.350 | 2.59 | 64/186 |
| Control 2 | 181.26 | 45.19 | 106.40 | 9.94 | 7,684 | 48.910 | 2.62 | 64/186 |
| Optimized 2 | 123.93 | 66.10 | 54.62 | 10.04 | 7,678 | 43.241 | 2.96 | 65/183 |

Mean elapsed time fell 32.5% for prefill and 11.7% for decode. The
optimized shared projection can finish inside the expert timer. Attention
wall times in order were 51.53, 54.50, 54.85 and 53.46 s. Verification
reused 17,519 of 61,545 route lookups. Acceptance changed slightly, so
the full decode delta includes a different number of verification calls.
SSD time alone did not improve.

The first two five-second samples cover loading. Subsequent mean SM
clocks were 1,905, 2,062, 2,047 and 1,882 MHz. Maximum sampled GPU
memory across processes was 84,766 MiB. An earlier standalone control
took 235.18 s and 56.839 s with the same text. Its extra wall time is
unexplained. Use the paired comparisons for this host.

All four runs returned `72519`, reused 8,191 rows on resend and 8,194
on continuation, and emitted identical 128-token text. FP32 scores and
some expert choices changed. On the fixed 34-token continuation, changing
prefill and decode widths gave frontier KL 1.24e-12, mean KL 6.52e-13
and mean NLL change −1.55e-7. The combined paths gave 5.30e-13,
6.98e-13 and −1.85e-7 respectively. Both comparisons kept all top-1
choices. The numerical check covers one fixture. The reasoning errors
described below remain separate.

### Individual effects on a reused prefix

Two fresh processes ran `perf::warm_tail` with one upload stage. Each
reused 8,173 tokens, appended 286 and generated 32. After a warm-up,
all arms incurred 3,585 prefill misses. The prefix remained reusable
even when the routed weights no longer fit in cache. The controls at
both ends of each sequence had all five compute changes enabled.

| Change disabled | Forward prefill s | Reverse prefill s | Forward decode s | Reverse decode s |
| --- | ---: | ---: | ---: | ---: |
| None, start | 11.93 | 11.73 | 8.263 | 8.025 |
| Small-group packed dots | 17.83 | 17.91 | 8.257 | 8.377 |
| GPU-resident intermediates | 16.42 | 16.05 | 8.738 | 8.494 |
| Batched verification | 11.61 | 11.64 | 8.793 | 8.701 |
| Parallel softmax | 12.04 | 11.69 | 8.268 | 8.028 |
| Activation transforms | 12.63 | 12.26 | 8.210 | 8.021 |
| None, end | 11.93 | 11.78 | 8.194 | 8.148 |

Every arm matched all 32 generated tokens and accepted 20/31 drafts.
Frontier KL versus warm-up was at most 4.68e-8. Splitting the same
prefill after 128 rows gave 4.69e-8. The small-group and resident
changes had the largest prefill effects. Batched verification improved
decode in both orders. Parallel softmax had a mixed effect on this
shorter prefill.

### Earlier softmax and staging trials

* With the other five changes enabled, 8K prefill took 124.20, 123.18,
  122.61 and 121.37 s with parallel softmax on, off, off and on. Attention
  took 53.89, 54.16, 53.72 and 52.45 s respectively. The first run used
  the test binary, the last three the release CLI. Keep serial softmax
  by default given the mixed wall times and reduction order change.
* With all five compute paths enabled, the two single-stage runs took
  125.72 and 121.96 s for cold prefill. The surrounding double-stage
  runs took 123.93 and 124.20 s. The host staging timer through retrieval
  fell from about 42 to 23 s, but most of that time overlaps GPU work.
  STC 1.5 still uses one stage by default.
* The 124.20 s run also took 49.769 s for the identical 128-token
  answer, versus 43.241–43.512 s in the original optimized pair.
  Sampled clocks were lower during decode. The full difference remains
  unexplained. The combined experiment is separate from stock dispatch.

## 1214 correctness and CUDA checks on N1X

The earlier measurements below used the wrong attention layout on
layers 37–39 and are historical. The installed 1214 config specifies
ratios 0 for layers 0–1, 2 for 2–19, 1 for 20–39 and 0 for DSpark
40–42. Selector 36 continues to serve the last three target layers,
including the layers used for DSpark taps. Validate every ratio, the
window and the four KV sources at load.

On the 37-token route question, a temporary per-layer trace compared the
Rust host against the [single-token Python probe](../../../tests/stc_1214/probe.py)
with the original CUDA library. The last prompt row's relative L2 difference
jumped from 3.38e-6 after layer 36 to 0.305 after 37. Restoring the three
layers' compressed KV, selection and rotary settings moved the logit gap
between `18` and `25` from 0.43164 to 1.83204 (Python 1.83206).
The scheduling gap moved from 0.35629 to 0.23050 (Python 0.23050).
These checks align the implementation with the checkpoint. The model
still chose the wrong direct answers, `18` and `12`. Plain greedy decode
and DSpark depth three agreed on all four short answer sequences.

With explicit calculation steps and enough output budget, the same
weights returned `25` and `93`. The original ledger question took 95
tokens to finish. With job durations and prerequisites separated, the
model gave finish times 6, 8, 11 and 14, then the requested bare `14`.
These are different prompts. The server does not rewrite questions.

### CUDA expert decoding

The 57-byte rANS table has symbols 0–19. Signed odd levels fit in one
byte. Write four at a time into the first quarter of each output row,
then apply its FP16 scale in FP32 before the existing inverse transform.
The 95-byte path stores four floats. Fused decode loads four activations
at once and preserves the original FMA order. No conversion or extra
persistent allocation is required.

On N1X with CUDA 13.5 and Boost wall power, four alternating isolated
trials using repeated layer 0 W1 blocks gave 1.24–1.28 ms for the original
46,080-block unpack, 0.83–0.86 ms for vector stores and 0.73–0.76 ms for
signed bytes. Six-expert fused decode took 2.44–2.59 vs 2.06–2.20 ms.
The isolated FP32 outputs matched. The live parity test also checks
1,025 real blocks at each rate against the scalar Rust decoder.

The same release host with the corrected ratios ran the 8,192-token
`long` fixture twice in fresh processes. Only the CUDA DLL changed
(original from `45cdc177`, then updated). Both used 48 GiB of expert
cache, DSpark depth three and automatic clocks. All seven target score
hashes, greedy outputs, accepted counts and prefix hits matched.

| N1X, 1214 STC-1.5 | Original CUDA | Updated CUDA |
| --- | ---: | ---: |
| Initial prefill, s | 275.19 | 184.79 |
| Initial prefill, tokens/s | 29.77 | 44.33 |
| Routed experts, s | 149.85 | 107.73 |
| Expert misses | 7,684 | 7,684 |
| Direct reads, s | 9.86 | 9.73 |
| Resend prefill, s | 0.30 | 0.28 |
| Follow-up prefill, s | 3.96 | 3.17 |
| Total decode across three replies, s | 3.485 | 3.017 |

One corrected pair. Expert timing accounts for about 42 of the 90 s
wall difference. Other variation remains unresolved. Before the layout
fix the same CUDA change also improved a reverse-order 4,717-token run
(173.30 to 144.77 s prefill and 11.128 to 10.784 s for 29-token decode).
That run cannot establish corrected-model rates.

### Replaying layers on 1214

[Diagnostic tests](replay.rs) reproduce the [1017 trial](../../../docs/evidence/experiments/n1x-layer-loop-2026-11-30.md)
on layers 15–18. Two visits share weights and layer 14's selection,
keep separate raw KV, and rewind rejected rows together. Hidden LoopCD
adds 0.15 times the difference between visits to the second output
before the next layer. The second pre-mix carries forward. This code
compiles only in tests. The stock server has no replay switch.

At effort 90, [paired sampling](../../../docs/evidence/experiments/n1x-1214-sampling.md#experimental-loopcd)
passed all six cases at both top-p settings with enough output budget,
with and without replay. The replay test also disables multi-tile prefill.
It took 195.62 s on the 9,231-token Rust prompt versus 152.60 s stock.

On the corrected 8K fixture, two visits with guidance passed retrieval,
resend and follow-up. Prefill took 208.59 s vs 184.79 s stock. Short
decodes totaled 3.256 vs 3.017 s. This single comparison used a test
binary for replay and a release binary with profiling for stock.

The 12-token screen checks reuse and reports answers. A test pass does
not imply correct arithmetic. All three modes (stock, two visits, two
visits with guidance) answered `17+25` correctly and the toll question
incorrectly. All three hit the ledger cap. On scheduling stock returned
`12`, while both replay arms hit the cap.

The single-prefill sweep retains each block's incoming selection and
reuses the initial prefix. It tests later blocks first so earlier
compressors can overwrite their banks on subsequent trials. Each trial
starts at position zero. A range crossing a source, such as 19–22,
would need separate compressed history for a second visit during decode.

| Four-layer interval | First choice for 17+25 | Toll gap to 25 | Scheduling first choice |
| --- | --- | ---: | --- |
| Stock | 42 | 1.832 | 12 |
| 9–12 | 42 | 0.701 | 17 |
| 15–18 | 42 | 2.724 | Let |
| 19–22 | 42 | 2.021 | Let |
| 24–27 | 17 | 2.042 | 11 |
| 32–35 | 42 | 1.676 | 17 |

The table uses strength 0.15. Every interval favored `18` on tolls,
also at strength zero. A smaller logit gap indicates a closer second
choice only if the expected token ranked second. First-token results
cannot grade explanations or establish an optimal range.

Run live tests serially after stopping other GPU jobs. The score trace
uses test-only memory and writes no logits to disk.

```powershell
$env:STC_ROOT = "$HOME/models/OhRats/DeepSeek-V4.1-Flash-1214-STCQuant"
$env:Path = "$PWD/target/stc-test;$env:CUDA_PATH/bin/arm64;$env:Path"
cargo test --locked --release --manifest-path native/windows/stc/Cargo.toml --target-dir target/stc-build -- --ignored --test-threads=1 --nocapture
```

## Native checks on RTX Spark N1X, 2026-12-15

On Windows ARM64 with CUDA 13.5, the native three-stage drafter and
48 GiB packed cache, the four greedy cases produced the expected answers.
The standalone 8,192-token retrieval prefill took 496.68 s, including
20.49 s in direct expert reads. It returned `72519` and EOS.

The live server passed [short HTTP checks](../../../tests/stc_1214/live.ps1)
for greedy replies, reuse, continuation, SSE, a sampled response and
context admission. After those checks, the same process handled the
[long fixture](../../../tests/stc_1214/live_long.ps1). Run it with
`pwsh -NoProfile -File tests/stc_1214/live_long.ps1` on the default 1214
server. Each request asks for a number near the beginning of a synthetic
ledger. The last turn appends the previous answer and a new question.

| Request | Input | Cached | Prefill s | Direct read s in prefill | HTTP wall s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initial | 8,192 | 2 | 408.03 | 21.86 | 410.15 |
| Resend | 8,192 | 8,191 | 0.64 | 0 | 1.72 |
| Follow-up | 8,209 | 8,194 | 4.44 | 0.83 | 5.86 |

All three returned `72519` in two content tokens. DSpark accepted one
of two proposals in each. CUDA reported 22.67 GiB free at the end.
The two initial runs used different cache histories and automatic clocks
with other foreground work. Their timing spread is unresolved. They
establish functional coverage only. Quality on varied long conversations,
the full 16K limit and a speed benefit from drafting remain unqualified.

### Long prompt and decode changes on N1X

This path uses the existing 1214 STC-1.5 shards, 48 GiB LRU, FP32
activations and DSpark depth three. The reference is `66afe0ae` with the
same timers and fixtures. Runs used fresh processes and automatic clocks
on RTX Spark N1X, Windows ARM64, CUDA 13.5. Times exclude load.

* [Prompt skip](model.rs) follows [Basalt's dependency bound](https://github.com/jesdga95/basalt/blob/main/docs/precision/deepseek41.md#prompt-skip).
  Only layers 2, 8, 14 and 20 publish compressed KV. An old chunk runs
  layers 0–19 and layer 20's compressor. Each remaining local layer can
  propagate a dependency back 127 positions. Keep more than
  `20 × 127 + 128 = 2,668` tokens for those layers and the DSpark
  window. The strict inequality keeps the last prompt token pending on
  resend. Earlier edits rebuild from zero. Set `DS4_STC_PROMPT_SKIP=0`
  before launch to evaluate all rows.
* [Device storage](device.rs) reserves 109 MiB for four FP32 banks including
  raw window scratch. Each source appends only newly completed rows.
  [Rewinds](layer.rs) limit the visible frontier and keep the even half
  of an unfinished pair. No kernel or precision change. At 8,192 tokens
  this avoids recopying 416 MiB of compressed KV and 26 MiB of index keys
  per target pass, calculated from the consumer counts.
* Set `DS4_STC_PROFILE=1` for per-chunk and decode timings, target logit
  hashes and counts of expert groups with 1, 2, 3–4, 5–8, 9–16, 17–32 or
  more rows. Expert time includes staging. Decoder time covers target
  layers 20–39 and overlaps both attention and expert time.

| 8,192-token fixture | Reference | Updated |
| --- | ---: | ---: |
| Initial prefill (s) | 445.81 | 305.41 |
| Initial prefill (tokens/s) | 18.38 | 26.82 |
| Attention (s) | 127.59 | 86.83 |
| Routed experts (s) | 266.57 | 181.24 |
| Expert misses | 9,794 | 7,697 |
| Direct read (s) | 26.80 | 20.78 |
| Resend prefill (s) | 0.75 | 0.55 |
| Follow-up prefill (s) | 6.06 | 5.47 |
| Follow-up decode (s) | 3.483 | 2.673 |
| Total decode across three answers (s) | 6.356 | 5.187 |
| CUDA free at end (GiB) | 22.67 | 22.56 |

Both runs returned `72519` on initial retrieval and resend, then
`72519 72519 72519` on the follow-up. They reused 8,191 and 8,194
tokens and accepted 1/2, 1/2 and 6/6 proposals. The follow-up appended
20 input tokens. These short decodes include verification and EOS.

The route schedule submits resident experts first and adds their weighted
outputs in submission order. Skipping rows changes LRU contents and can
therefore move FP32 sums. To estimate this effect, a second run of the old
build changed only the cache to 36 GiB. The old 48 GiB run was the reference.
A temporary collector compared FP32 vocabulary logits on 14 aligned rows,
including the last prompt token, resend, follow-up and verification rows.
The repeated verification at the same positions was counted once.
All 14 top choices matched. Mean KL from the reference was 1.3121e-5
with the optimization and 1.3122e-5 with the cache change. Initial prompt
KL was 6.6343e-5 and 6.6345e-5 respectively. This measures numerical drift
for the fixture, not general model quality.

A second prompt reversed the build order. It contained 4,717 tokens,
leaving 2,669 tokens after two omitted decoder chunks. A collection
policy and record 72519 preceded 261 unrelated parcel records. The user
requested two sentences about collection. Both builds gave the same
29-token answer with Linden depot, closing time 17:30 and photo ID.
Both accepted 17 of 36 proposals. All 49 target top choices matched,
including verification rows. Mean KL was 9.98e-6.

| 4,717-token boundary case | Reference | Updated |
| --- | ---: | ---: |
| Prefill (s) | 312.13 | 266.52 |
| Decode (s) | 21.070 | 18.615 |
| Attention during decode (s) | 6.675 | 3.798 |
| Expert misses in prefill | 14,547 | 10,252 |

These are single pairs on two different prompts. Both changes were
timed together. Each prompt used the same settings across builds.
This is evidence for the two workloads, with no repeated timing range
or general accuracy estimate.

## Independent short-context diagnostic

The [Python probe](../../../tests/stc_1214/probe.py) is an optional
greedy arithmetic cross-check without speculative decoding. At 128
positions or fewer it needs no index pruning. Its measurements below
apply to that probe only.

Use ARM64 Rust, Visual Studio with ARM64 C++ tools, CUDA 13.5, ARM64 Python
with NumPy, and an idle RTX Spark N1X. Point `STC_ROOT` at the
[OhRats model](https://huggingface.co/OhRats/DeepSeek-V4.1-Flash-1214-STCQuant)
with shards 1–46 under `stc-1.5`, 47–48 under `stc2-2.19`, and the
[1214 base](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)
config, tokenizer and chat template under `base`. The test reads these files
in place. No conversion, PyTorch or second model copy.

```powershell
$env:STC_ROOT = "$HOME/models/OhRats/DeepSeek-V4.1-Flash-1214-STCQuant"
pwsh -NoProfile -File native/windows/stc/build.ps1
uv pip install --python (Get-Command python).Source --target target/stc-test/deps --only-binary :all: tokenizers==0.23.3 jinja2==3.1.6
$env:PYTHONPATH = "$PWD/target/stc-test/deps"
$env:OPENBLAS_NUM_THREADS = "1"
python tests/stc_1214/weights.py
python -u tests/stc_1214/probe.py --repeat 2
python -u tests/stc_1214/probe.py --routes target/stc-test/routes.npy
python tests/stc_1214/replay.py target/stc-test/routes.npy
python tests/stc_1214/replay.py target/stc-test/routes.npy --estimate-stc2
```

Run one test at a time. The probe checks for 2 GiB host and 4 GiB CUDA
headroom periodically. These checks cannot reserve memory against other
processes. The cache grows on demand up to `--cache-gib` (1–36).

## Placement and numerical checks

* Keep dense projections, shared experts, routing and output weights resident.
  Dense 95-byte rANS slots expand once. Read token embeddings on demand.
* The 50.36 GiB Engram tables stay mapped. Two layers each select 24 rows,
  totaling 3,360 logical bytes per token before filesystem page rounding.
* The routed experts alone occupy 116.68 GiB. A miss reads three 57-byte
  slot arrays and their FP16 scales in two spans, 8,156,160 payload bytes.
  Rust issues up to twelve aligned overlapped reads into one pinned stage.
  CUDA reuses a transformed activation across six experts and combines
  entropy decoding with dot products. The cache holds packed weights.
* Shards 44–46 contain the three DSpark layers (3.49 GB on disk).
  The test skips them. Their 1214 configuration taps layers 37, 38 and 39.

[STCQuant d9540ab](https://github.com/OhRats-Technologies/stcquant/tree/d9540abddae17736971b36685ff13ce941e14b71)
provided the independent reference. Use CUDA seed 42, D=256, rates 1.45
and 2.5 for the first 1,024 blocks of layer 0 expert 0 W1 and attention
WQ-A. The Rust FP32 hashes matched the publisher's inverse-transformed
outputs. CUDA matched Rust within tolerance. The first 128 layer 1 Engram
rows (D=128) differed by at most 7.16e-7 in the separate reference check.
The checked-in test retains eight Engram samples and forces partial eviction.
One six-expert fused layer had relative RMS error 6.19e-7 and maximum
absolute error 1.97e-6 versus expanded matvecs. These checks do not measure
quantization loss against the uncompressed model.

## N1X observations, 2026-12-15

With mapped expert reads, Windows fell to 1.65 GiB available and the
2 GiB guard stopped the run despite 60.41 GiB CUDA free. Direct reads
avoided retaining those pages. The three short non-thinking prompts yielded
`4`, `Paris is the capital of France.` and `42` with identical tokens and EOS
on repeat. No KV carried between prompts. Three fresh-process pairs on
the Samsung 990 PRO 4 TB, 33 input and decode positions per pass, exclude load.

| Expert cache | Wall seconds | Fetch and stage seconds | Misses |
| --- | --- | --- | --- |
| Empty | 24.379 / 23.177 / 22.615 | 8.767 / 8.509 / 8.411 | 2,236 |
| Exact repeat | 14.722 / 12.233 / 13.372 | 0.034 / 0.029 / 0.021 | 0 |

The last empty pass read 18.237 GB of expert payload in 5.841 s inside
the Rust calls. That is 3.12 GB/s during reads and 0.81 GB/s across the pass.
Staging includes lookup, allocation, transfer and synchronization. Rates
exclude alignment padding and unrelated disk activity. Absolute timings
varied with automatic clocks and foreground work. Repetition measures
reuse on this trace only.

### Expert reuse on the four-prompt trace

The additional 95-token median question returned `42` and EOS. Across all
four prompts (129 positions), 36 GiB LRU served 24,832 of 30,960 routes.
The 6,128 misses read 49.981 GB. Direct read calls took 17.480 s within
26.475 s of staging and 98.759 s total. CUDA still reported 37.60 GiB free
at the end. The model starts with an empty cache.

[Replay](../../../tests/stc_1214/replay.py) preserves six simultaneous
selections per layer. It reproduced the live miss count. A protected
segment retains experts used at least twice until demotion. The oracle
evicts the expert with most distant next use and requires future knowledge.

| Simulated GiB | LRU misses | 75% protected | Oracle |
| --- | ---: | ---: | ---: |
| 16 | 8,203 | 9,036 | 6,063 |
| 24 | 6,928 | 7,025 | 5,881 |
| 36 | 6,128 | 6,042 | 5,881 |
| 40 | 5,959 | 5,950 | 5,881 |
| 48 | 5,881 | 5,881 | 5,881 |

The 5,881 distinct experts occupy 44.67 GiB. At most 247 rereads (2.015 GB)
could be avoided at 36 GiB. Protecting reused experts saved 86 reads there
but regressed at smaller budgets. Keep LRU pending longer sessions. Estimates
cover payload only. Neither speed nor a production cache size follows from
these short traces.

### Fixed-width 2.19 estimate

The [STC2 layout](https://huggingface.co/OhRats/DeepSeek-V4.1-Flash-1214-STCQuant/tree/main/stc2-2.19)
uses 35 bytes per 128 weights. The first layer's shard header puts
magnitudes, scales and states in three different regions. One expert
costs 9,676,800 payload bytes (+18.64%). A 48 GiB LRU holds 5,326
experts compared with 6,319 for STC-1.5. Holding the 129-position
trace fixed gives 5,948 versus 5,881 misses, 57.558 versus 47.966 GB.
At 2.859 GB/s the difference is 3.35 s of reads. This excludes alignment,
the third read, routing changes and the different decoder. The two builds
share the Engram tables. See the [subsequent full-model runs](#stc2-versus-stc-15-on-n1x)
for measured traffic on a longer prompt.
