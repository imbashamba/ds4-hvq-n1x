# DeepSeek V4.1 Flash 1214 STC on Windows ARM64

Experimental N1X profile based on `0a88925b`. Rust owns the text graph,
tokenization, cache, generation and localhost HTTP. CUDA 13.5 runs the
matrix operations, rANS decoder, routed experts, sparse attention and
index scoring. No Python process, conversion or additional drafter download
is required for inference.

## Native launcher

Use ARM64 Rust, Visual Studio with ARM64 C++ tools and CUDA 13.5. Keep
the [OhRats checkpoint](https://huggingface.co/OhRats/DeepSeek-V4.1-Flash-1214-STCQuant)
under `$HOME/models/OhRats/DeepSeek-V4.1-Flash-1214-STCQuant`, or pass
`-Model` with that directory. The expected layout is shards 1–46 under
`stc-1.5`, shards 47–48 under `stc2-2.19`, and the official 1214
`config.json`, `tokenizer.json` and `chat_template.jinja` under `base`.
Run only one model at a time.

```powershell
.\ds4-n1x.ps1 build -Profile ds41f-1214
.\ds4-n1x.ps1 test -Profile ds41f-1214
.\ds4-n1x.ps1 run -Profile ds41f-1214 -Prompt 'Capital of France?'
.\ds4-n1x.ps1 start -Profile ds41f-1214 -MtpMode on -MtpDraft 3
.\ds4-n1x.ps1 status -Profile ds41f-1214
pwsh -NoProfile -File tests/stc_1214/live.ps1
.\ds4-n1x.ps1 stop -Profile ds41f-1214
```

The wire model ID is `DeepSeek-V4.1-Flash-1214-STC-1.5`.
Use `http://127.0.0.1:8081/v1` as the OpenAI base URL. The host offers
`GET /health`, `GET /v1/models` and `POST /v1/chat/completions`.
Requests run serially. Chat accepts plain system, user and assistant turns
ending with a user message. Streaming uses SSE. The server defaults to
temperature 1, top-p 0.95 and 64 generated tokens. Pass `temperature: 0`
for greedy decoding. One-shot CLI and answer tests are greedy.

The native test path supports non-thinking text, a single live prefix and
up to 16,384 positions including output. At this bound all compressed
candidate blocks fit the 2,048 × 8 shortlist. Indexers retain up to 512
compressed rows, and each layer also reads its causal 128-token window.
It uses FP32 activations, index scoring and KV. It does not implement the
publisher's simulated low-precision activations, vision, tool calls, disk KV,
parallel banks or the full production serving contract. `ds41f` and
`ds41f-1017` both select the existing 1017 GGUF profile.

## Execution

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
  its compressor rows. No confidence threshold or external sidecar is used.
* [Checks](checks.rs) cover pair boundaries, rotary positions, sampling
  and prefix acceptance. After building, run the following from the repo root.

```powershell
$env:Path = "$PWD/target/stc-test;$env:CUDA_PATH/bin/arm64;$env:Path"
cargo test --release --locked --manifest-path native/windows/stc/Cargo.toml --target-dir target/stc-build
# Run after stopping any model server.
$dir = "$HOME/models/OhRats/DeepSeek-V4.1-Flash-1214-STCQuant"
.\target\stc-test\ds4-stc.exe long $dir 3 16384 10
```

## STC performance probes

### Retained defaults on N1X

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

Set controls before launching a new process. Use `0` for all six to
reproduce the previous paths. For the combined experiment use `16`
for the small-group threshold and `1` for the other five. Unset the
variables to restore normal dispatch.

| Control | Default | Effect |
| --- | ---: | --- |
| `DS4_STC_SMALL` | 16 | Maximum rows per expert for tiled packed dots during grouped prefill, adjustable from 0 through 24 |
| `DS4_STC_RESIDENT` | 1 | Keep projection intermediates, expert gathering and the weighted sum on the GPU |
| `DS4_STC_VERIFY` | 1 | Batch one to six routed rows and reuse duplicate lookups |
| `DS4_STC_PARALLEL` | 0 | Opt in to reducing the attention softmax across warps |
| `DS4_STC_FORWARD` | 1 | Move Hadamard transforms to activations in the expanded expert path |
| `DS4_STC_OVERLAP` | 0 | Opt in to two alternating event-protected upload stages |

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
  host RAM. Each stage's event follows its last upload on the default
  stream. The CPU may read into the other stage while GPU work is pending.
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

### Two opt-in paths

* With the other five changes enabled, 8K prefill took 124.20, 123.18,
  122.61 and 121.37 s with parallel softmax on, off, off and on. Attention
  took 53.89, 54.16, 53.72 and 52.45 s respectively. The first run used
  the test binary, the last three the release CLI. Keep serial softmax
  by default given the mixed wall times and reduction order change.
* With all five compute paths enabled, the two single-stage runs took
  125.72 and 121.96 s for cold prefill. The surrounding double-stage
  runs took 123.93 and 124.20 s. The host staging timer through retrieval
  fell from about 42 to 23 s, but most of that time overlaps GPU work.
  Save the extra pinned stage by default.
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
share the Engram tables. No STC2 model run was performed.
