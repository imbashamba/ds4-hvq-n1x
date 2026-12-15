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
  more tokens, up to 1,024 per chunk. One scratch matrix is reused for
  all projections. A pending matmul can overlap the next group's direct
  read. Narrow appends run fused packed dot products.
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
