# DwarfStar / ds4-dfm-rs

**DwarfStar** (`ds4`) runs a deliberately limited set of large open-weight
models on local machines. Model loading, chat templates, tool calls, KV reuse
and the HTTP server are built and tested together.

`ds4-dfm-rs` is the independent Rust-host continuation of
[`Baekpica/ds4`](https://github.com/Baekpica/ds4). Rust owns the host and serving
policy; the optimized C/CUDA/Metal backend remains native. The release reference
is the 128 GB NVIDIA DGX Spark / GB10. Support is specific to the
[listed model artifacts](#supported-model-families) and their recorded gates.

[Quick start](#quick-start) · [Models](#supported-model-families) ·
[API](#http-compatibility) · [Documentation](docs/README.md)

## What you can do

<a id="so-what-can-i-do-with-this-software"></a>

- Serve OpenAI Chat, Completions and Responses, or Anthropic Messages.
- Connect agents and tool frameworks over those APIs; the server frames tool
  calls and never executes them.
- Use official [chat templates](docs/serving/chat-templates.md), tool history and REPL turns.
- Keep conversations through persistent banks, prefix reuse and disk checkpoints
  where the model's state contract supports them.
- Use family-specific MTP, drafters and media input within their verified limits.
- Profile prefill and decode with [ds4-perf](docs/playbooks/profiling.md).

Experimental [MiniMax-H3](docs/models/minimax-h3/README.md) video/audio generation
uses a separate CUDA CLI and local video API with BF16 safetensors. Its
workload limits and validation are separate from the LLM serving contracts.

## Performance and release evidence

The native paths are tuned for prefill and decode on the reference hardware.
These are recorded examples in **tokens/second**, with different workloads;
the row links explain the artifact, hardware and measurement. Models without
documented whole-model results are omitted.

| Model / artifact | Prefill | Decode | Workload / evidence |
|---|---:|---:|---|
| Qwen3.8 Flash Next Q5, FP8 PLE | 1,323.1 | 28.93 | [2K–64K sweep, MTP 2](docs/benchmarks/performance.md#qwen) |
| Tencent Hy4-flash MXQ | 1,170.10 | 20.97 | [2K–64K incremental, MQ-Q5-Q8, Q8_0 DFly2 depth 2](docs/benchmarks/performance.md#hy4-flash-mxq) |
| Baidu ERNIE 5.5 Flash Preview hVQ | 1,173.73 | 19.92 | [2K–64K incremental, plain target, six frontiers](docs/benchmarks/performance.md#ernie-55-flash-preview-hvq) |
| Qwen3.8 Uncensored Q5, FP8 PLE | 1,310.8 | 28.96 | [2K–64K sweep, MTP 2](docs/benchmarks/performance.md#qwen-uncensored) |
| Solar Open2 250B MXQ-v1 | 1,095.61 | 17.43 | [8K + 64, plain](docs/benchmarks/performance.md#solar) |
| Motif-3 MQ87-88 | 627.19 | 15.06 | [8K + 64, historical C](docs/benchmarks/performance.md#motif) |
| dots3-note MQ87 | 604.3 | 16.78 | [8K + 64, plain](docs/benchmarks/performance.md#dots3) |
| K2-Horizon MQ87 | 641.94–644.78 | 13.07–13.34 | [8K + 64, two samples](docs/benchmarks/performance.md#k2) |
| K2-Horizon hVQ (13-bit GVQ1 + Q8_0) | 711.9 | 13.96 | [2K–64K sweep, plain; 8K + 64: 1,060.8–1,064.6 / 15.40–15.72](docs/benchmarks/performance.md#k2-horizon-hvq) |
| Gemma-4 26B A4B hVQ (13-bit GVQ1) | 1,223.36 | 25.69 | [2K–64K sweep, plain; RTX 4070 SUPER full prompt: 2,635.6 / 42.6](docs/benchmarks/performance.md#gemma-4-26b-a4b-hvq) |
| Inkling Small MQ85GB | 452.58 | 13.07 | [8K + 64, plain](docs/benchmarks/performance.md#inkling) |
| Step 3.7 Flash MQ83 | 1,194.64 | 22.77 | [2K + 64, MTP 3](docs/benchmarks/performance.md#step) |
| Ling-3.0-flash-VL MQ-Q5 | 1,889 | 24.65 | [8K + 64, plain](docs/benchmarks/performance.md#ling) |
| MiMo-V2.6-Flash-RL mixed quant | 1,217.76 | 24.44 | [8K + 128, plain](docs/benchmarks/performance.md#mimo) |
| MiMo-V2.6-Flash-MOPD mixed quant | 1,206.29 | 24.18 | [8K + 128, plain](docs/benchmarks/performance.md#mimo-mopd) |
| GLM-5.3 Flash Uncensored mixed quant | 137.31 | 14.70 | [8K + 64, raw owner, SSD/MTP off](docs/models/glm53-uncensored.md#measured-performance) |
| GLM-5.3 Flash VQ R13+8 + Q4_K | 1,101.3 | 30.93 | [2K–64K sweep, MTP 2](docs/benchmarks/performance.md#glm-53-flash-vq) |
| Sage-S2.1-Flash hVQ | 1,230.3 | 32.51 | [2K–64K incremental sweep, gated MTP 3](docs/benchmarks/performance.md#sage-s21-flash-hvq) |
| Ling-3.1-flash VQ v2 + Q4_K/FP8 | 774.1 | 17.70 | [2K–64K sweep, plain; MTP 2 to 32K: 23.58](docs/benchmarks/performance.md#ling-31-flash-vq) |
| Ling-3.2-flash VQ (12-bit hVQ + Q4_K) | 1,081.7 | 24.66 | [2K–64K sweep, MTP 2, plain 1,089.4 / 19.06](docs/benchmarks/performance.md#ling-32-flash-vq) |
| Beam-1.0 VQ (12/13-bit GVQ1 + Q4_K) | 830.4 | 15.86 | [2K–64K sweep, plain; DFlash2 on chat: 30.9](docs/benchmarks/performance.md#beam-10-vq) |
| MiniMax-M3.1 Flash VQ (13-bit GVQ1 + R8 + Q4_K) | 1,011.0 | 22.10 | [2K–64K sweep, DSpark 3 gated, 512K session](docs/benchmarks/performance.md#minimax-m31-flash-vq) |
| A.X-K2 VQ (9/10-bit GVQ1 + Q4_K/Q8_0) | 387.4 | 15.25 | [2K–64K sweep, plain](docs/benchmarks/performance.md#ax-k2-vq) |
| MiMo-V2.6-Flash VQ (13-bit GVQ1 + R8 + Q8_0) | 1,294.9 | 23.96 | [2K–64K sweep, plain; MTP 2: 26.35](docs/benchmarks/performance.md#mimo-v26-flash-vq) |
| Inkling-2-Small VQ (12-bit hVQ + Q4_K) | 1,428.9 | 31.53 | [2K–64K sweep, plain](docs/benchmarks/performance.md#inkling-2-small-vq) |
| Naive-N0.5-Flash MQ87 | 518.85 | 18.85 | [8K + 32, plain](docs/benchmarks/performance.md#naive) |
| IQuest-Q1 mixed quant | 132.72 | 6.77 | [8K + 32, cold KV, plain](docs/benchmarks/2026-10-01-iquest-q1-optimization-gb10.md) |
| DeepSeek V4.1 Flash VQ + code GR | 1,039.65 | 38.17 | [2K–64K full-prefill sweep, MTP auto](docs/benchmarks/performance.md#deepseek-v41) |
| DeepSeek V4.1 Flash 1214 hVQ, N1X Windows ARM64 | 675.70 | 19.51 | [2K–64K full prefill, MTP auto, one pass vs. GB10](docs/benchmarks/ds41-hvq-n1x-1214-2026-12-16/README.md) |
| Prism Bonsai 2 27B PQ2_0 | 1,023.3 | 17.50–18.00 | [2,140 + 64, RTX 4070 SUPER](docs/benchmarks/performance.md#bonsai) |

![Qwen3.8 Flash Next Q5 paired BF16 and FP8 PLE throughput](docs/benchmarks/qwen38/qwen38-ple-fp8-base.png)

*Qwen on one DGX Spark. [Results, conditions and raw evidence](docs/benchmarks/performance.md#qwen).*

![DeepSeek V4.1 Flash prefill and decode on one DGX Spark](docs/benchmarks/ds41-spark-64k-2026-10-13/throughput.png)

*DeepSeek-v4.1-Flash on one DGX Spark. [Results, conditions and raw evidence](docs/benchmarks/performance.md#deepseek-v41).*
*DeepSeek V4.1 Flash ported to ds4-dfm-rs by [JLFN](https://github.com/JLFN) ([#80](https://github.com/Baekpica/ds4-dfm-rs/pull/80)), using [YoungAi's VQ model artifacts](https://huggingface.co/wenzhouwu/YoungAi-DeepSeek-V4.1-Flash).*

![GLM-5.3 Flash VQ prefill and decode on one DGX Spark](docs/benchmarks/glm53-vq-spark-64k-19-layers-2026-10-19/throughput.png)

*GLM-5.3-Flash VQ on one DGX Spark. [Results, conditions and raw evidence](docs/benchmarks/performance.md#glm-53-flash-vq).*

The [performance guide](docs/benchmarks/performance.md) collects these references and the
other published curves. The [release ledgers](docs/README.md#release-ledgers)
record qualification separately from throughput.

## Quick start

### Native Windows ARM64 build on N1X (n1x branch)

Install the native ARM64 Rust toolchain, Visual Studio ARM64 C++ tools with LLVM,
CMake and vcpkg, and the ARM64 CUDA toolkit. From PowerShell in the fork, run this command.

```powershell
.\native\windows\build.ps1 -Smoke
```

The release hosts are `target/n1x/ds4.exe`, `ds4-server.exe` and `ds4-bench.exe`.
The smoke test checks shard mappings and the DeepSeek V4.1 CUDA row kernels.
For a DeepSeek-V4.1-Flash-1017 Unsloth GGUF, keep all six shards together and
pass the first shard to the CLI. The build fetches a pinned llama.cpp graph backend
and places its native DLLs alongside the executable. The Rust CLI renders the
artifact's chat template, tokenizes the prompt and samples the logits. CUDA runs
the graph with a routed-expert cache budget of half the free device memory after
loading the dense weights. The experts stay backed by the shards and the Engram
table reads rows on demand. Windows can reclaim cold expert pages from the
bounded process working set.

```powershell
$modelDir = Join-Path $HOME 'models/deepseek-ai/DeepSeek-V4.1-Flash-1017/unsloth/UD-IQ2_XXS'
$model = (Get-ChildItem -LiteralPath $modelDir -Filter '*-00001-of-*.gguf').FullName
.\target\n1x\ds4.exe -m $model --cuda --ctx 512 --nothink --temp 0 -p 'What is two plus two? Reply with just the digit.' -n 8
```

The experimental [1214 STC profiles](native/windows/stc/README.md) read
OhRats STC2 2.19 (`ds41f` or `ds41f-1214-2.19`) and STC-1.5
(`ds41f-1214`) directly. Both default to one text sequence with 262,144
positions and three embedded DSpark proposals. Replies can use the
remaining context unless the client or launcher sets a limit. Both support
[OpenAI function calls](native/windows/stc/README.md#function-calls).
Use the 1017 profile for multiple slots. Compare
[one and three clients on the same Rust source](docs/evidence/experiments/n1x-1017-vs-1214.md).
See the
[N1X measurements and per-profile defaults](native/windows/stc/README.md#n1x-cuda-changes-for-both-1214-profiles).

```powershell
.\ds4-n1x.ps1 build -Profile ds41f
.\ds4-n1x.ps1 start -Profile ds41f
.\ds4-n1x.ps1 status -Profile ds41f
.\ds4-n1x.ps1 stop -Profile ds41f
.\ds4-n1x.ps1 bench -Profile ds41f
```

Plain `status` and `stop` detect the active N1X server from this checkout.
Pass `-Profile` to target a specific server. To change the startup default,
stop the server first, then verify the new effort in `status`.

```powershell
.\ds4-n1x.ps1 stop
.\ds4-n1x.ps1 start -Profile ds41f -ReasoningEffort 90
.\ds4-n1x.ps1 status
```

Both 1214 STC profiles default to High reasoning (75). Change effort per
request with an OpenCode variant or the API's `reasoning_effort`.
Omit the variant to use the server default. See the
[1214 reasoning controls](native/windows/stc/README.md#reasoning-controls).

```powershell
$model = 'ds4-drm-rs/DeepSeek-V4.1-Flash-1214-STC2-2.19'
opencode run -m "$model#none" "Say hello."
opencode run --thinking -m "$model#high" "What is 17 + 25?"
```

The `ds41f-1214-hVQ` profile uses the Rust/CUDA server directly with
[Baekpica's 1214 hVQ](https://huggingface.co/Baekpica/DeepSeek-V4.1-Flash-1214-VQ-GGUF).
Keep the assembled base GGUF, vision GGUF and `deepseek-engram` together
under `~/models/Baekpica/DeepSeek-V4.1-Flash-1214-VQ-GGUF` or pass that
directory with `-Model`. The 1017 sidecars have the same names and different
contents. Verify the [1214 hashes](docs/evidence/experiments/deepseek41-1214-spark-2026-12-15.md#artifact).

Use one sequence. The checkpoint sets a 1,048,576-token context. Actual
capacity depends on free memory. The 105.8 GiB base exceeds the 96 GiB GPU
partition, so leave room in Windows RAM. The first request can load deferred
weights. Use `-MtpMode off` at startup for plain decode. The `run` command
requests direct answers unless you set `-ReasoningEffort`. See the
[N1X hVQ and STC2 comparison](docs/evidence/experiments/n1x-1214-hvq.md).

The [two-hour N1X run](docs/benchmarks/ds41-hvq-n1x-1214-2026-12-16/README.md#two-hour-run)
completed 798 requests with no recorded errors. Median 8K retrieval took
8.72 s, falling to 0.55 s on exact resend. The test used 1,024-row
prefill chunks and automatic DSpark.

Automatic DSpark verification works best across the mixed checks. For a
coding comparison, start hVQ with `-DSparkVerify 3`. This checks up to
three of five proposals. Omit the flag to restore automatic scheduling.
See [option measurements](docs/evidence/experiments/n1x-1214-hvq.md#option-measurements).

The N1X hVQ launcher uses [asynchronous Engram reads with four decode
readers per shard](docs/benchmarks/ds41-hvq-n1x-1214-2026-12-16/serving.md).
BF16 remains the default. To restore the previous single-reader mode,
set `$env:DS41_N1X_ASYNC='0'` and `$env:DS41_N1X_READERS='1'` before
restarting the profile. The two settings are independent. The runtime
accepts one to eight readers per shard. `DS41_FEED_SYNC` forces synchronous
fetch when present. Remove the overrides and restart to use the defaults.

The Windows `ds41f-1214-hVQ` launcher also enables these optimizations
by default. Rebuild older servers to pick up the changes.

- [Engram prefetch](docs/benchmarks/ds41-hvq-n1x-1214-2026-12-16/prefill.md)
  reads the next prompt block's first layer while the GPU finishes the
  current block. It requires asynchronous reads. Set
  `$env:DS41_N1X_PREFETCH='0'` to disable it.
- [Guarded CUDA graph reuse](docs/benchmarks/ds41-hvq-n1x-1214-2026-12-16/graph-reuse.md#one-workspace-per-engine)
  reduced wall time by 2.9% over 12 short requests. The serial server
  can keep one verification workspace for greedy text prompts of 9–64
  tokens with at most 512 positions including generation headroom.
  This cost about 209 MiB of private memory while idle. The server
  checks for 4 GiB of free RAM on return, on reuse and every five
  seconds while the workspace is parked. For [idle cleanup](docs/benchmarks/ds41-hvq-n1x-1214-2026-12-16/graph-reuse.md#idle-reclamation-and-client-labels)
  after one minute, set `$env:DS41_N1X_GRAPH_IDLE_SEC='60'` before
  starting the server. The default has no time limit. Releasing a
  graph leaves the prompt KV cache intact.
  Set `$env:DS41_N1X_GRAPH_REUSE='0'` to disable it.
- [Adaptive buffer sizing](docs/benchmarks/ds41-hvq-n1x-1214-2026-12-16/prefill.md#adaptive-sizing)
  sizes temporary buffers for the uncached part of a greedy text
  prompt. Three cached OpenCode turns took 24.9% less time. Set
  `$env:DS41_N1X_SUFFIX='0'` to disable it.
- [Attention buffer reuse](docs/benchmarks/ds41-hvq-n1x-1214-2026-12-16/attention.md)
  is optional for rapid large appends. Set `$env:DS41_N1X_ATTN_REUSE='1'`
  before launch. Keeping one 512 MiB pair for up to five seconds of
  idle time saved 1.24 seconds across 12 appends. Unrelated short
  prompts can be slower, so the default is off.
- [VQ verification](docs/benchmarks/ds41-hvq-n1x-1214-2026-12-16/verification.md)
  stages BF16 inputs in shared memory for eligible gate/up batches.
  A 17-request mix took 4.3% less time on average. Warm repeats saved
  0.5%. Set `$env:DS41_N1X_VQ_STAGE='0'` to disable it.
- [Grouped verification](docs/benchmarks/ds41-hvq-n1x-1214-2026-12-16/verification.md#grouped-verification-on-n1x)
  groups routed experts in parallel and shares down projection inputs.
  Decode time fell 1.30% and 5.17% in opposite run orders. Set
  `$env:DS41_N1X_VQ_GROUPS='0'` to disable it.
- [DSpark recovery](docs/benchmarks/ds41-hvq-n1x-1214-2026-12-16/recovery.md)
  corrects an unusually expensive first CUDA graph sample after eight
  consecutive single-token rounds. Cold 24K decode averaged 14.71 s
  before and 13.81 s after. Gains at 8K varied by run order. This
  applies to greedy text with automatic verification. Set
  `$env:DS41_N1X_VERIFY_TRIAL='0'` to disable it.
- [BF16 expert prefill](docs/benchmarks/ds41-hvq-n1x-1214-2026-12-16/prefill.md#bf16-prefill-on-flat-hvq-weights)
  uses 8-byte transfers to run the register-direct CUDA kernel on
  eligible flat GGUF layers. A 24K recall and five OpenCode turns took
  5.0% less wall time. Set `$env:DS41_N1X_FLAT_MMA='0'` to disable it.
- [BF16 scratch reuse](docs/benchmarks/ds41-hvq-n1x-1214-2026-12-16/prefill.md#bf16-scratch-reuse)
  saves 268 MiB of temporary buffers at 2,048 rows. First-token time
  on the first 8K retrieval fell from 7.38 to 6.39 seconds. Repeat
  retrieval was about 1% slower in the traced test. Set
  `$env:DS41_N1X_PACK_MMA='0'` to restore separate buffers.
- [Query buffer reuse](docs/benchmarks/ds41-hvq-n1x-1214-2026-12-16/prefill.md#reusing-the-attention-query-buffer)
  saves another 214 MiB of temporary storage at 2,048 rows. The full
  appends ran 2.19% faster and a 24K retrieval plus five OpenCode turns
  took 2.85% less time. Set `$env:DS41_N1X_PACK_Q='0'` to disable it.

Prefetch and graph reuse together [reduced wall time by 4.8%](docs/benchmarks/ds41-hvq-n1x-1214-2026-12-16/graph-reuse.md#combined-launcher-defaults)
on an 18-request mix with identical output tokens. Adaptive sizing was
tested separately. Restart the profile after changing any setting.
Remove the overrides and restart to restore the defaults. Launching the executable directly
requires setting each option to `1` to enable it.

Optional [attention output reuse](docs/benchmarks/ds41-hvq-n1x-1214-2026-12-16/prefill.md#reusing-the-attention-output-buffer)
saves another 77.25 MiB at 2,048 rows. The 24K retrieval and five
tool turns took 2.19% less time on average, but the separate 8K
retrieval took 4.55% longer. Set `$env:DS41_N1X_PACK_O='1'` before
starting the server to try it.

The Windows hVQ launcher queues two direct reads of the base weights
and keeps Engram rows in the Windows file cache. In a [four-launch
comparison](docs/benchmarks/ds41-hvq-n1x-1214-2026-12-16/startup.md), mean time to
readiness fell from 22.54 to 19.37 seconds. The default is
`DS4_N1X_DIRECT_WEIGHTS=2`. Set `$env:DS4_N1X_DIRECT_WEIGHTS='1'` for
one direct read at a time or `'0'` for buffered reads. Set
`$env:DS41_N1X_ENGRAM='0'` to disable parallel Engram prefill reads.
The benchmark scripts set their own reader and prefill options.

```powershell
.\ds4-n1x.ps1 start -Profile ds41f-1214-hVQ
.\ds4-n1x.ps1 test -Profile ds41f-1214-hVQ
.\ds4-n1x.ps1 bench -Profile ds41f-1214-hVQ
opencode run -m "ds4-drm-rs/DeepSeek-V4.1-Flash-1214-hVQ#none" "Say hello."
.\ds4-n1x.ps1 stop -Profile ds41f-1214-hVQ
```

To use the original GGUF server with OpenCode, select `ds41f-1017`.

```powershell
.\ds4-n1x.ps1 start -Profile ds41f-1017
.\ds4-n1x.ps1 status -Profile ds41f-1017
opencode run -m ds4-drm-rs/DeepSeek-V4.1-Flash-1017-unsloth-UD-IQ2_XXS "Say hello."
# After the session
.\ds4-n1x.ps1 stop -Profile ds41f-1017
```

`start` waits for readiness at `http://127.0.0.1:8081/health`. Its default is
three slots with a requested context of 250,000 tokens each. Use `-MaxSeqs 4`
to change concurrency and `-Context` to change the per-slot capacity.
The slots share model weights and each needs its own attention state.
Three slots saved about 2.2 GiB in the long-prompt test with one active chat.
The repository OpenCode configuration targets compaction at 225,000 tokens.
For the full model context, use `start -Profile ds41f-1017 -Context 1048576` and match the
OpenCode model limit and compaction buffer to the desired threshold.
For OpenCode, set the provider base URL to `http://127.0.0.1:8081/v1`, enable
text and tools, and match the configured context to the server. The wire model ID
is `DeepSeek-V4.1-Flash-1017-unsloth-UD-IQ2_XXS`. Streaming chat completions
return OpenAI tool calls; the client executes them and sends back tool results.
The resident graph retains its expert cache and reuses matching prompt tokens
across turns. Tokens in the same CUDA microbatch share expert uploads.
The default processes up to 2,048 tokens per microbatch. Larger aggregate
contexts reduce this limit to fit the prefill workspace.

With DSpark and the default three 250,000-token slots, a single active
prompt can [share expert reads across up to four microbatches](docs/evidence/experiments/n1x-1017-ssd.md#four-tile-prefill).
Regular sweeps use up to 8,192 rows, or two tiles beyond 16,384 cached
tokens. With the adaptive cache and 1017 Q8_0 sidecar, the server reserves
one more tile to [share reads across a checkpoint](docs/evidence/experiments/n1x-1017-ssd.md#checkpoint-sweep)
for prompts up to 24,576 tokens. Both models still compute at most 2,048
rows at once. Set `$env:DS4_N1X_CHECKPOINT_SWEEP = '0'` to keep separate
checkpoint passes. Set `$env:DS4_N1X_SWEEP_TILES = '2'` before
startup to use pairs throughout. Set `$env:DS4_N1X_LAYER_SWEEP = '0'` to disable
sharing or `'1'` to request it at other slot counts with the same 2,048-row cap.
Route tracing and live prompt slicing disable pairing. No GGUF conversion is needed.

With the 1017 Q8_0 DSpark sidecar and layer sweeps enabled, DeepSeek also
[skips decoder feed-forward rows](docs/evidence/experiments/n1x-1017-ssd.md#decoder-row-pruning)
that cannot affect the next checkpoint or answer. When an entire tile expires,
it [skips later attention layers](docs/evidence/experiments/n1x-1017-ssd.md#expired-attention)
after writing the last required keys. Set `$env:DS4_N1X_TRIM_ATTN = '0'` before
startup to keep all attention layers or `$env:DS4_N1X_DECODER_ROWS = '0'` to
disable both optimizations.

During long prefill, the N1X [compact attention path](docs/evidence/experiments/n1x-1017-ssd.md#compact-sparse-attention)
passes selected row IDs directly to CUDA. It requires at least 32,768
compressed keys and 256 queries in one stream. Set
`$env:DS4_N1X_COMPACT_ATTN = '0'` before startup to use the original masks.
Serving leaves GPU clocks unchanged.

On the default three-slot `ds41f-1017` profile, the direct SSD reader can also
[read one expert ahead](docs/evidence/experiments/n1x-1017-ssd.md#next-layer-expert-reads)
during decode. It uses about 16 MiB more pinned host memory. The log reports
`reused predicted expert read` on the first hit. Set
`$env:DS4_N1X_PREDICT_EXPERTS = '0'` before startup to disable read-ahead.

The reader can [start the next prediction](docs/evidence/experiments/n1x-1017-ssd.md#overlap-the-last-confirmed-read)
while the last confirmed read finishes. Set
`$env:DS4_N1X_OVERLAP_READS = '0'` to wait for that upload before predicting.

With read-ahead and adaptive caching active, the server can
[start gate and up projections](docs/evidence/experiments/n1x-1017-ssd.md#early-gate-launch)
while the host waits for down weights. The first use logs
`launched gate/up before down read completion`. Set
`$env:DS4_N1X_EARLY_GATE = '0'` before startup to disable this scheduling change.

The default three-slot `ds41f-1017` profile can use a [57.25 GiB expert cache](docs/evidence/experiments/n1x-1017-ssd.md#ssd-waits-and-a-fourth-cache-level)
on the balanced 1017 UD-IQ2_XXS layout with at least 85.25 GiB of dedicated
GPU memory free at cache allocation. With at least 82 GiB free, the
[54 GiB ceiling](docs/evidence/experiments/n1x-1017-ssd.md#adaptive-expert-cache)
remains available. Set `$env:DS4_N1X_EXTRA_BANKS = '0'` to keep that ceiling.
The monitor checks once a second. At 4 GiB free or less it releases one
3.25 GiB step, down to 47.5 GiB. Five consecutive checks with at least
8 GiB free allow one step back up. Changes wait for a batch boundary.
The log reports `adaptive expert cache` when active. Set
`$env:DS4_N1X_ADAPTIVE_CACHE = '0'` to restore prior automatic sizing.
An explicit `LLAMA_ARG_MOE_CACHE_MIB` stays fixed.

For the 1017 UD-IQ2_XXS layout, the adaptive cache gives more slots to
expert groups where a miss costs more reads. This [reduced decode time
by 2.2–2.7%](docs/evidence/experiments/n1x-1017-ssd.md#expert-bank-allocation)
on two long conversations. Set `$env:DS4_N1X_BANK_BALANCE = '0'` before
startup to restore proportional allocation while keeping automatic resizing.

For long prompts on N1X, the following opt-in configuration
shares more expert reads across prompt rows. The wider batch uses more
scratch and can change generated text.
The [Eco Silent measurements](docs/evidence/experiments/n1x-1017-ssd.md#long-conversations)
cover a 9,113-token prompt and a cached continuation. See the [optimization queue](docs/releases/v0.1.6-ds41f-1214-hvq-todo.md).

```powershell
pwsh -NoProfile -Command {
    $env:DS4_N1X_PREFILL_ROWS = '4096'
    $env:LLAMA_ARG_MOE_CACHE_MIB = '47104'
    .\ds4-n1x.ps1 start -Profile ds41f-1017 -MaxSeqs 3
}
```

To inspect the prompt that the server renders from your own messages,
set `$env:DS4_N1X_INSPECT_PROMPT = '1'` before starting `ds41f-1017`. Only
`POST http://127.0.0.1:8081/apply-template` accepts inspection requests.
It uses the same text input path as chat and returns `prompt` without
generating tokens. The response includes your supplied system messages
and tools. Keep it private. The endpoint returns 404 by default.

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8081/apply-template `
    -ContentType application/json -Body '{"messages":[{"role":"user","content":"Hello"}]}'
```

DSpark uses a [confidence cutoff of 0.55](docs/evidence/experiments/n1x-1017-ssd.md#dspark-confidence).
Set `$env:LLAMA_ARG_SPEC_DRAFT_P_MIN = '0'` before launch to keep all proposals.
Above 16,384 index keys, the N1X CUDA profile shares the candidate mask
and skips fully hidden tiles by default. This favors [long-context decode](docs/evidence/experiments/n1x-1017-ssd.md#candidate-mask-checkpoint).
Set `$env:DS4_N1X_INDEX_SKIP = '0'` before launch to disable just this optimization.
`DS4_N1X_PRUNE=0` also disables shortcuts for all-selected rows and blocks,
decoder row pruning and the final FFN skip for chunks requesting no logits.

The host can read two missing expert ranges from the GGUF shards concurrently
using the same three pinned buffers (48 MiB total). Each buffer is reused after
its GPU copy completes. Set `$env:DS4_N1X_EXPERT_READ_DEPTH = '1'` before
starting the server to serialize disk reads. Unsupported or incomplete
reads use the mapped tensor bytes. Set `$env:DS4_N1X_DIRECT_EXPERT_IO = '0'`
before startup to use mapped reads with Windows read-ahead.
In that mode, `DS4_N1X_PREFETCH_WIDE=0` disables wide-batch read-ahead.
On the 65-token sort in Delta's allocation benchmark, two fresh N1X runs
with overlapping reads took 8.34 and 8.37 s. The previous serial reader took
9.16 and 9.23 s. Each run requested the same 29.93 GiB of expert weights.

On a dedicated RTX Spark N1X, the following settings use a 73.5 GiB GPU cache
and the IQ2_XXS imatrix DSpark sidecar. The target is the same six-shard
UD-IQ2_XXS model. Set the draft path to your converted `dflash` GGUF and
start the server from the same PowerShell session.

```powershell
$env:LLAMA_ARG_N_CPU_MOE = '40'
$env:LLAMA_ARG_MOE_CACHE_MIB = '75264'
$env:DS4_N1X_SEED_EXPERTS = 'learned'
$env:LLAMA_ARG_CACHE_RAM = '512'
$env:LLAMA_ARG_SPEC_DRAFT_MODEL = Join-Path $HOME 'models/deepseek-ai/DeepSeek-V4.1-Flash-1017/experimental/DeepSeek-V4.1-Flash-1017-DSpark-IQ2_XXS-imx-dflash.gguf'
$env:LLAMA_ARG_SPEC_DRAFT_N_MAX = '5'
.\ds4-n1x.ps1 start -Profile ds41f-1017 -MaxSeqs 1 -Context 32768
```

On this 40-layer, 384-expert configuration, `learned` (also `1`) uses per-layer
quotas fitted to coding requests. The first batch of at least 128 tokens
seeds vacant slots. `two-stage` also seeds from one earlier batch of 33–127
tokens, then fills the remaining quota on the first wide batch. Both use the
existing GPU cache allocation and resume its usual replacement policy after
seeding. Other cache geometries use equal quotas and wide-batch seeding.
The native N1X CUDA HTTP server defaults to `equal` with direct expert I/O.
On the first batch of at least 128 tokens, each layer fills its share of
vacant GPU slots with the experts most frequently selected in that batch.
Later prompt batches can reuse those weights. Set `DS4_N1X_SEED_EXPERTS=0`
to disable seeding. With mapped I/O, seeding remains opt-in.

On two earlier fresh starts with equal quotas
using [Delta's coding fixture](https://github.com/mycall/delta-inference-engine/blob/5f9a130da793733d38a5c989d35f4d2e09d2a1a6/tools/v41/bench_allocation.py),
the 260-token loop took 11.43–11.52 s and the 6,856-token sort took
41.03–41.96 s. Peak GPU usage sampled during
those runs was 95,201 of 98,304 MiB, with at least 10.49 GiB of physical
RAM available to Windows at the sample times. For a profile without a drafter,
the 14-resident-layer configuration uses
`LLAMA_ARG_N_CPU_MOE=26` and `LLAMA_ARG_MOE_CACHE_MIB=16384`. A fresh shell
with no overrides uses automatic cache sizing.

`LLAMA_ARG_CACHE_RAM` caps host memory in MiB for saved conversations.
With 512 MiB, switching away from a 3,228-token prompt and returning to it
restored 3,224 tokens. A follow-up to an 11,056-token coding prompt restored
11,249 tokens including the previous answer and processed 27 new tokens.
With the default of zero, conversations retained in the live slots still reuse their prefixes.
With a positive RAM budget, `DS4_N1X_KV_POLICY=adaptive` is the default.
The cache favors snapshots that restore successfully and adjusts eviction
when an evicted text history returns. Select `oldest` for oldest-saved
eviction. Both policies use the same prefix and adapter checks on restore.
See the [N1X cache measurements](docs/benchmarks/n1x-cache-policies.md) for
the tested budgets, expert read volumes and workload tradeoffs.

The N1X launcher and repository OpenCode configuration default to Qwen3.8
Flash Next (`qwen38fn-best`). Use `-Profile ds41f` for DeepSeek. Qwen preparation reads the
AutoRound W4A16 hybrid checkpoint, FP8 PLE source and DFlash2 checkpoint
from sibling directories under your model root. Run once after the N1X build.
Pass a Python interpreter with the dependencies from
`target/n1x/llama-src/requirements/requirements-convert_hf_to_gguf.txt`
installed. Budget about 181 GB during conversion and 130 GB for the GGUF pair.
After validation, the launcher removes its temporary 51 GB embedding table
and preserves existing sidecars. It can then use the GGUF pair without the
source checkpoints. If the source directory is absent, pass
`-m "$HOME/models/qwen38fn-best-native/target.gguf"` to the Rust executables.

```powershell
.\ds4-n1x.ps1 prepare -Python <converter-python.exe>
.\ds4-n1x.ps1 start
.\ds4-n1x.ps1 run "What is two plus two?"
.\ds4-n1x.ps1 stop
```

The Rust server spelling is `.\target\n1x\ds4-server.exe --profile qwen38fn-best`.
For a standalone generation, run
`.\target\n1x\ds4.exe --profile qwen38fn-best --nothink -n 32 -p "What is two plus two?"`.
Use `--check-config` to check the prepared GGUF pair before loading weights.
The Rust CLI supports `--identify` and `--inventory` on the source checkpoint.
The native backend uses three DFlash2 draft tokens by default. Context and KV
storage are shared across slots. It uses the native server's prompt cache.
The n1x-ai LMCache service and its existing cache volume are separate.

The optional [Flash Next v3.1 loop adapter](docs/models/qwen38fn-loop.md)
adds two to four passes and single-slot automatic routing
to the N1X server. Stock remains the default. Full-model qualification is pending.

On the N1X CUDA endpoint, `DS4_N1X_PREFILL_ROWS` sets the microbatch row
ceiling (default 2048). Wider batches can reduce expert reads and require
more GPU scratch. `DS4_N1X_PREFILL_TARGET_MS` opts into live prompt slicing
when another text request can finish or is decoding. Choose the ceiling
alongside the context and expert-cache budgets. [N1X prefill measurements and settings](docs/benchmarks/n1x-prefill-2026-11-28/README.md) and [two-chat and long-answer configurations](docs/benchmarks/n1x-prefill-2026-11-28/concurrent-and-decode.md)

Run `python native/windows/smoke-http.py --switch-chat`
to check tool-call streaming and prefix reuse across conversations. Use one
slot and a positive snapshot RAM budget to exercise restoration from RAM.
Run `python native/windows/smoke-http.py --concurrent` to check that four
independent agent streams overlap and retain their own prefixes. Add
`--parent-lines 2048` for a long first prompt. The check reports prompt
tokens, cache hits, prefill time and time to first streamed content.

The N1X build packages the pinned llama.cpp HTTP runtime as
`ds4-gguf-server.exe`. Run `python native/windows/smoke-http.py` against a
running instance to check streaming, tool-result handling and cached token
counts. The original Rust server and bench hosts keep their model loaders. Passing
`-UnslothModel <first-shard.gguf>` to the build also checks a real expert on CUDA
and runs the arithmetic smoke test with a 3 GiB Windows memory reserve.

#### Native Varloop text runner on N1X

`ds4-varloop.exe` is a single-sequence research runner for the variable-loop
Inkling GGUF (`inkling2_loop`). Rust reads the GGUF and runs the layer graph.
The CUDA backend uploads projection weights once and returns each matrix-vector
product to Rust. Attention, routing, convolution and cross-pass state run on the
host. The CPU backend provides a reference. Each pass has its own KV and
convolution history. Omitting `--passes` uses the checkpoint's pass count.

```powershell
.\native\windows\build.ps1 -VarloopOnly
.\target\n1x\ds4-varloop.exe -m $model --passes 3 --backend cuda -p "The capital of France is" -n 8
```

Use `--tokens 7,2,13` for token-ID input and output. Add `--dump-logits FILE`
to save the vocabulary logits after each input token as little-endian FP32.
`-p` takes raw completion text. The runner accepts F32, F16, BF16 and Q8_0
tensor storage. Its correctness test generates small GGUFs locally and
compares all logits with the pinned llama.cpp graph. With the N1X reference
runtime already built and ARM64 Python, NumPy, PyYAML and tqdm installed,
build the test oracle with `build.ps1 -VarloopOnly -Smoke` and run
`python native/windows/test_varloop.py --cuda`. Full-checkpoint quality,
throughput and serving remain unqualified.

#### Experimental DeepSeek layer looping on N1X

Set `DS4_N1X_LOOP_LAYERS` before loading the Unsloth DeepSeek 4.1 GGUF in
the Rust CLI or N1X HTTP host. The endpoints are inclusive, zero-based GGUF
layer numbers. For example, `15-18` runs layers 0–18, then 15–18 again,
then 19–39. `DS4_N1X_LOOP_REPEATS` counts **extra** visits to that range.
It defaults to one when a range is set. Zero runs the ordinary graph.
Each visit uses the checkpoint weights, the same token positions, its own
raw KV cache and the ordinary residual update. The output head runs after
the full stack, so a generation step still chooses one next token.

```powershell
$env:DS4_N1X_LOOP_LAYERS = '15-18'
$env:DS4_N1X_LOOP_REPEATS = '2'   # 48 logical layers on the 40-layer checkpoint
.\ds4-n1x.ps1 run "What is two plus two?" -Profile ds41f-1017 -MaxTokens 8
Remove-Item Env:DS4_N1X_LOOP_LAYERS, Env:DS4_N1X_LOOP_REPEATS
```

With a resident server, set the range and repeat count before `start`.
With both unset, the server loads the ordinary 40-layer graph.
To compare a loop with a small GGUF containing explicit
copies of its layers, run `python native/windows/test_layer_loop.py --cuda`
with ARM64 Python, NumPy, PyYAML and tqdm after the native build.

On the tested N1X, set the GPU expert cache to 64 GiB to run the same layer
repeat with more experts resident on the GPU.

```powershell
$env:DS4_N1X_LOOP_LAYERS = '15-18'
$env:LLAMA_ARG_MOE_CACHE_MIB = '65536'
.\ds4-n1x.ps1 start -Profile ds41f-1017
```

Repeated visits share resident expert weights when they use the same GPU
cache group and all cache misses run on the GPU. Each visit makes its own
routing decision. Set `DS4_N1X_SHARE_LOOP_EXPERTS=0` before loading to
measure separate entries. Clear the overrides before starting a default
server. [Cache size, context and depth measurements](docs/benchmarks/n1x-cache-policies.md#repeated-deepseek-layers-and-active-context)

For a quality A/B, start a fresh server for each range and run
`python native/windows/eval-layer-loop.py questions.jsonl --url http://127.0.0.1:8081`
against each one. Supply the same four-choice ARC records in JSONL format
(`id`, `question`, `choices.label`, `choices.text`, `answerKey`). The scorer
checks cold prefill against incremental decode and reports each answer's
probability among the four choices, the predicted label and prefill time.

The build updates its llama.cpp checkout automatically. To apply just the
N1X source patches, run `.\native\windows\update-llama-source.ps1 -Src target/n1x/llama-src`.
Run `python native/windows/test_llama_upgrade.py target/n1x/llama-src` to
exercise upgrades and conflicting edits in a disposable checkout.

### Build

The repository pins Rust 1.100.0, `rustfmt` and `clippy` in
[`rust-toolchain.toml`](rust-toolchain.toml). CUDA builds require the local
CUDA toolkit, C/C++ build tools and CMake (ds4-core builds libjpeg-turbo).

```sh
git clone https://github.com/Baekpica/ds4-dfm-rs.git
cd ds4-dfm-rs
make cuda-spark
```

| Target | Backend |
|---|---|
| `make cuda-spark` | DGX Spark / GB10, `sm_121a` |
| `make cuda-generic` | Detected local NVIDIA GPU |
| `make cuda CUDA_ARCH=sm_N` | Explicit CUDA architecture |
| `make` on macOS | Inherited Metal backend |
| `make cpu` | CPU reference and diagnostics |

Production binaries are `ds4`, `ds4-server` and `ds4-bench`, all Rust hosts.
The `*-c` binaries and `ds4-eval` remain C behavior oracles.
The old `*-rs` names are compatibility aliases.

### Run and verify

Models are downloaded separately. Use a [supported artifact](#model-zoo),
provide its template and required sidecars, and pass the first shard with `-m`.
For a named release such as ERNIE 5.5 hVQ, pass the directory containing
`release.json`.
This short text example uses a 2,048-token context; select longer contexts and
additional features from the [family guide](docs/models/families.md).

```sh
MODEL=/path/to/supported-model-00001-of-000NN.gguf

./ds4-server --cuda -m "$MODEL" -c 2048 -n 128 \
  --host 127.0.0.1 --port 8000 --model-id local-model --no-update-check
```

Check discovery, runtime state and a real generation:

```sh
curl -s http://127.0.0.1:8000/v1/models
curl -s http://127.0.0.1:8000/v1/stats
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"local-model","messages":[{"role":"user","content":"Hello"}]}'
```

The four production binaries' `--help` output is the authoritative flag
reference. Use `--check-config` to inspect requested, effective and qualified
settings; see the [serving contract](docs/serving/contract.md#inspect).

<a id="weight-owner-and-worker"></a>
<a id="qwen-yarn-long-contexts"></a>

For shared weights and longer sessions, follow the
[owner/worker launch](docs/serving/contract.md#weight-owner-and-worker),
[Qwen cache and YaRN setup](docs/models/families.md#qwen-release-scope)
and [memory guard](docs/serving/host-memory-guard.md).

## Supported hardware and backends

| Backend | Scope |
|---|---|
| NVIDIA DGX Spark / GB10 | Release reference; see each artifact's recorded workload gates. |
| Other NVIDIA CUDA GPUs | Build path retained; qualification requires device-specific checks. Bonsai has recorded RTX 4070 SUPER evidence. |
| macOS Metal | Inherited build and source path; separate live checks required. |
| CPU | Reference and debugging. |

Large models, active KV and workspaces must fit together. Disk KV persists
checkpoints; it does not offload live banks. Inspect ownership and memory before
loading a model, and preserve unrelated servers and resident owners.

## Supported model families

<a id="model-zoo"></a>

The LLM table lists explicit GGUF/VQ layouts and execution paths. It combines
the supported artifacts and Model Zoo. Feature and context limits apply to
the artifact named in each runtime guide. Browse the releases in the
[VQ collection](https://huggingface.co/collections/Baekpica/ds4-vq-for-dgx-spark)
and the [mixed-quant collection](https://huggingface.co/collections/Baekpica/ds4-mxq-for-dgx-spark).

| Model | GGUF architecture | Artifact | Runtime guide / scope |
|---|---|---|---|
| DeepSeek V4 Flash / PRO | `deepseek4` | [antirez GGUF](https://huggingface.co/antirez/deepseek-v4-gguf/tree/main) | Flash live oracle, DeepSeek MTP and DSpark |
| DeepSeek V4.1 Flash | `deepseek4` (V4.1 shape) | [YoungAi VQ GGUF + GR/RB sidecars](https://huggingface.co/wenzhouwu/YoungAi-DeepSeek-V4.1-Flash) + [DeepSeek Engram](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) | [Port by JLFN (#80)](https://github.com/Baekpica/ds4-dfm-rs/pull/80); [serial CUDA, embedded MTP and limits](docs/models/deepseek41-flash.md) |
| DeepSeek V4.1 Flash 1017 | `deepseek4` (V4.1 shape) | [VQ](https://huggingface.co/Baekpica/DeepSeek-V4.1-Flash-1017-VQ-GGUF) / [iVQ](https://huggingface.co/Baekpica/DeepSeek-V4.1-Flash-1017-iVQ-GGUF) / [hVQ](https://huggingface.co/Baekpica/DeepSeek-V4.1-Flash-1017-hVQ-GGUF) | [2K–64K sweep measured on the 1017 hVQ release](https://huggingface.co/Baekpica/DeepSeek-V4.1-Flash-1017-hVQ-GGUF#speed) |
| DeepSeek V4.1 Flash 1214 | `deepseek4` (V4.1 shape) | [hVQ](https://huggingface.co/Baekpica/DeepSeek-V4.1-Flash-1214-VQ-GGUF) | [Spark serving checks](docs/evidence/experiments/deepseek41-1214-spark-2026-12-15.md) |
| DeepSeek V4.1 Flash 1017 UNCENSORED | `deepseek4` (V4.1 shape) | [Baekpica UNCENSORED VQ](https://huggingface.co/Baekpica/DeepSeek-V4.1-Flash-1017-UNCENSORED-VQ-GGUF) | Release card records a loader check. Artifact-specific Spark serving is unmeasured. |
| Solar Open2 250B | `solar-open2` | [Baekpica mixed quant](https://huggingface.co/Baekpica/Solar-Open2-250B-Mixed-Quant-GGUF) | KDA/GQA state and persistent banks |
| K-EXAONE 236B A23B | `exaone-moe` | [Baekpica mixed quant](https://huggingface.co/Baekpica/K-EXAONE-236B-A23B-Mixed-Quant-GGUF) | LLLG KV; [partial reuse limits](docs/models/families.md#partial-prefix-reuse) |
| Motif-3 | `motif3` | [Baekpica mixed quant](https://huggingface.co/Baekpica/Motif-3-Mixed-Quant-GGUF) | Latent KV, SWA rings and persistent banks |
| dots3-note Preview | `dots3note` / `dots3-note` | [Baekpica mixed quant](https://huggingface.co/Baekpica/dots3-note-prev-Mixed-Quant-GGUF) | [Serial default; opt-in banks and MTP](docs/models/families.md#dots3-serving) |
| Qwen3.8 Flash Next | `qwen4exp` | [Baekpica Q5 + SSD-PLE](https://huggingface.co/Baekpica/Qwen3.8-Flash-Next-Mixed-Quant-SSD-PLE-GGUF) | [BF16/FP8 PLE, embedded MTP, banks and images](docs/models/families.md#qwen-release-scope) |
| Xing4.1-Preview (285B-A17B) | `xing41_vq` | [R13+8 Q8_0](https://huggingface.co/Baekpica/Xing4.1-Preview-VQ-GGUF) · [Q4_K](https://huggingface.co/Baekpica/Xing4.1-Preview-VQ-Q4K-GGUF) | [CUDA text, DSA/MLA cache, tool calls, two banks and serial predictor](docs/models/xing41-vq.md) |
| Tencent Hy4-flash | `hy_v4_flash` | [Baekpica Q5 and Q5-Q8 + SSD Engram](https://huggingface.co/Baekpica/Hy4-flash-Mixed-Quant-GGUF) | [CUDA, SSD embeddings and Engram, visual inputs and DFly2](docs/models/hy4-flash-mxq.md) |
| Baidu ERNIE 5.5 Flash Preview | `ernie55_vq` | [Baekpica hVQ R13+8](https://huggingface.co/Baekpica/ERNIE-5.5-Flash-Preview-VQ-GGUF) | [CUDA, HCA/DSA, host-read embedding and DSpark](docs/models/ernie55-vq.md) |
| Qwen3.8 Flash Next Uncensored | `qwen4exp` | [Baekpica Q5 + SSD-PLE](https://huggingface.co/Baekpica/Qwen3.8-Flash-Next-Uncensored-Mixed-Quant-SSD-PLE-GGUF) | [Separate Base/Uncensored gates](docs/models/qwen38-ple-fp8.md) |
| Swift1.5-Qwen3.8 Flash Next | `qwen4exp` | [Baekpica Q5 + FP8 SSD-PLE](https://huggingface.co/Baekpica/Swift1.5-Qwen3.8-Flash-Next-Mixed-Quant-GGUF) | [Qwen runtime; bounded serving, throughput unmeasured](docs/models/families.md#qwen-derivatives) |
| Darwin-180B-RSI | `qwen4exp` | [Baekpica Q5 + FP8 SSD-PLE](https://huggingface.co/Baekpica/Darwin-180B-RSI-Mixed-Quant-GGUF) | [Rust hosts: 8K two-bank CUDA, MTP, images and disk restore; throughput unmeasured](docs/models/families.md#darwin-180b-rsi) |
| ThinkingCap-Qwen3.8 Flash Next | `qwen4exp` | [Baekpica Q5 + FP8 SSD-PLE](https://huggingface.co/Baekpica/ThinkingCap-Qwen3.8-Flash-Next-Mixed-Quant-GGUF) | [Rust hosts: 8K two-bank CUDA, MTP, thinking, images and disk restore; throughput unmeasured](docs/models/families.md#thinkingcap-qwen38-flash-next) |
| Prism Bonsai 2 27B | `qwen35` | [Pinned PQ2_0](docs/models/BONSAI.md) | Serial CUDA text and CPU reference; [limits](docs/models/BONSAI.md) |
| GLM 5.3 Flash | `glm5-next` | [antirez Q2](https://huggingface.co/antirez/glm-5.3-flash-gguf/blob/main/GLM-5.3-Flash-Q2.gguf) + [vision](https://huggingface.co/antirez/glm-5.3-flash-gguf/blob/main/GLM-5.3-Flash-Vision-Encoder.gguf) | [Historical 2K text/image qualification](docs/models/families.md#glm-53-flash-release-scope) |
| GLM 5.3 Flash Uncensored | `glm5-next` | [Baekpica mixed IQ2_XXS/IQ2_XS/Q2_K + BF16 vision](https://huggingface.co/Baekpica/GLM-5.3-Flash-Uncensored-Mixed-Quant-GGUF) | [Optional SSD streaming, banks, MTP, native 1M and cached HTTP/image gates](docs/models/glm53-uncensored.md) |
| GLM 5.3 Flash VQ | `glm5-next` (GVQ1 parts) | [Baekpica VQ experts (R13+8 on 19 layers) + Q4_K nonexperts](https://huggingface.co/Baekpica/GLM-5.3-Flash-VQ-GGUF) | [GVQ1 v2 format, embedded MTP (two drafts) and vision tower, native 1M context, partial reuse and disk KV; 2K–64K measured](docs/models/glm53-vq.md) |
| GLM 5.3 Flash Uncensored VQ | `glm5-next` (GVQ1 parts) | [Baekpica VQ experts + Q4_K](https://huggingface.co/Baekpica/GLM-5.3-Flash-Uncensored-VQ-GGUF) | GVQ1 v2 with R13+8 on 19 layers. [Release-specific speed and quality evidence](https://huggingface.co/Baekpica/GLM-5.3-Flash-Uncensored-VQ-GGUF#speed-and-quality). |
| Sage-S2.1-Flash hVQ | `glm5-next` (GVQ1 parts) | [Baekpica Sage hVQ](https://huggingface.co/Baekpica/Sage-S2.1-Flash-VQ-GGUF) | [Native 1M serving, 900K-token retrieval, Sage template, images, projected video and MTP 3](docs/evidence/campaigns/2026-11/glm53-vq-optimization-2026-11-18.md#serving-and-memory) |
| Swift1.5-GLM-5.3-Flash hVQ | `glm5-next` (GVQ1 parts) | [Baekpica Swift1.5 hVQ](https://huggingface.co/Baekpica/Swift1.5-GLM-5.3-Flash-VQ-GGUF) | [Native 1M serving with MTP 2, images, OCR, projected video and tool follow-up](docs/evidence/campaigns/2026-11/glm53-vq-optimization-2026-11-18.md#serving-and-memory) |
| Nex-N2.6 hVQ | `glm5-next` (GVQ1 parts) | [Baekpica Nex hVQ](https://huggingface.co/Baekpica/Nex-N2.6-VQ-GGUF) | [GLM VQ family layout and template](docs/models/glm53-vq.md#derivatives). Spark execution on this release is unverified. |
| K2-Horizon 375B A23B | `k2-horizon` | [Baekpica MQ87](https://huggingface.co/Baekpica/K2-Horizon-375B-A23B-Mixed-Quant-GGUF) | [32K one bank, IFM tools, no MTP](docs/models/families.md#k2-horizon-375b-release-scope) |
| K2-Horizon 375B A23B hVQ | `k2_horizon_vq` (GVQ1 release directory) | [Baekpica 13-bit hVQ experts + Q8_0 nonexperts](https://huggingface.co/Baekpica/K2-Horizon-375B-A23B-hVQ-GGUF) | [NVFP4 K/V; 425,984 tokens in one bank on a 128 GB Spark (the native 524,288 do not fit), IFM tools, partial reuse, disk KV, snapshots and banks, no drafter; 2K–64K measured](docs/models/k2h-vq.md) |
| Inkling Small | `inkling` | [Baekpica MQ85GB](https://huggingface.co/Baekpica/Inkling-Small-Mixed-Quant-GGUF/tree/main/MQ85GB) + [MTP-BF16](https://huggingface.co/Baekpica/Inkling-Small-GGUF/tree/main/MTP-BF16) | [Serial text/image/audio input](docs/models/inkling-small.md) |
| Step 3.7 Flash | `step35` | [Baekpica MQ83 + MTP + vision](https://huggingface.co/Baekpica/Step-3.7-Flash-Mixed-Quant-GGUF) | [Opt-in text banks/MTP, disk KV; images serial](docs/evidence/campaigns/2026-09/step37-serving-2026-09-13.md) |
| Ling-3.0-flash-VL | `bailingmoe3` | [Baekpica MQ-Q5 + BF16 mmproj](https://huggingface.co/Baekpica/Ling-3.0-flash-VL-Mixed-Quant-GGUF) | [Images, persistent banks, disk KV and YaRN](docs/models/ling3-flash-vl.md) |
| Ling-3.1-flash VQ | `ling31_vq` (GVQ1 release directory) | [Baekpica VQ experts + Q4_K/FP8 nonexperts](https://huggingface.co/Baekpica/Ling-3.1-flash-VQ-GGUF) | [Embedded MTP (two drafts), FP8 latent KV, native 262K in two banks or one MTP bank; 2K–64K measured](docs/models/ling31-flash-vq.md) |
| Ling-3.1-flash-1019 VQ | `ling31_vq` (GVQ1 release directory) | [Baekpica 1019 all-12-bit VQ](https://huggingface.co/Baekpica/Ling-3.1-flash-1019-VQ-GGUF) | [MTP, serving recipe and measured 2K–64K sweep](https://huggingface.co/Baekpica/Ling-3.1-flash-1019-VQ-GGUF#measured-on-dgx-spark-gb10) |
| Ling-3.2-flash VQ | `ling32_vq` (GVQ1 release directory) | [Baekpica 12-bit hVQ + Q4_K, BF16 mmproj](https://huggingface.co/Baekpica/Ling-3.2-flash-VQ-GGUF) | [Images and video, MTP (two drafts), 1M text with YaRN; 2K–64K measured](docs/models/ling32-flash-vq.md) |
| Beam-1.0 VQ | `beam_vq` (GVQ1 release directory) | [Baekpica VQ experts + Q4_K nonexperts](https://huggingface.co/Baekpica/Beam-1.0-501B-A23B-VQ-GGUF) | [Harmony output, FP8 full-layer KV, native 1M in one bank, serial DFlash2 drafting; 2K–64K measured](docs/models/beam-vq.md) |
| MiniMax-M3.1-Flash VQ | `minimax_vq` (GVQ1 release directory) | [Baekpica VQ experts + Q4_K](https://huggingface.co/Baekpica/MiniMax-M3.1-Flash-VQ-GGUF) | [Sparse attention, vision/video tower and DSpark](docs/models/minimax-vq.md). [GB10 measurements](https://huggingface.co/Baekpica/MiniMax-M3.1-Flash-VQ-GGUF#dgx-spark-performance). |
| A.X-K2 VQ | `axk2_vq` (GVQ1 release directory) | [Baekpica 9/10-bit VQ experts + Q4_K/Q8_0 nonexperts](https://huggingface.co/Baekpica/A.X-K2-VQ-GGUF) | [MLA with the DSA indexer, FP8 latent and key rows, native 262K in one bank, Hermes tools, no drafter; 2K–64K measured](docs/models/axk2-vq.md) |
| MiMo-V2.6-Flash-RL | `mimo2` | [Baekpica mixed quant](https://huggingface.co/Baekpica/MiMo-V2.6-Flash-RL-Mixed-Quant-GGUF) | [256K two-bank text and serial media; longer-context limits](docs/evidence/campaigns/2026-09/mimo2-serving-2026-09-25.md) |
| MiMo-V2.6-Flash-MOPD | `mimo2` | [Baekpica mixed quant](https://huggingface.co/Baekpica/MiMo-V2.6-Flash-MOPD-Mixed-Quant-GGUF) | [Own text/performance gates; drafting remains separate](docs/models/families.md#mimo-mopd) |
| MiMo-V2.6-Flash VQ (RL, UNCENSORED, MOPD) | `mimo2_vq` (GVQ1 release directory) | [Baekpica RL VQ](https://huggingface.co/Baekpica/MiMo-V2.6-Flash-RL-VQ-GGUF) / [UNCENSORED VQ](https://huggingface.co/Baekpica/MiMo-V2.6-Flash-RL-UNCENSORED-VQ-GGUF) / [MOPD VQ](https://huggingface.co/Baekpica/MiMo-V2.6-Flash-MOPD-VQ-GGUF) experts (R13+8 on 32 layers) + Q8_0 nonexperts | [FP8 full-layer KV, Q8_0 vision/audio, embedded MTP or DFlash, native 1M on the serial lane; 2K–64K measured](docs/models/mimo2-vq.md) |
| Gemma-4 26B A4B hVQ | `gemma4_vq` (GVQ1 release directory) | [Jlfn R13+8](https://huggingface.co/Jlfn/gemma-4-26b-a4b-vq-gguf) and [13-bit hVQ](https://huggingface.co/Jlfn/gemma-4-26b-a4b-hvq-gguf) experts + Q4_K nonexperts | [Sliding and full GQA, optional FP8 full-layer KV, native 262K, banks, partial reuse, disk KV and opt-in drafter. GB10 plain prefill/decode reached 1,115.5 / 40.94 tok/s at 7K and 882.1 / 25.61 at 128K. The contributor measured 2,635.6 / 42.6 with the opt-in tile on a 12 GiB RTX 4070 SUPER](docs/models/gemma4-vq.md) |
| Inkling-2-Small VQ | `inkling2_vq` (GVQ1 release directory) | [Baekpica 12-bit hVQ experts + Q4_K nonexperts](https://huggingface.co/Baekpica/Inkling-2-Small-VQ-GGUF) | [NVFP4 full-layer K/V, native 1M with K/V past 262K on the SSD, images, partial reuse, disk KV and snapshots, opt-in banks and DSpark drafter; 2K–64K measured](docs/models/inkling2-vq.md) |
| Naive-N0.5-Flash | `naive_n05_flash` | [Baekpica MQ87](https://huggingface.co/Baekpica/Naive-N0.5-Flash-Mixed-Quant-GGUF) | [Banks, partial reuse and disk KV; draft acceleration unqualified](docs/models/naive-n05-flash.md) |
| IQuest-Q1 | `iquest_q1` | [Baekpica mixed quant](https://huggingface.co/Baekpica/IQuest-Q1-Mixed-Quant-GGUF) | [Hybrid Q8 KV, banks and embedded MTP; bounded Spark thinking-mode gates](docs/models/iquest-q1.md) |

<a id="qwen-release-scope"></a>
<a id="glm-53-flash-release-scope"></a>
<a id="k2-horizon-375b-release-scope"></a>

Detailed [Qwen](docs/models/families.md#qwen-release-scope),
[GLM](docs/models/families.md#glm-53-flash-release-scope) and
[K2](docs/models/families.md#k2-horizon-375b-release-scope) artifact and
release scopes live in the [model-family guide](docs/models/families.md).
The [generated capabilities](docs/serving/capabilities.md) describe the runtime
plan; dated family gates retain their narrower workload boundaries.

### Video and audio generation

| Model | Format | Artifact | Runtime guide / scope |
|---|---|---|---|
| MiniMax-H3 | BF16 safetensors, FL2VA + Ref2VA | [Official checkpoint at 42ed227](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/42ed227ee7df40d41602854ae760620d6eb651fe) | [Experimental CUDA CLI and local video API](docs/models/minimax-h3/README.md); text, frame anchors and image/video/audio references |

H3 uses `h3-rs` and `h3-server-rs`. The selected download is **210.3 GB**;
see the [GB10 validation and timings](docs/evidence/campaigns/2026-10/minimax-h3-validation-2026-10-26.md)
for the tested workloads and their limits. Diffusion generation has its own
frame, resolution and denoise-step contract.

## HTTP compatibility

| Surface | Endpoint |
|---|---|
| OpenAI Chat Completions | `POST /v1/chat/completions` |
| OpenAI Completions | `POST /v1/completions` |
| OpenAI Responses | `POST /v1/responses` |
| Anthropic Messages | `POST /v1/messages` |
| Model discovery | `GET /v1/models` |
| Runtime state | `GET /v1/stats`, `GET /metrics` |

Buffered and SSE responses retain each surface's tool, reasoning, finish and
error forms. Native state and serial/continuous/static routing stay
family-specific. The [API matrix](docs/serving/api.md) documents
supported fields, media shapes, routing and explicit refusals.

The separate `h3-server-rs` implements MiniMax-H3's [local video API](docs/models/minimax-h3/local-v1-contract.md):
create, poll and download under `/v1/videos`. Its request body and job lifecycle
are documented in the [H3 operator guide](docs/models/minimax-h3/api-usage.md).

<a id="compatibility-boundary"></a>

The server is one trust domain and has no authentication or tenant isolation.
Use an authenticating proxy or a separate server per trust domain. See the
[compatibility boundary](docs/serving/api.md#compatibility-boundary)
for CLI, HTTP, cache and distributed contracts.

## Architecture

```text
CLI / HTTP → ds4-core → ds4-sys → native CUDA / MMQ / VMM
            Rust host policy      native compute and GPU state
```

Rust owns catalog validation, rendering, admission, scheduling, model/session
lifetime and KV policy. GGUF loading remains mmap-backed; device handles stay
behind the opaque [native bridge](native/bridge/ds4_bridge.h).
See [architecture](docs/architecture/runtime.md) and
[FFI rules](docs/architecture/ffi-contract.md).

## Documentation

| Guide | Use it for |
|---|---|
| [Documentation index](docs/README.md) | Find the guide by mechanism, execution phase or model |
| [Engineering knowledge](docs/knowledge/README.md) | Find applicable kernels, cache layouts, measured gains and rejected techniques |
| [Model porting](docs/playbooks/model-porting.md) | Match an architecture fingerprint to existing implementations and gates |
| [Serving contract](docs/serving/contract.md) | Options, resolved plans, owner/worker and reuse |
| [Model index](docs/models/README.md) | Find each family’s contract, mechanisms and measurements |
| [MiniMax-H3](docs/models/minimax-h3/README.md) | BF16 video/audio generation, model files, CLI/API and measured limits |
| [DeepSeek V4.1 Flash (ds41)](docs/models/deepseek41-flash.md) | Artifact, 40-layer shape, serving contract, gates and recorded benchmarks |
| [Chat templates](docs/serving/chat-templates.md) | Official assets and continuation |
| [Performance](docs/benchmarks/performance.md) | Representative results and measurement conditions |
| [Qwen benchmark reference](docs/benchmarks/qwen38-benchmark-reference.md) | Consolidated Qwen limits, protocols, campaign numbers and optimization target |
| [Memory guard](docs/serving/host-memory-guard.md) | Large-model admission and operational limits |
| [Changelog](CHANGELOG.md) | Independent and inherited release history |

<a id="status"></a>

The current repository version is **v0.1.6**. Its release ledger covers
Gemma-4 and Inkling-2 VQ, GLM hVQ derivatives, prefix reuse and the
measured DGX Spark throughput changes since v0.1.5.
[Release ledger and upgrade notes](docs/releases/v0.1.6.md).

Earlier ledgers preserve the Rust baseline, performance workflow, shared
Jinja and serving qualification. Dated reports retain their recorded
build, artifact and workload.

## Contributing

<a id="testing"></a>
<a id="repository-layout"></a>
<a id="design-philosophy"></a>
<a id="how-to-use-this-project"></a>

Start with [CONTRIBUTING.md](CONTRIBUTING.md) and [AGENTS.md](AGENTS.md).
The contribution guide owns the ordered host-parity checks and native gates;
the [architecture guide](docs/architecture/runtime.md) maps the crates.
Family additions need explicit artifact/state contracts. Inference changes
need correctness and measured prefill/decode evidence on the affected path.

## Lineage

<a id="motivations"></a>
<a id="why-this-repository-exists"></a>
<a id="ai-full-disclosure"></a>

```text
antirez/ds4 → Entrpi/ds4 → Baekpica/ds4 (DFM) → Baekpica/ds4-dfm-rs
```

The project follows useful open weights that fit personal and workstation
machines. It keeps model mechanics explicit and adds only the abstractions
shared by proven families. DFM refers to 독자 파운데이션 모델 (독파모).
The split preserves Git ancestry, authorship and the native backend;
[project lineage](docs/architecture/lineage.md) records the exact refs and port policy.

Development uses coding-agent assistance, with humans owning scope, ideas,
testing and debugging. See the [development context](docs/architecture/lineage.md#development-context).

## License and acknowledgements

MIT; see [LICENSE](LICENSE). Existing notices are preserved. This project
builds on [antirez/ds4](https://github.com/antirez/ds4),
[Entrpi/ds4](https://github.com/Entrpi/ds4),
[Baekpica/ds4](https://github.com/Baekpica/ds4), and the engineering and
selected kernels of [llama.cpp](https://github.com/ggml-org/llama.cpp) / GGML.
The [MMQ vendor record](cuda/mmq/VENDOR.md) retains the upstream pin and notices.
