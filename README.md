# DwarfStar for RTX Spark N1X

<a id="dwarfstar--ds4-dfm-rs"></a>

Run **DeepSeek V4.1 Flash 1214 hVQ** locally on **RTX Spark N1X** with
Windows 11 ARM64. This fork of [DwarfStar](https://github.com/Baekpica/ds4-dfm-rs)
pairs a Rust HTTP server with native CUDA kernels. The Windows launcher,
OpenCode setup and N1X benchmarks use `ds41f-1214-hVQ`.

| Start here | Guides |
|---|---|
| Run on RTX Spark N1X | [Quick start](#quick-start) · [Windows prerequisites](native/windows/README.md) · [hVQ settings](native/windows/hvq-settings.md) |
| Connect a client | [OpenCode](#4-use-opencode-or-run-the-local-checks) · [HTTP API](#http-compatibility) · [Features](#what-you-can-do) |
| Compare results | [N1X measurements](#performance-and-release-evidence) · [Historical benchmarks](#historical-benchmarks) |
| Explore DwarfStar | [Model catalog](#supported-model-families) · [Linux build](#build) · [Documentation](docs/README.md) |

## Quick start

<a id="native-windows-arm64-build-on-n1x-n1x-branch"></a>

### 1. Build on Windows 11 ARM64

Install **CUDA Toolkit 13.5 for Windows ARM64**, an N1X driver, native
Rust and Cargo, Git, PowerShell 7 and Visual Studio with ARM64 C++,
Windows SDK, LLVM, CMake, Ninja and vcpkg. The [Windows guide](native/windows/README.md)
includes component checks and the versions tested on RTX Spark.

In PowerShell 7, clone the fork or start at the build command from an
existing `n1x` checkout. The smoke test uses small fixtures.

```powershell
git clone --branch n1x https://github.com/mycall/ds4-hvq-n1x.git
Set-Location ds4-hvq-n1x
.\ds4-n1x.ps1 build -Profile ds41f
```

<a id="deepseek-v41-flash-1214-hvq"></a>

### 2. Check the four model files

Keep these [1214 hVQ files](https://huggingface.co/Baekpica/DeepSeek-V4.1-Flash-1214-VQ-GGUF)
together under `$HOME\models\Baekpica\DeepSeek-V4.1-Flash-1214-VQ-GGUF`.
For a different location, add `-Model 'D:\models\1214'` to the start command.

```text
DeepSeek-V4.1-Flash-vq8sh14-q4k-mtpnative.gguf
DeepSeek-V4.1-Flash.vision.gguf
deepseek-engram/model-00047-of-00048.safetensors
deepseek-engram/model-00048-of-00048.safetensors
```

The assembled files occupy **296 GiB**. Check the [1214 hashes](docs/evidence/experiments/deepseek41-1214-spark-2026-12-15.md#artifact)
if you have older sidecars with the same names. The 105.8 GiB base
exceeds the 96 GiB GPU partition on the tested 128 GB N1X. Close other
memory-intensive applications before starting.

### 3. Start the server and ask a question

The launcher and project OpenCode configuration default to 1214 hVQ.
You can omit `-Profile` or use `ds41f` or `ds41f-1214-hVQ`.
Pass `-ReasoningEffort 90` on `run` only. The full profile name also works with older ZIPs.

```powershell
$hvq = 'ds41f-1214-hVQ'
.\ds4-n1x.ps1 start -Profile $hvq
.\ds4-n1x.ps1 status -Profile $hvq
.\ds4-n1x.ps1 run 'What is 17 + 25?' -Profile $hvq
```

Check that `status` reports `Ready` as `True` and that
[/v1/models](http://127.0.0.1:8081/v1/models) lists
`DeepSeek-V4.1-Flash-1214-hVQ`.
The first prompt can take longer while deferred weights load.
If startup fails, open the `ServerLog` path reported by `status`.

The source launcher enables [ExpertPager](native/windows/README.md#hvq-weight-paging)
by default for flat hVQ. It frees expert weights to leave room for other
apps and cached chats. To target 4 GiB of free GPU memory, add
`-GpuReserveMiB 4096` to the start command. The default is 3,584 MiB.
`status` reports combined GPU capacity, the reserve and the resulting
usage ceiling. To keep weights resident, use `-ExpertPager:$false`.

Use one local client and omit `-Context`. This profile serves one
sequence. The checkpoint allows up to 1,048,576 tokens, with practical
capacity limited by available memory.

### 4. Use OpenCode or run the local checks

Run `.\ds4-n1x.ps1 doctor` for read-only checks of the running profile,
model path, server, available RAM and project OpenCode settings. With no
server running it checks hVQ. Pass -Profile to inspect a different model.

OpenCode defaults to **524,288 context tokens (512K)** for hVQ and
8,192 output tokens. To change the context limit, edit `limit.context`
in `opencode.jsonc` and run `opencode reload` from the project directory.

[OpenCode](opencode.jsonc) uses `http://127.0.0.1:8081/v1`. For reasoning, replace `#none` with `#low`, `#medium`,
`#high` or `#max`. For the launcher, pass `-ReasoningEffort` on `run`.

```powershell
opencode run -m "ds4-hvq-n1x/DeepSeek-V4.1-Flash-1214-hVQ#none" "Say hello."
```

If OpenCode shows zero cached tokens, check the server log for
`[v41] KV reuse`. The [hVQ cache settings](native/windows/hvq-settings.md#opencode-prompt-caching)
explain which conversational prefixes survive a chat switch.

The built-in `test` checks the running server. The optional `bench` runs
8K retrieval, an exact resend and a 128-token prose request.

```powershell
.\ds4-n1x.ps1 test -Profile $hvq
.\ds4-n1x.ps1 bench -Profile $hvq
```

For accuracy and long-context retention, use the [ds4-bench quality
suites](docs/benchmarks/quality.md) with a running server. The source build's
`--suite loop` runs a 12-case screen across LiveBench Reasoning, MATH-500,
GPQA Diamond and RULER variable tracking. Use `--suite all` for the larger set.
To test [two-pass LoopCD](native/windows/hvq-settings.md#experimental-two-pass-loopcd),
add `-LoopPasses 2 -LoopCD 0.15` when starting the source-built server.
The default remains one pass. The [trained 1214 LoopLoRA
adapter](native/windows/hvq-settings.md#trained-looplora-for-1214)
uses layers 24–35 with three passes by default. Select it with `-LoopDir`
pointing to the extracted step-60 directory.

When finished, stop the server in the same PowerShell session.

```powershell
.\ds4-n1x.ps1 stop -Profile $hvq
```

## What you can do

<a id="so-what-can-i-do-with-this-software"></a>

- Connect OpenAI or Anthropic clients through the [HTTP API](#http-compatibility).
  The server returns tool calls for the client to execute.
- Use [chat templates](docs/serving/chat-templates.md), tool history and REPL turns.
- Reuse prompt prefixes, keep sessions in memory or restore disk checkpoints.
- Use multi-token prediction, separate draft models and media inputs where
  the [model and artifact](#supported-model-families) support them.
- Profile prefill and decode with [ds4-perf](docs/playbooks/profiling.md).

## Performance and release evidence

### RTX Spark N1X · Windows 11 ARM64 · 1214 hVQ

The [adaptive DSpark scheduler](docs/benchmarks/ds41-hvq-n1x-bench-2026-12-18/adaptive.md)
raised median decode **20.2%** on sampled text. Total HTTP time across
two passes of 44 requests fell from 120.11 to 110.87 seconds. Both
policies used BF16 expert prefill and the same server on AC.

| Automatic policy | Mixed tok/s | Arithmetic | Tool calls | General replies |
|---|---:|---:|---:|---:|
| Previous | 28.75 | 26.60 | 52.65 | 27.55 |
| Adaptive (default) | **34.40** | **32.95** | **55.95** | **30.90** |

Start with `.\ds4-n1x.ps1 start -Profile ds41f`. For a fixed width,
add `-DSparkVerify 3`. An [earlier trial](docs/benchmarks/ds41-hvq-n1x-bench-2026-12-18/decode.md#full-serving-results)
measured 37.40 tok/s with three proposals and 37.20 with two.
Changing width can change sampled replies.

### 1214 hVQ serving on N1X and GB10

| Host and automatic policy | 24,027-token prefill tok/s | Median decode tok/s | Mean arithmetic output tokens |
|---|---:|---:|---:|
| GB10 Linux, published default inferred | 1,828 | 43.70 | 75 |
| N1X Windows, previous | 1,303.8 | 28.75 | 20.0 |
| N1X Windows, adaptive | 1,368.4 | **34.40** | 20.8 |

N1X prefill is the mean of two retrievals per policy. The
[GB10 report](docs/evidence/experiments/deepseek41-1214-spark-2026-12-15.md#serving)
lists no fixed width. Its prompts and answer lengths differ. See the
[comparison limits](docs/benchmarks/ds41-hvq-n1x-bench-2026-12-18/gap.md)
before attributing the gap to hardware or Windows.

### Standalone ds4-bench on N1X

The [2K–64K sweep](docs/benchmarks/ds41-hvq-n1x-bench-2026-12-18/README.md)
uses raw book prefixes, no KV reuse and 128 greedy tokens per size.
It bypasses the sampled scheduler. Both Windows tables use a requested
GPU clock of 3,003 MHz. Actual clocks varied.

| Input | Prefill tok/s | Steady decode tok/s | First token | Total time |
|---|---:|---:|---:|---:|
| 2K | 648.98 | 30.04 | 3.16 s | 7.58 s |
| 4K | 850.38 | 28.34 | 4.82 s | 9.50 s |
| 8K | 1,036.10 | 26.68 | 7.91 s | 12.86 s |
| 16K | 1,166.52 | 31.60 | 14.05 s | 18.36 s |
| 32K | 1,207.55 | 25.20 | 27.14 s | 32.37 s |
| 64K | 1,222.83 | 24.90 | 53.59 s | 58.90 s |

The [earlier HTTP sweep](docs/benchmarks/ds41-hvq-n1x-1214-2026-12-16/dec17.md)
used chat formatting and different input lengths.

### How this compares with MiaAI’s single DGX Spark

[MiaAI’s SparkDash report](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark#performance-1-dgx-spark--official-sparkdash)
shows faster prefill on one GB10. At roughly 8K, MiaAI reports **2,145.2 tok/s**
and **4.11 s** to first token for 8,209 tokens. N1X measured **1,188.8 tok/s**
and **7.12 s** for 8,449 tokens. MiaAI’s separate single-stream prose test
reached **34.0 tok/s** with thinking enabled, temperature 1 and top-k 20.
Our greedy continuation at 8K reached **27.2 tok/s** with reasoning off.
Both use the 1214 checkpoint and DSpark. MiaAI runs TensorFold with
EXL3 at 1.55 bits per weight. The engines, quantization, prompts and sampling
differ, so these results cannot isolate a GPU or operating system effect.

### Startup and cached follow-ups

| N1X measurement | Result |
|---|---|
| [Server launch](docs/benchmarks/ds41-hvq-n1x-1214-2026-12-16/dec17.md) | 18.65 s from process launch to model discovery, before the first prompt |
| [Cached coding session](docs/benchmarks/ds41-hvq-n1x-1214-2026-12-16/attention-band.md) | Three follow-ups averaged 264 ms to first token |

See the [release checklist](docs/releases/v0.1.6-ds41f-1214-hvq-todo.md)
for remaining validation.

### Historical benchmarks

Upstream measured these workloads on DGX Spark GB10 unless a row names
another GPU. The links give the hardware, artifact, prompt and decoding
settings for each result. For Windows performance, use the
[N1X measurements](#performance-and-release-evidence) above.

<details>
<summary>Upstream prefill and decode rates in tokens per second</summary>

| Model / artifact | Prefill | Decode | Workload / evidence |
|---|---:|---:|---|
| Qwen3.8 Flash Next Q5, FP8 PLE | 1,323.1 | 28.93 | [2K–64K sweep, MTP 2](docs/benchmarks/performance.md#qwen) |
| Tencent Hy4-flash MXQ | 1,170.10 | 20.97 | [2K–64K incremental, MQ-Q5-Q8, Q8_0 DFly2 depth 2](docs/benchmarks/performance.md#hy4-flash-mxq) |
| NemoChonk-Flash 422B-A24B Preview hVQ | 1,486.97 | 37.63 | [2K–64K incremental, MTP 3, six frontiers](docs/benchmarks/performance.md#nemochonk-flash-preview-hvq) |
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
| Prism Bonsai 2 27B PQ2_0 | 1,023.3 | 17.50–18.00 | [2,140 + 64, RTX 4070 SUPER](docs/benchmarks/performance.md#bonsai) |

</details>

<details>
<summary>Historical Qwen, DeepSeek and GLM throughput charts</summary>

![Qwen3.8 Flash Next Q5 paired BF16 and FP8 PLE throughput](docs/benchmarks/qwen38/qwen38-ple-fp8-base.png)

*Qwen on one DGX Spark. [Results, conditions and raw evidence](docs/benchmarks/performance.md#qwen).*

![DeepSeek V4.1 Flash prefill and decode on one DGX Spark](docs/benchmarks/ds41-spark-64k-2026-10-13/throughput.png)

*DeepSeek-v4.1-Flash on one DGX Spark. [Results, conditions and raw evidence](docs/benchmarks/performance.md#deepseek-v41).*
*DeepSeek V4.1 Flash ported to ds4-dfm-rs by [JLFN](https://github.com/JLFN) ([#80](https://github.com/Baekpica/ds4-dfm-rs/pull/80)), using [YoungAi's VQ model artifacts](https://huggingface.co/wenzhouwu/YoungAi-DeepSeek-V4.1-Flash).*

![GLM-5.3 Flash VQ prefill and decode on one DGX Spark](docs/benchmarks/glm53-vq-spark-64k-19-layers-2026-10-19/throughput.png)

*GLM-5.3-Flash VQ on one DGX Spark. [Results, conditions and raw evidence](docs/benchmarks/performance.md#glm-53-flash-vq).*

</details>

The [performance guide](docs/benchmarks/performance.md#whole-model-examples) collects the raw
measurements. The [release ledgers](docs/README.md#release-ledgers) describe
what each release tested.

## Supported hardware and backends

| Platform | Build and scope |
|---|---|
| RTX Spark N1X, Windows 11 ARM64 | [Native CUDA 13.5 build](native/windows/README.md) and [hVQ settings](native/windows/hvq-settings.md) |
| Linux with CUDA | Build for the local GPU. See the [historical benchmarks](#historical-benchmarks) for earlier measurements. |
| macOS with Metal | Inherited build path. Verify each artifact on the target device. |
| CPU | Reference and debugging only. |

Budget memory for weights, active KV and scratch space together. Disk
checkpoints persist sessions. Live banks still need memory. Check
[available memory and existing model owners](docs/serving/host-memory-guard.md)
before starting another process.

### Build

On Windows, use the [RTX Spark N1X quick start](#quick-start). For Linux,
run the following commands from a shell with CUDA on the path.

The repository pins Rust 1.100.0, `rustfmt` and `clippy` in
[`rust-toolchain.toml`](rust-toolchain.toml). CUDA builds require the local
CUDA toolkit, C/C++ build tools and CMake (ds4-core builds libjpeg-turbo).

```sh
git clone --branch n1x https://github.com/mycall/ds4-hvq-n1x.git
cd ds4-hvq-n1x
make cuda-generic
```

| Target | Backend |
|---|---|
| `make cuda-generic` | Detected local NVIDIA GPU |
| `make cuda-spark` | CUDA `sm_121a` |
| `make cuda CUDA_ARCH=sm_N` | Explicit CUDA architecture |
| `make` on macOS | Inherited Metal backend |
| `make cpu` | CPU reference and diagnostics |

Production binaries are `ds4`, `ds4-server` and `ds4-bench`, all Rust hosts.
The `*-c` binaries and `ds4-eval` remain C behavior oracles.
The old `*-rs` names are compatibility aliases.

<a id="run-and-verify"></a>

### Run and verify on Linux

Models are downloaded separately. Use a [supported artifact](#model-zoo),
provide its template and required sidecars, and pass the first shard with `-m`.
For a named release such as ERNIE 5.5 hVQ, pass the directory containing
`release.json`.
This short text example uses a 2,048-token context. Select longer contexts and
additional features from the [family guide](docs/models/families.md).

```sh
MODEL=/path/to/supported-model-00001-of-000NN.gguf

./ds4-server --cuda -m "$MODEL" -c 2048 -n 128 \
  --host 127.0.0.1 --port 8000 --model-id local-model --no-update-check
```

Check discovery, runtime state and a real generation.

```sh
curl -s http://127.0.0.1:8000/v1/models
curl -s http://127.0.0.1:8000/v1/stats
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"local-model","messages":[{"role":"user","content":"Hello"}]}'
```

The production binaries' `--help` output is the authoritative flag
reference. Use `--check-config` to inspect requested, effective and qualified
settings as described in the [serving contract](docs/serving/contract.md#inspect).

<a id="weight-owner-and-worker"></a>
<a id="qwen-yarn-long-contexts"></a>

For shared weights and longer sessions, follow the
[owner/worker launch](docs/serving/contract.md#weight-owner-and-worker),
[Qwen cache and YaRN setup](docs/models/families.md#qwen-release-scope)
and [memory guard](docs/serving/host-memory-guard.md).

## Supported model families

<a id="model-zoo"></a>
For **RTX Spark N1X**, start with [DeepSeek V4.1 Flash 1214 hVQ](#deepseek-v41-flash-1214-hvq)
and the [Windows release checklist](docs/releases/v0.1.6-ds41f-1214-hvq-todo.md).
The [DeepSeek guide](docs/models/deepseek41-flash.md) covers its architecture.

<a id="experimental-deepseek-layer-looping-on-n1x"></a>

[Earlier Windows profiles and experimental runners](docs/evidence/experiments/n1x-legacy-profiles.md)
preserve the original launch, cache and layer-loop instructions.

The [Model Zoo](docs/models/artifacts.md) and the catalog below cover the
wider DwarfStar runtime. Each guide lists the tested platforms, context
limits and features for that exact artifact. A catalog entry alone does
not establish Windows N1X support.

<details>
<summary>LLM artifacts, architectures and runtime guides</summary>

Browse the [VQ collection](https://huggingface.co/collections/Baekpica/ds4-vq-for-dgx-spark)
and [mixed-quant collection](https://huggingface.co/collections/Baekpica/ds4-mxq-for-dgx-spark).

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
| NemoChonk-Flash 422B-A24B Preview | `nemochonk_vq` | [Baekpica hVQ](https://huggingface.co/Baekpica/NemoChonk-Flash-422B-A24B-Preview-VQ-GGUF) | [CUDA, GDP, DSA, Pixtral, serial MTP and text banks](docs/models/nemochonk-vq.md) |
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

</details>

<a id="qwen-release-scope"></a>
<a id="glm-53-flash-release-scope"></a>
<a id="k2-horizon-375b-release-scope"></a>

Detailed [Qwen](docs/models/families.md#qwen-release-scope),
[GLM](docs/models/families.md#glm-53-flash-release-scope) and
[K2](docs/models/families.md#k2-horizon-375b-release-scope) artifact and
release scopes live in the [model-family guide](docs/models/families.md).
See [generated capabilities](docs/serving/capabilities.md) for runtime options
and each artifact's test report for verified workloads.

### Video and audio generation

| Model | Format | Artifact | Runtime guide / scope |
|---|---|---|---|
| MiniMax-H3 | BF16 safetensors, FL2VA + Ref2VA | [Official checkpoint at 42ed227](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/42ed227ee7df40d41602854ae760620d6eb651fe) | [Experimental CUDA CLI and local video API](docs/models/minimax-h3/README.md); text, frame anchors and image/video/audio references |

MiniMax-H3 has separate experimental CUDA tools, `h3-rs` and `h3-server-rs`.
The selected download is **210.3 GB**. See the
[historical GB10 tests](docs/evidence/campaigns/2026-10/minimax-h3-validation-2026-10-26.md)
for frame counts, resolution, denoising steps and timings.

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

The [cache checks](docs/benchmarks/ds41-hvq-n1x-1214-2026-12-16/graph-reuse.md#idle-reclamation-and-client-labels)
show that different client labels can share a cached prefix.

MiniMax-H3 uses a separate [local video API](docs/models/minimax-h3/local-v1-contract.md).
See the [operator guide](docs/models/minimax-h3/api-usage.md) to create,
poll and download jobs under `/v1/videos`.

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

Rust validates the model catalog, renders prompts, schedules requests
and manages sessions and KV reuse. GGUF files stay memory-mapped.
The [native bridge](native/bridge/ds4_bridge.h) keeps device handles
inside the compute backend.
See [architecture](docs/architecture/runtime.md) and
[FFI rules](docs/architecture/ffi-contract.md).

## Documentation

| Guide | Use it for |
|---|---|
| [Windows 11 ARM64 build](native/windows/README.md) | Check CUDA 13.5, Visual Studio, Rust and runtime dependencies |
| [N1X hVQ settings](native/windows/hvq-settings.md) | Tune prefill, Engram reads, graph reuse and DSpark |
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

Follow the [Windows hVQ checklist](docs/releases/v0.1.6-ds41f-1214-hvq-todo.md)
for this branch. The [upstream v0.1.6 ledger](docs/releases/v0.1.6.md)
covers Gemma-4, Inkling-2 VQ, GLM hVQ derivatives, prefix reuse and
historical throughput changes. [Earlier ledgers](docs/README.md#release-ledgers)
cover the Rust baseline, shared Jinja templates and serving checks.

## Contributing

<a id="testing"></a>
<a id="repository-layout"></a>
<a id="design-philosophy"></a>
<a id="how-to-use-this-project"></a>

Start with [CONTRIBUTING.md](CONTRIBUTING.md) and [AGENTS.md](AGENTS.md).
The contribution guide owns the ordered host-parity checks and native gates.
The [architecture guide](docs/architecture/runtime.md) maps the crates.
Family additions need explicit artifact/state contracts. Inference changes
need correctness and measured prefill/decode evidence on the affected path.

## Lineage

<a id="motivations"></a>
<a id="why-this-repository-exists"></a>
<a id="ai-full-disclosure"></a>

```text
antirez/ds4 → Entrpi/ds4 → Baekpica/ds4 (DFM) → Baekpica/ds4-dfm-rs → mycall/ds4-hvq-n1x
```

The project follows useful open weights that fit personal and workstation
machines. It keeps model mechanics explicit and adds only the abstractions
shared by proven families. DFM refers to 독자 파운데이션 모델 (독파모).
The split preserves Git ancestry, authorship and the native backend.
[Project lineage](docs/architecture/lineage.md) records the exact refs and port policy.

Development uses coding-agent assistance, with humans owning scope, ideas,
testing and debugging. See the [development context](docs/architecture/lineage.md#development-context).

## License and acknowledgements

MIT. See [LICENSE](LICENSE). Existing notices are preserved. This project
builds on [antirez/ds4](https://github.com/antirez/ds4),
[Entrpi/ds4](https://github.com/Entrpi/ds4),
[Baekpica/ds4](https://github.com/Baekpica/ds4), and the engineering and
selected kernels of [llama.cpp](https://github.com/ggml-org/llama.cpp) / GGML.
The [MMQ vendor record](cuda/mmq/VENDOR.md) retains the upstream pin and notices.
