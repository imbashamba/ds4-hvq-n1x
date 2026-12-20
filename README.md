# DwarfStar for RTX Spark N1X

Run **DeepSeek V4.1 Flash 1214 hVQ** on Windows 11 ARM64 with a local
Rust server and native CUDA kernels. This fork of
[Baekpica/ds4-dfm-rs](https://github.com/Baekpica/ds4-dfm-rs) uses
`ds41f-1214-hVQ` as its N1X benchmark and setup baseline.

[Quick start](#quick-start) · [Windows prerequisites](native/windows/README.md) · [N1X performance](#performance-and-release-evidence) · [API](#http-compatibility) · [Documentation](docs/README.md)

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

The project defaults to 262,144 context tokens. To use more with hVQ, edit
its limit.context in opencode.jsonc and reopen OpenCode. Keep limit.output
modest (8,192 by default). A longer conversation can exhaust shared RAM
before reaching the configured limit. Close unused applications and compact
the chat early if available RAM approaches twice the reported prefill peak.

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

When finished, stop the server in the same PowerShell session.

```powershell
.\ds4-n1x.ps1 stop -Profile $hvq
```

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

## Supported hardware and backends

| Platform | Build and scope |
|---|---|
| RTX Spark N1X, Windows 11 ARM64 | [Native CUDA 13.5 build](native/windows/README.md) and [hVQ settings](native/windows/hvq-settings.md) |
| DGX Spark GB10, Linux | Upstream CUDA reference for the [archived results](docs/benchmarks/performance.md#whole-model-examples) |
| Other CUDA GPUs, macOS Metal and CPU | Inherited build paths. Verify the artifact and workload on the target device. |

<details>
<summary>Linux, macOS and CPU build targets</summary>

The repository pins Rust 1.100.0, `rustfmt` and `clippy` in
[`rust-toolchain.toml`](rust-toolchain.toml). CUDA builds require the local
CUDA toolkit, C/C++ build tools and CMake (ds4-core builds libjpeg-turbo).

```sh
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

### Run and verify on Linux

Models are downloaded separately. Use a [supported artifact](docs/models/artifacts.md),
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

</details>

## Supported model families

<a id="model-zoo"></a>
<a id="qwen-release-scope"></a>
<a id="glm-53-flash-release-scope"></a>
<a id="k2-horizon-375b-release-scope"></a>
<a id="experimental-deepseek-layer-looping-on-n1x"></a>
<a id="so-what-can-i-do-with-this-software"></a>

- [DeepSeek V4.1 Flash](docs/models/deepseek41-flash.md) covers the native 1214 hVQ path and model architecture.
- The [Model Zoo](docs/models/artifacts.md) lists other artifacts, including Qwen, GLM and MiniMax-H3, with their platform-specific limits.
- [Earlier Windows profiles and experimental runners](docs/evidence/experiments/n1x-legacy-profiles.md) preserve the original launch, cache and layer-loop instructions.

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

The server formats tool calls for the client to execute.
The [cache checks](docs/benchmarks/ds41-hvq-n1x-1214-2026-12-16/graph-reuse.md#idle-reclamation-and-client-labels)
show that different client labels can share a cached prefix.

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

Rust manages model loading, request scheduling, sessions and KV reuse.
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
for this branch and the [v0.1.6 ledger](docs/releases/v0.1.6.md) for the upstream release.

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
