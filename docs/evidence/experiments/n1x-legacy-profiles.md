# Earlier Windows N1X profiles and experimental runners

These notes preserve profile-specific commands, tuning history and measurements.
For the current 1214 hVQ baseline use the [Quick start](../../../README.md#quick-start).
The multi-slot settings and llama.cpp server below apply to older profiles.

## Older 1017 Unsloth GGUF profile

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

## Older 1214 STC profiles

The experimental [1214 STC profiles](../../../native/windows/stc/README.md) read
OhRats STC2 2.19 (`ds41f-1214-2.19`) and STC-1.5
(`ds41f-1214`) directly. Both default to one text sequence with 262,144
positions and three embedded DSpark proposals. Replies can use the
remaining context unless the client or launcher sets a limit. Both support
[OpenAI function calls](../../../native/windows/stc/README.md#function-calls).
Use the 1017 profile for multiple slots. Compare
[one and three clients on the same Rust source](../../../docs/evidence/experiments/n1x-1017-vs-1214.md).
See the
[N1X measurements and per-profile defaults](../../../native/windows/stc/README.md#n1x-cuda-changes-for-both-1214-profiles).

```powershell
.\ds4-n1x.ps1 build -Profile ds41f-1214-2.19
.\ds4-n1x.ps1 start -Profile ds41f-1214-2.19
.\ds4-n1x.ps1 status -Profile ds41f-1214-2.19
.\ds4-n1x.ps1 stop -Profile ds41f-1214-2.19
.\ds4-n1x.ps1 bench -Profile ds41f-1214-2.19
```

Plain `status` and `stop` detect the active N1X server from this checkout.
Pass `-Profile` to target a specific server. To change the startup default,
stop the server first, then verify the new effort in `status`.

```powershell
.\ds4-n1x.ps1 stop
.\ds4-n1x.ps1 start -Profile ds41f-1214-2.19 -ReasoningEffort 90
.\ds4-n1x.ps1 status
```

Both 1214 STC profiles default to High reasoning (75). Change effort per
request with an OpenCode variant or the API's `reasoning_effort`.
Omit the variant to use the server default. See the
[1214 reasoning controls](../../../native/windows/stc/README.md#reasoning-controls).

```powershell
$model = 'ds4-drm-rs/DeepSeek-V4.1-Flash-1214-STC2-2.19'
opencode run -m "$model#none" "Say hello."
opencode run --thinking -m "$model#high" "What is 17 + 25?"
```

## Older 1017 OpenCode server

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
prompt can [share expert reads across up to four microbatches](../../../docs/evidence/experiments/n1x-1017-ssd.md#four-tile-prefill).
Regular sweeps use up to 8,192 rows, or two tiles beyond 16,384 cached
tokens. With the adaptive cache and 1017 Q8_0 sidecar, the server reserves
one more tile to [share reads across a checkpoint](../../../docs/evidence/experiments/n1x-1017-ssd.md#checkpoint-sweep)
for prompts up to 24,576 tokens. Both models still compute at most 2,048
rows at once. Set `$env:DS4_N1X_CHECKPOINT_SWEEP = '0'` to keep separate
checkpoint passes. Set `$env:DS4_N1X_SWEEP_TILES = '2'` before
startup to use pairs throughout. Set `$env:DS4_N1X_LAYER_SWEEP = '0'` to disable
sharing or `'1'` to request it at other slot counts with the same 2,048-row cap.
Route tracing and live prompt slicing disable pairing. No GGUF conversion is needed.

With the 1017 Q8_0 DSpark sidecar and layer sweeps enabled, DeepSeek also
[skips decoder feed-forward rows](../../../docs/evidence/experiments/n1x-1017-ssd.md#decoder-row-pruning)
that cannot affect the next checkpoint or answer. When an entire tile expires,
it [skips later attention layers](../../../docs/evidence/experiments/n1x-1017-ssd.md#expired-attention)
after writing the last required keys. Set `$env:DS4_N1X_TRIM_ATTN = '0'` before
startup to keep all attention layers or `$env:DS4_N1X_DECODER_ROWS = '0'` to
disable both optimizations.

During long prefill, the N1X [compact attention path](../../../docs/evidence/experiments/n1x-1017-ssd.md#compact-sparse-attention)
passes selected row IDs directly to CUDA. It requires at least 32,768
compressed keys and 256 queries in one stream. Set
`$env:DS4_N1X_COMPACT_ATTN = '0'` before startup to use the original masks.
Serving leaves GPU clocks unchanged.

On the default three-slot `ds41f-1017` profile, the direct SSD reader can also
[read one expert ahead](../../../docs/evidence/experiments/n1x-1017-ssd.md#next-layer-expert-reads)
during decode. It uses about 16 MiB more pinned host memory. The log reports
`reused predicted expert read` on the first hit. Set
`$env:DS4_N1X_PREDICT_EXPERTS = '0'` before startup to disable read-ahead.

The reader can [start the next prediction](../../../docs/evidence/experiments/n1x-1017-ssd.md#overlap-the-last-confirmed-read)
while the last confirmed read finishes. Set
`$env:DS4_N1X_OVERLAP_READS = '0'` to wait for that upload before predicting.

With read-ahead and adaptive caching active, the server can
[start gate and up projections](../../../docs/evidence/experiments/n1x-1017-ssd.md#early-gate-launch)
while the host waits for down weights. The first use logs
`launched gate/up before down read completion`. Set
`$env:DS4_N1X_EARLY_GATE = '0'` before startup to disable this scheduling change.

The default three-slot `ds41f-1017` profile can use a [57.25 GiB expert cache](../../../docs/evidence/experiments/n1x-1017-ssd.md#ssd-waits-and-a-fourth-cache-level)
on the balanced 1017 UD-IQ2_XXS layout with at least 85.25 GiB of dedicated
GPU memory free at cache allocation. With at least 82 GiB free, the
[54 GiB ceiling](../../../docs/evidence/experiments/n1x-1017-ssd.md#adaptive-expert-cache)
remains available. Set `$env:DS4_N1X_EXTRA_BANKS = '0'` to keep that ceiling.
The monitor checks once a second. At 4 GiB free or less it releases one
3.25 GiB step, down to 47.5 GiB. Five consecutive checks with at least
8 GiB free allow one step back up. Changes wait for a batch boundary.
The log reports `adaptive expert cache` when active. Set
`$env:DS4_N1X_ADAPTIVE_CACHE = '0'` to restore prior automatic sizing.
An explicit `LLAMA_ARG_MOE_CACHE_MIB` stays fixed.

For the 1017 UD-IQ2_XXS layout, the adaptive cache gives more slots to
expert groups where a miss costs more reads. This [reduced decode time
by 2.2–2.7%](../../../docs/evidence/experiments/n1x-1017-ssd.md#expert-bank-allocation)
on two long conversations. Set `$env:DS4_N1X_BANK_BALANCE = '0'` before
startup to restore proportional allocation while keeping automatic resizing.

For long prompts on N1X, the following opt-in configuration
shares more expert reads across prompt rows. The wider batch uses more
scratch and can change generated text.
The [Eco Silent measurements](../../../docs/evidence/experiments/n1x-1017-ssd.md#long-conversations)
cover a 9,113-token prompt and a cached continuation. See the [optimization queue](../../../docs/releases/v0.1.6-ds41f-1214-hvq-todo.md).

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

DSpark uses a [confidence cutoff of 0.55](../../../docs/evidence/experiments/n1x-1017-ssd.md#dspark-confidence).
Set `$env:LLAMA_ARG_SPEC_DRAFT_P_MIN = '0'` before launch to keep all proposals.
Above 16,384 index keys, the N1X CUDA profile shares the candidate mask
and skips fully hidden tiles by default. This favors [long-context decode](../../../docs/evidence/experiments/n1x-1017-ssd.md#candidate-mask-checkpoint).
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
See the [N1X cache measurements](../../../docs/benchmarks/n1x-cache-policies.md) for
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

The optional [Flash Next v3.1 loop adapter](../../../docs/models/qwen38fn-loop.md)
adds two to four passes and single-slot automatic routing
to the N1X server. Stock remains the default. Full-model qualification is pending.

On the N1X CUDA endpoint, `DS4_N1X_PREFILL_ROWS` sets the microbatch row
ceiling (default 2048). Wider batches can reduce expert reads and require
more GPU scratch. `DS4_N1X_PREFILL_TARGET_MS` opts into live prompt slicing
when another text request can finish or is decoding. Choose the ceiling
alongside the context and expert-cache budgets. [N1X prefill measurements and settings](../../../docs/benchmarks/n1x-prefill-2026-11-28/README.md) and [two-chat and long-answer configurations](../../../docs/benchmarks/n1x-prefill-2026-11-28/concurrent-and-decode.md)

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

## Native Varloop text runner on N1X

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

## Experimental DeepSeek layer looping on N1X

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
server. [Cache size, context and depth measurements](../../../docs/benchmarks/n1x-cache-policies.md#repeated-deepseek-layers-and-active-context)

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
