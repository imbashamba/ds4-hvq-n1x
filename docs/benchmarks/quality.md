# Quality benchmarks for ds4-server

Put `--suite` first. This mode sends one chat request at a time to the local
server on port 8081. It exercises the running model, including the selected
paging and loop settings. It never opens a second copy of the weights.
The original prompt sweep still runs in process. Its `--quality` flag selects
kernel precision.

## Quick start on Windows ARM64

Use a source build that lists `--suite` in `ds4-bench.exe --help`. The
`0.1.6-2-hVQ-n1x` release predates this option. In the repository root, run
the following once. The x64 Python environment supplies wheels for PyArrow
on Windows. The benchmark executable and inference server remain ARM64.

```powershell
uv venv --python cpython-3.13-windows-x86_64-none target/quality-py
$env:DS4_BENCH_PYTHON = (Resolve-Path target/quality-py/Scripts/python.exe).Path
uv pip install --python $env:DS4_BENCH_PYTHON -r speed-bench/quality-requirements.txt
$env:Path = "$env:CUDA_PATH/bin/arm64;$env:Path"
$bench = '.\target\n1x\ds4-bench.exe'
& $bench --suite loop --prepare
& $bench --suite loop --dry-run
```

The Rust host embeds [the runner](../../speed-bench/quality.py). In a new
shell set the three variables again. Alternatively, activate the environment
and use the default Python command. On Linux use Python 3.13 and the same
requirements. The runner also works directly through
`python speed-bench/quality.py --suite loop --help`.

Preparation downloads the requested public benchmark data and pinned
scorers or generator, verifies SHA-256 hashes and generates RULER prompts.
The tokenizer may fetch its vocabulary. No model weights are downloaded.
Use `--data DIR` to move the default `target/quality-data` cache. Keep the
same data, seed, limit and lengths for preparation and all runs.
`--dry-run` prints counts and a plan hash without contacting a server.

On N1X, start with the resident server stopped. Use the commands below
for a matched comparison with a current source build. Run each arm in
a fresh output directory. To restrict the retention check to 4K, add
`--lengths 4096` to each benchmark invocation.

```powershell
.\ds4-n1x.ps1 start -Profile ds41f
& $bench --suite loop --label stock --out target/quality-stock
.\ds4-n1x.ps1 stop -Profile ds41f

.\ds4-n1x.ps1 start -Profile ds41f -LoopPasses 2
& $bench --suite loop --label plain --out target/quality-plain
.\ds4-n1x.ps1 stop -Profile ds41f

.\ds4-n1x.ps1 start -Profile ds41f -LoopPasses 2 -LoopCD 0.15
& $bench --suite loop --label loopcd --out target/quality-loopcd
.\ds4-n1x.ps1 stop -Profile ds41f
```

`--label` only records the configuration. The [server startup
options](../../native/windows/hvq-settings.md#experimental-two-pass-loopcd)
control replay and guidance.
Check the server settings yourself and record the engine revision and model
hashes alongside the run. The plan hash covers the case IDs, prompt and
reference hashes, request settings and pinned inputs. Match this hash before
comparing scores. It excludes the label and port. The same server ID can
refer to different weights or runtime flags.

## N1X 1214 hVQ two-pass comparison

The Windows ARM64 pager build on RTX Spark N1X ran the same eight prompts
once per mode with `--suite loop --lengths 4096`, seed zero, greedy
sampling, automatic DSpark and no prompt hits. Each cell under a task
shows total completion tokens across two cases.

| Layers 15–18 | MATH-500 | GPQA Diamond | LiveBench | RULER 4K | Total tokens | Full credit |
|---|---:|---:|---:|---:|---:|---:|
| One pass | 2,211 | 3,072 | 1,942 | 339 | 7,564 | 5/8 |
| Two passes | 2,222 | 3,072 | 2,322 | 256 | 7,872 | 5/8 |
| Two passes + LoopCD 0.15 | 2,298 | 3,072 | 1,684 | 197 | 7,251 | 5/8 |

All modes solved the same five items. One math question and both GPQA
questions hit the 1,536-token limit at medium effort in every run.
RULER used no thinking and a 256-token limit. LoopCD saved 313 tokens
versus one pass (4.1% overall and 10.6% on the five completed answers).
The two LiveBench cases accounted for 258 tokens of the saving.
With only two cases per task and three capped replies, keep one pass
as the default. The screen does not establish a general quality gain.

All three modes restored a 2,178-token chat after switching away and back.
`DS41_ROLLBACK_CHECK=1` verified the restored rows during these checks.
The extra readbacks make these runs unsuitable for throughput comparisons.
The benchmark plan SHA-256 was
`7aa00162bbbcda277d58cfda970f004382bdd6d88c719b347ad77a088571da56`.
The server was built from `e87ab3ac` with the native replay changes,
executable SHA-256
`f4f99fddbdbaf316b8d8bf6f16a26f483a3f37c1d27f234208d359ba01c039be`.

## What runs

| Suite | Default selection | Scoring |
|---|---|---|
| `loop` | 12 cases, two each from MATH-500, GPQA Diamond, Web of Lies v2 and each of three RULER lengths | Short screen for the [loop review](../evidence/experiments/n1x-layer-loop-2026-11-30.md#standardized-benchmark-screens) |
| `math500` | All 500 [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500/tree/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be) problems | Boxed answer prompt and [Math-Verify](https://github.com/huggingface/Math-Verify) 0.9.0 with an isolated 30-second grading timeout |
| `livebench` | 150 [Reasoning](https://huggingface.co/datasets/livebench/reasoning/tree/6fc6498a5dfba553f69f4413feabade1f1a2d384) items active on 2024-11-25 | 50 each from Web of Lies v2, Spatial and Zebra Puzzle, with the [pinned task graders](https://github.com/LiveBench/LiveBench/tree/97747e5519c36b880ef415a474561e38f47b2131/v1/livebench/process_results/reasoning) |
| `gpqa` | 198 GPQA Diamond questions, one seeded permutation per item | [simple-evals](https://github.com/openai/simple-evals/blob/652c89d0ca9df547706735883097e9537d40dc47/gpqa_eval.py) prompt and answer extraction. A bare letter is insufficient. |
| `ruler` | Two [four-hop variable tracking](https://github.com/NVIDIA/RULER/blob/db43f92ff634bbce1c33d1fb15858aec4bba509a/scripts/data/synthetic/variable_tracking.py) prompts at each of 4K, 8K and 16K | Case-insensitive fraction of the five target names present, plus a separate full-credit count |
| `all` | 854 cases with the default lengths | Separate groups for each task and length |

These are local comparisons. RULER covers one task. LiveBench uses a frozen
historical snapshot. The loop preset uses fresh seeded samples and does not
reconstruct the prior hand-picked draws or reasoning-token budgets. A small
screen cannot establish an accuracy difference.

Use `--limit N` per task and per RULER length, and `--seed N` for selection,
choice order, generation and requests. The default seed is zero. RULER uses
NVIDIA's noise generator with one chain, four hops and cl100k_base. It sends
only the user prompt. Nominal lengths include the generator's 30-token
allowance. Check the actual server prompt counts. Explicit truncation or a
prompt below 75% of nominal length stops the run.

```powershell
& $bench --suite ruler --lengths 65536,131072 --limit 3 --seed 730057 --prepare
& $bench --suite ruler --lengths 65536,131072 --limit 3 --seed 730057 --out target/retention
```

Requests are greedy. Reasoning suites default to `--effort medium` with
1,536 output tokens. RULER disables reasoning and allows 256 tokens.
`--max-tokens` overrides the output cap. Use `--model-id` for a different
served ID, `--port` for a different local port and `--timeout` for the HTTP
timeout in seconds (default 1,800). For matched cache measurements use an
idle, freshly started server per arm. Review cache counts before comparing
timings.

## Retry answers that hit the output limit

After the first run completes, keep the same model, loop settings, suite,
seed, effort, lengths and sample limit. Set a higher output cap and use
a fresh directory. For example, for a full run capped at 4,096 tokens
with the default seed and effort, use the following command.

```powershell
& $bench --suite all --retry-capped target/quality-4096 --max-tokens 8192 --out target/retry-8192 --label retry8192
```

Use a build that lists `--retry-capped` in `--suite all --help`. With an
older binary, replace `& $bench` with `& $env:DS4_BENCH_PYTHON speed-bench/quality.py`
from this checkout. Add `--dry-run` to check the selection offline.

The runner checks the original plan and selects every response with
`finish_reason=length`, including any that received credit. It retries
each prompt from the beginning. The new summary scores only this subset.
Its `retry` section counts gains and losses of full credit relative to
the same cases in the original run. Keep the full-suite score separate.

## Results and recovery

- `manifest.json` records the plan, request settings, inputs and arm label.
- Each completed `row-*.json` contains the visible reply, score, finish reason,
  token usage, cache count when available and elapsed request time. Keep the
  data and replies local to avoid leaking benchmark material.
- `summary.json` appears after all selected requests complete. `score_pct`
  includes fractional scores. `full_credit` counts only perfect answers.
  Output-cap hits are counted separately and can still score.
- A failed request or grader stops the run. Repeat the identical command with
  `--resume` to reuse completed rows. Changing the manifest requires a fresh
  directory. Avoid concurrent writers and leave the server configuration
  unchanged. Resume cannot restore the previous live cache state.
