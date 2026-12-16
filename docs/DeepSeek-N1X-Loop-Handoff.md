# Test the trained DeepSeek 1017 loop on RTX Spark N1X

## Assignment

Implement an opt-in two-pass loop in **mycall/ds4-dfm-rs**. Does it solve more
tasks within **120 seconds** than stock on **one 128 GB RTX Spark N1X**?
Measure whether the second pass adds value beyond the trained LoRAs alone.

Use **native Windows ARM64, CUDA and the existing six Unsloth DeepSeek-V4.1-Flash-1017
UD-IQ2_XXS Dynamic v3.1 GGUF shards** throughout. Reuse the mmap-backed weights,
Engram configuration, Rust CLI and native GGUF HTTP endpoint. Keep stock as
the serving default. A measured loss is a valid result.

Read [AGENTS.md](../AGENTS.md) and its task-specific references first.
Start a topic branch from the current `n1x`. Record the starting SHA and existing
changes. This handoff was reviewed at `cd773754f1a99d846f17f799f06bb10235a94b7c`.
Keep weights and raw runs outside Git.

## N1X implementation path

| Start here | Use it for |
|---|---|
| [Launcher](../ds4-n1x.ps1), [Rust GGUF host](../crates/ds4-core/src/n1x_gguf.rs), [CLI bridge](../native/windows/ds41_gguf.cpp), [HTTP entry](../native/windows/ds41_http.cpp) | Follow `-Profile ds41f-1017 -Backend cuda` through both entry points. Keep host policy in Rust. The YoungAi VQ loader is a separate path. |
| [Source pin and patches](../native/windows/update-llama-source.ps1), [GGUF build](../native/windows/build-gguf.ps1), [Windows build](../native/windows/build.ps1) | Reproduce llama.cpp `244640b7f26e2a7301b27a24edc4f7feaf97d52f` with CUDA `121a`. Carry changes to `src/models/deepseek41.cpp` in the tracked patch sequence. |
| [Layer mapping](../native/windows/ds41-layer-loop.patch), [depth](../native/windows/ds41-loop-depth.patch), [expert cache](../native/windows/ds41-loop-expert-cache.patch), [range parser](../native/windows/layer_loop.rs) | Preserve logical visits, physical weight sharing and visit-specific history. |
| [Layer-copy fixture](../native/windows/test_layer_loop.py), [patch tests](../native/windows/test_llama_upgrade.py), [HTTP scorer](../native/windows/eval-layer-loop.py), [HTTP smoke](../native/windows/smoke-http.py), [prior review](../loop-review.md) | Reuse the controls, cold replay and tool streaming checks. Earlier 15–18 results used untrained replay. |

## Establish the controls

Check `nvcc --version`, `nvidia-smi`, ownership and memory before building or
loading. Use one model owner and one GPU job at a time. Preserve other servers,
the 2 GiB resident Windows memory floor and existing clock policy. Run on AC. Record
the OEM power mode, driver, busy clocks, toolchain, DLL hashes, shard identities,
Engram settings, context and actual expert cache allocation.

Resolve `$model` to the launcher's first UD-IQ2_XXS shard and verify all six
parts. Build with `.\native\windows\build.ps1 -Smoke -UnslothModel $model`.
Capture fixed token IDs and logits before changing the graph. Use fresh
PowerShell processes with loop settings cleared for stock. For bare replay set
`$env:DS4_N1X_LOOP_LAYERS = '24-35'` and `$env:DS4_N1X_LOOP_REPEATS = '1'`
before startup. One extra visit means 52 block executions per token.

## Load the pinned adapter

Use [v41-000060](https://huggingface.co/sliderforthewin/Looped-DeepSeek-V4.1-Flash/tree/051c1fc10cc57c3e1d75897763baddb9cf25f196/checkpoints/v41-000060)
at revision `051c1fc10cc57c3e1d75897763baddb9cf25f196`, directory
`checkpoints/v41-000060/`. The [release guidance](https://huggingface.co/sliderforthewin/Looped-DeepSeek-V4.1-Flash)
supersedes [r5a-000250](https://huggingface.co/sliderforthewin/Looped-DeepSeek-V4.1-Flash/tree/fd4a69459657a8198257ce1c171ab2e52b606562/checkpoints/r5a-000250).
Keep that earlier pin for historical reproduction only.

- Validate `loop.json`, both `adapter_config.json` files and the three
  manifest SHA-256 digests. Verify FP32 tensor names, shapes and counts in
  `entry.safetensors` (8), `core/adapter.safetensors` (360) and
  `coda/adapter.safetensors` (60). The export omits base identity. Check the
  local 1017 shard manifest and target geometry independently.
- Select **two passes, LoopCD weight 0** for the primary candidate. The export
  records `passes=3` and contains two re-entry transforms. Use `entry.p1`
  for the single extra visit. Leave three-pass experiments out of this comparison.
- Forward the operator's adapter selection through PowerShell to both hosts.
  Reject conflicting depth or range settings. Log checkpoint digest, mode,
  physical range, passes, applied layers and effective LoopCD per request.
  Ordinary one-pass execution with the adapter loaded must follow stock.
  Enable C and D only as explicit diagnostics.

## Six matched configurations

Use the same CUDA build and UD-IQ2_XXS files throughout. C–F use the same
adapter. Hold thinking on for the scored comparison.

| Arm | Passes | LoRA placement | Input to second pass | LoopCD |
|---|---:|---|---|---:|
| A · Stock | 1 | None | — | 0 |
| B · Bare replay | 2 | None | First-pass output directly | 0 |
| C · Single-pass LoRA | 1 | Sole core pass and coda | — | 0 |
| D · Anchor-only | 2 | Second core pass and coda | Learned entry with first-pass feedback blocked | 0 |
| E · Trained loop | 2 | Second core pass and coda | Full learned entry | 0 |
| F · Trained loop with LoopCD | 2 | Same as E | Same as E | 0.3 |

**E versus A** answers the deployment question. Compare B with A for bare
replay cost, C with A for LoRA alone, E with C for the value of paying for
a second pass, E with D for feedback, and F with E for LoopCD.

The [independent experiment](https://www.reddit.com/r/LocalLLM/comments/1yecfbz/looped_deepseekv41flash_is_unfortunately/)
motivates D and the tool tests. Use the author's [matched controls](https://github.com/jasontitus/dsv41-loop-eval/tree/7fab1072b7318644b75b921ade3d52e3addba561)
for implementation. Neither source measures this N1X artifact.

## Implement and qualify prefill and decode

1. **Preserve the anchor.** Run blocks 0–23 once. Save the four 5,120-wide
   residual streams and block 23 pre-mix. In D–F run 24–35 unchanged first.
   Re-enter with the anchor pre-mix and the rank-128 [entry transform](https://github.com/jasontitus/dsv41-loop-eval/blob/7fab1072b7318644b75b921ade3d52e3addba561/vllm_loop/dsv41_loop/math_ops.py#L25-L99).
   For [D only](https://github.com/jasontitus/dsv41-loop-eval/blob/7fab1072b7318644b75b921ade3d52e3addba561/vllm_loop/dsv41_loop/math_ops.py#L258-L272),
   zero `gs` and `a[:5120, :]` in memory. Keep `gm` and the anchor half of
   `a` (`delta_rms_match=false`).
   Perturb the first-pass output in the fixture. D's entry must stay fixed
   while E's responds. Verify both visits actually run.
2. **Apply the trained weights.** Follow the [pass and coda schedule](https://github.com/jasontitus/dsv41-loop-eval/blob/7fab1072b7318644b75b921ade3d52e3addba561/vllm_loop/dsv41_loop/plugin.py#L580-L681).
   The core is 24–35 inclusive. Run 36–39 once. Apply coda LoRA to **36–37 only**.
   Leave 38–39 frozen. Check rank 16, scale 2, query/KV normalization
   and rotation boundaries, all eight grouped output slices, output projection
   and shared-expert gate/up/down. Route each visit independently over shared
   physical experts. In F, before block 36, RMS-match `last + 0.3 × (last − previous)`
   to `last` per stream. Carry the last pre-mix into 36. Suppress LoopCD for
   thinking-off requests and test that override.
3. **Protect history.** Give each visit its own raw sliding-window KV at the
   original positions. Share compressed banks produced before the loop.
   Blocks 24, 28 and 32 select positions from each pass's queries. Check
   chunking, prefill trimming, CUDA graph replay, restore and rollback.
   Key reusable state by adapter content, control, schedule and effective
   LoopCD settings. Incompatible prefixes must miss or be rejected.
4. **Verify before timing.** Extend the tiny GGUF fixture with deterministic
   nonzero tensors. Compare entry, projection deltas, second-pass KV and
   selections, exit and logits against an independent calculation. The
   [older oracle](https://github.com/iamwavecut/ninfer-all/blob/009f86c484dd9d476e5b521b500a85e8d0a31fb8/tools/reference/deepseek_v41_loop.py)
   needs the new coda mask and controls. Reject corrupt exports. Check ordinary
   one-pass identity with the sidecar loaded, C separately, and B against
   explicit layer copies. A zeroed entry alone does not reproduce B.
5. **Check the real GGUF.** Exercise CLI and HTTP, full versus split prefill,
   and cold versus cached continuation across the 256-token window. For
   rounding changes, measure [numerical variability](playbooks/numerical-validation.md)
   on this N1X using an existing configuration change. Compare frontier KL,
   teacher-forced NLL and top-1 for equivalent paths. Score the intended
   model changes on tasks.

## Decide whether the loop earns its cost

Before running A–F, freeze item IDs, scorers, template, tokenizer, seeds,
sampler, thinking and output budgets, cache policy and power mode. Choose
`$context` to fit the prompts and output budget. Start with this stock baseline.

```powershell
.\ds4-n1x.ps1 start -Profile ds41f-1017 -Backend cuda -MaxSeqs 1 -Context $context -MtpMode off
```

Run all six with those settings. Repeat in reverse order with fresh processes
and save each log before relaunch. Verify the PID, model, effective mode and
drafting status. Separate cold requests from cached continuations.

| Workload | Score separately |
|---|---|
| Coding | Run reproducible held-out problems against executable tests in an isolated client harness. |
| Reasoning | Use fresh, independently graded items. Keep the [six historical tasks](evidence/experiments/n1x-layer-loop-2026-11-30.md) as smoke checks. |
| Agent and tool use | Test required lookup, prescribed final call, no-call and multi-turn tasks. Include a [short first turn with tools](https://github.com/jasontitus/dsv41-loop-eval/issues/3). Use [native OpenAI tools and DSML](https://github.com/jasontitus/dsv41-loop-eval/pull/6), verify thinking is active and return fixture results as `role=tool` from the client. The server never executes tools. |

- **Primary outcome.** Count correct, usable answers delivered within 120 s
  from submission, including all turns of an agent task. Score the deadline
  without aborting generation. Report natural completion accuracy, late
  successes, cap hits and unknown outcomes separately. Keep incomplete pairs.
- **Reliability.** Record paired wins and losses, repeat ranges, tool calls,
  repeated calls, stalls before calls, unclosed thinking, leaked reasoning,
  invalid JSON and empty answers. Fewer tokens or steps alone cannot establish a win.
- **N1X cost.** Divide correct completions by total task hours, including
  failures. Report startup separately. Record time to first token, latency, token counts,
  fixed-token prefill and decode rates, peak memory and KV growth. Split
  [expert reads](evidence/experiments/n1x-1017-ssd.md) by phase. Record SSD
  bytes per generated token, cache hit rates and actual bank sizes. Label
  process I/O separately from measured expert reads.
- **DSpark follow-up.** After plain-target checks, compare A and E with
  `-MaxSeqs 3 -Context 250000 -MtpMode on -MtpDraft 3`, one active chat and
  the same [1017 Q8_0 drafter](knowledge/speculation/dspark.md). Verify the
  0.55 cutoff in the log. Check taps at physical blocks 37–39, accepted
  prefixes, rejected drafts, rollback and continuations against each arm's
  plain target at the same slot count and context. Record accepted tokens,
  active cache settings and wall time. Qualify only the paths exercised.

Keep the feature opt-in. State whether any gain survives stock variability,
the single-pass control and tool reliability checks. Deliver base and patch
IDs, exact PowerShell commands, artifact hashes, numerical checks, raw paired
rows and a conclusion scoped to this N1X and UD-IQ2_XXS. If hardware or weights
are unavailable, finish portable fixtures and buildable changes, list unmeasured
checks and provide the remaining hardware commands.
