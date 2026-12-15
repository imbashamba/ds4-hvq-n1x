# Qwen3.8 Flash Next recurrent depth on N1X

Experimental Windows ARM64 path for the W4A16 AutoRound hybrid and DFlash2.
The adapter runs in the patched llama.cpp graph. The default stays at one pass.
The [earlier N1X results](../evidence/experiments/n1x-layer-loop-2026-11-30.md)
tested a different loop over layers 16–19.

## Prepare once

Build the native runtime and [prepare the stock GGUF pair](../../README.md)
first. The loop converter needs Python 3.11+, NumPy and the pinned gguf-py from
the build. It checks the SHA-256 of each published adapter before conversion.
Run from the repository root.

```powershell
$dir = "target/qfn-loop"
hf download sliderforthewin/Looped-Qwen3.8-Flash-Next `
  --revision c707de020992f96d20171addb696cf5a1b5938a2 `
  --include "mlx/default_t[23]/loop_adapter_mlx.*" --local-dir $dir
if ($LASTEXITCODE) { throw "Adapter download failed" }
python native/windows/prepare-qwen38fn-loop.py $dir --passes 2
python native/windows/prepare-qwen38fn-loop.py $dir --passes 3
```

T4 requires folding the raw checkpoint with the publisher's script. Use
the stock converter Python with PyTorch and safetensors. The three observed
nonzero pass and remaining-pass slots allow three extra visits. The published
T2/T3 files cannot be extended by copying their last visit.

```powershell
git clone https://github.com/jasontitus/loopedqwen-next target/qfn-ref
git -C target/qfn-ref checkout --detach 00fbcb878cb99119cfd39672d380fdee4a91664e
hf download sliderforthewin/Looped-Qwen3.8-Flash-Next ckpt_final.safetensors `
  --revision c707de020992f96d20171addb696cf5a1b5938a2 --local-dir $dir
if ($LASTEXITCODE) { throw "Checkpoint download failed" }
python native/windows/prepare-qwen38fn-loop.py $dir --passes 4
```

The T2, T3 and T4 FP32 GGUF files use 249, 296 and 343 MiB. Each server
loads one adapter. All depths share the same base model on disk.

## Serve

```powershell
.\ds4-n1x.ps1 start -Profile qwen38fn-best -LoopPasses auto -Context 32768
```

Stop the server before changing the launch settings. Use `-LoopDir` to point to
another directory containing the matching `loop-tN.gguf`.

| `-LoopPasses` | Direct | Thinking |
|---|---:|---:|
| 1 (default) | 1 | 1 |
| 2 | 2 | 2 |
| 3 | 3 | 3 |
| 4 | 4 | 4 |
| auto | 1 | 2 |
| auto3 | 1 | 3 |
| auto4 | 1 | 4 |

Automatic mode uses the chat template's thinking setting, including
`chat_template_kwargs.enable_thinking` and `reasoning_effort: "none"`.
Plain completions default to one pass. Automatic mode reserves the larger
graph, requires one slot, disables the shared prompt cache and clears slot
history when the depth changes. Keep `-LoopCD 0` for the released behavior.
Use `-LoopCD 0.15` for a separate first-exit contrast experiment.
Use `-MtpMode off` to isolate recurrence from DFlash2.

## What to verify

The [pre-folded weights](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-Flash-Next/tree/c707de020992f96d20171addb696cf5a1b5938a2/mlx)
condition each extra pass on the original layer-16 input and previous layer-31
exit. The mixer reads that same exit before every repeated layer. LoRA applies
on extra visits to 16–31 and on 32–39. Gated DeltaNet value heads are permuted
like the W4 converter. Each visit uses its own recurrent, index and attention
state. The learned DFlash2 bridges consume the contracted outputs of 25, 35
and 45, taking 25 from the final visit.

Run the adapter checks against the [reference](https://github.com/jasontitus/loopedqwen-next/tree/00fbcb878cb99119cfd39672d380fdee4a91664e)
with the native smoke build and the reference checkout above. These use two
synthetic rows without base weights. Omit `--passes 2 3 4` to test T2/T3 alone.

```powershell
.\native\windows\build.ps1 -GgufServerOnly -Smoke
python native/windows/test_qwen38fn_loop.py target/qfn-loop target/qfn-ref --passes 2 3 4
python native/windows/test_qwen38fn_loop.py target/qfn-loop target/qfn-ref --passes 2 3 4 --cuda
```

Before promotion, compare cold and reused prompts at 8K and 32K, alternate
direct and thinking requests, and compare each automatic route with a fresh
fixed-depth server. Check DFlash2 off/on, acceptance, cache rollback, answer
quality, output length, time to first token, total time and peak memory.
Track direct coding separately from reasoning.

## N1X smoke test, 2026-12-14

One stock run followed by one T2 run on the prepared W4A16 hybrid. Both used
one slot, 32,768 context, thinking on, greedy decoding, 24,576 output tokens,
DFlash2 off and LoopCD zero. Request time excludes loading. Both runs reused
0, 42, 42 and 42 prompt tokens in order. All eight answers stopped naturally
and matched the expected boxed integer.

| AIME 2025 index | Answer | Stock tokens | T2 tokens | Stock seconds | T2 seconds |
|---|---:|---:|---:|---:|---:|
| 19 | 106 | 2,559 | 1,678 | 116.84 | 103.78 |
| 5 | 279 | 5,868 | 3,950 | 267.41 | 251.02 |
| 25 | 907 | 5,497 | 4,090 | 265.00 | 263.88 |
| 12 | 510 | 19,849 | 5,447 | 984.17 | 351.15 |
| Total | | 33,773 | 15,165 | 1,633.42 | 969.83 |

We selected [MathArena problems](https://huggingface.co/datasets/MathArena/aime_2025)
using [earlier paired results](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next/tree/9e1acb67fc6909cb568a539173da19e24df133e8/eval_flash_full)
to probe shorter reasoning, a regression and a cap hit. Geometry alone
accounted for 95% of time saved. This small, selected sample leaves the
[published accuracy gains](https://blog.tiltastech.com/projects/looped-qwen38-flash-next-recurrent-depth/)
and typical speedup unverified.
