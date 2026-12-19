# Windows hVQ launcher and decode kernel trials

This kernel comparison uses the previous automatic scheduler. See the
[current launcher comparison](adaptive.md) for sampled text.

## Launcher settings for this comparison

On this N1X, `./ds4-n1x.ps1 start -Profile ds41f` launched the native
CUDA server with `DeepSeek-V4.1-Flash-1214-hVQ`, its sibling Engram
directory and vision sidecar, automatic MTP, a 110,000 MB budget and a
2 GiB memory floor. The server reported one active sequence, exact
prefix reuse, no disk KV, eager residency and the embedded five-token
drafter with automatic verification. All four launcher HTTP checks
passed with at least 6.84 GiB available. The test server was stopped.

Before the kernel trial, the child environment matched the [benchmark settings](windows-settings.json)
on all 17 explicit entries. The engine uses 2,048 rows when
`DS41_N1X_CHUNK` is unset. The launcher also supplied a 60-second idle
timeout for reusable graphs. This checks the active configuration.
A short question need not use every long-prompt kernel or trigger
graph reuse. Recheck the settings and override behavior without a model
with `pwsh -NoProfile -File native/windows/test-hvq-launch.ps1`.

| Feature | Effective default |
|---|---|
| Model load | Two direct reads and eager weight residency |
| Engram | Asynchronous reads, four readers per shard and prefetch |
| Prompt processing | Flat BF16 VQ, packed MMA scratch and query buffer reuse |
| Verification | Automatic DSpark, capture recovery for greedy text, VQ staging and grouping |
| Repeated requests | Guarded graph reuse, copy retry and suffix matching when eligible |

The original server SHA-256 was
`e1472f81938e25643eead29bf8f3c2d96eded16d2827c90b3ea9f14658639888`.
The [earlier Q4_K stage trial](q4k.md) remains opt-in in source. It uses a separate switch from the pipeline.

After installing the tested server, the same launch passed the four
HTTP checks and both additional 128-token greedy sequences matched the
original control. All 21 settings matched including the native chunk
limit and both new defaults. Other installations need to rebuild the
server for these two settings to take effect. To reproduce the control,
set both `DS41_N1X_Q4K_PIPE` and `DS41_N1X_FP8_PAIR` to `0` before a
fresh launch. Either can also be disabled independently.

### Changing expert prefill precision

Use these process environment variables before a fresh start. A
running server keeps its original settings. There is no precision
argument on `ds4-n1x.ps1`.

| Prefill | `DS41_N1X_STREAM_VQ` | `DS4_DS41_VQ_FP8` |
|---|---:|---:|
| Default flat BF16 | 0 | 0 |
| Aligned BF16 control | 1 | 0 |
| FP8 on eligible aligned layers | 1 | 1 |

Compare the last two rows to hold the layout constant. The [prior
precision trial](../ds41-hvq-n1x-1214-2026-12-16/serving.md) changed
some generated text. The packed conversion below handles weights
already stored in FP8 and keeps the prefill precision unchanged.

## Full serving results

**The Windows 1214 hVQ launcher enables the fixed Q4_K pipeline and
paired FP8 conversion together.** Automatic DSpark remains the default.
The median across the two 44-request passes rose from 29.15 to 30.10
tok/s (+3.3%). This is a local improvement. The [published GB10
comparison](gap.md) still lacks identical requests on both hosts.

| CUDA paths | DSpark | Median tok/s | Arithmetic | Tools | General | HTTP seconds | Mean SM MHz |
|---|---|---:|---:|---:|---:|---:|---:|
| Original | Auto | 29.15 | 26.75 | 51.15 | 27.50 | 123.13 | 2,145 |
| Both | Auto | 30.10 | 27.90 | 52.25 | 29.80 | 114.89 | 2,144 |
| Both | Three | 37.40 | 34.55 | 50.25 | 30.95 | 112.50 | 2,161 |
| Both | Two | 37.20 | 36.30 | 46.20 | 28.80 | 111.43 | 2,162 |

Automatic median throughput improved from 27.60 to 30.45 tok/s
in forward order and 29.30 to 30.10 in reverse. Summed request time
fell from 64.86 to 57.82 s and from 58.27 to 57.07 s. The first
control was slower even on retrieval, so the smaller reverse result
is important. Minimum available memory across all eight runs was
4.43 GiB. All eight retrievals and 352 scored requests passed.

With automatic verification, 30/44 forward and 29/44 reverse response
hashes matched. These include reasoning and generated tool IDs.
Timing can change the widths chosen during sampling. Among same-seed
pairs with identical response hashes and mean clocks within 5%,
estimated decode time (HTTP time less reported time to first token)
fell from 13.16 to 11.45 s on 12 forward pairs and 20.77 to 20.35 s
on 22 reverse pairs. Both subsets exclude tools. This is a selected
subset and the test checks arithmetic answers and tool arguments,
with only normal completion and nonempty output required for general
answers. No broad accuracy claim follows.

### Which DSpark width?

With both experimental kernels enabled, reducing the number of
proposals from three to two cut median verification time per round
from 65.3 to 52.7 ms. The shorter batches required 1,186 rounds
instead of 994 in the 88 scored requests. The mean request clock
was 2,162 versus 2,161 MHz. The difference in median throughput
was 0.2 tok/s, and the two modes produced different sampled replies.
The two-proposal mode generated 1,488 tokens per pass versus 1,509
at three.

The reason to keep testing adaptive widths is visible on tools.
With two proposals the model accepted 876 of 876 across 438 rounds.
Three offered 978 and accepted 970 across 326 rounds, cutting
combined tool request time from 44.98 to 42.20 seconds. Arithmetic
favored two, taking 39.96 instead of 42.10 seconds. These counts
come from the native acceptance histograms and can include tokens
beyond the final output limit. Both greedy checks emitted identical
token IDs across all eight processes, but the faster width depended
on the prompt. The integer list favored three over two (54.3 vs
49.3 tok/s) and the LRU guide favored two (41.25 vs 37.15 tok/s).

The [previous plain-text sweep](width.md) and [five-proposal tool
result](gap.md#control-with-five-proposals) also favor different
settings. Use `-DSparkVerify 3` for a fixed-width mixed-workload
comparison. Keep the automatic policy for a general-purpose launcher
until broader prompts establish a consistent advantage.

### What the HTTP comparison measures

The [per-request CSV](decode-http.csv) uses the original 24,027-token
recall request, 44 seeded [HTTP cases](gap.md#measurement-details)
and two additional 128-token greedy continuations per process.
`f` and `r` identify forward and reverse order. The next digit enables
both `DS41_N1X_Q4K_PIPE` and `DS41_N1X_FP8_PAIR` when set to 1.
The final field is automatic or the fixed number of proposals.
The earlier stage switch remained off. Only the 44 seeded cases
contribute to the median decode rate and summed HTTP seconds.
The fixed-width comparisons use both new kernels. There is no
fixed-width control with the kernels disabled in this series.

Every run used the same test server, SHA-256
`1da98728311e4e4c6fc65d2c665c4911ecb8d4ab9c207d0fc8ddfbff68d91f80`.
The first attempt at the final control lost AC during retrieval.
The guard stopped it before the 44 cases. The CSV uses the complete
replacement run under `r-0-auto`. All included power samples were
on AC. The reported SM clock is the mean of per-request averages
using GPU samples taken at 250 ms intervals during estimated decode.
The two changes were measured together. They cannot be credited
separately from the HTTP data. In particular the paired one-row FP8
specialization uses ordinary graph dependencies where the original
one-row kernel allows programmatic dependencies.

## Isolated CUDA trials

The [AC results](decode-kernels.csv) cover 166 cases. Each case
compares a candidate to its current kernel twice. For each pass,
compute 100 × (1 − median(candidate time / control time)) on paired
CUDA events. The table gives the median saving across cases, with
each case weighted equally. Negative values mean a slowdown.

| Change | Cases faster in both runs | A | B |
|---|---:|---:|---:|
| Persistent VQ verification, 512 threads | 0/51 | −17.83% | −17.71% |
| Persistent VQ verification, 768 threads | 0/51 | −3.11% | −3.60% |
| Fixed Q4_K pipeline shapes | 21/24 | +7.37% | +6.64% |
| Packed FP8 conversion | 40/40 | +15.92% | +17.14% |

The VQ comparisons kept one block per SM, grouped pairs and BF16
activation staging. The [existing harness](../../../tests/bench_ds41_vq_verify.cu)
used layers 0 and 14, four rotating expert sets and 0, 3 or 6 shared
experts. Both arms used group staging for gate/up and down. Change
the candidate's warp template argument and block dimension together
to 16/512 or 24/768. Leave the control at 32/1024. Use 24 repetitions
per event and six rounds in ABBA order. Neither smaller block won a case
in both repeats. Keep 32 warps.

The pipeline test used 12 GGUF layers, query B and the shared
gate and down matrices. The shared up matrix has the same shape
as gate. Eight batch sizes, two rounding modes and byte comparisons
covered the fixed tiles and the original kernel. Keep the original
shared gate/up route for five to seven rows. Query B and down won
at all eight sizes.

The FP8 test used both Engram WKV layers and the first two draft
towers' query B, output A, output B and gate matrices. The packed
instruction converts two E4M3 values via FP16 before FP32 scaling
and accumulation. All 65,536 byte pairs matched on finite value bits
and NaN classification. All 40 projection cases matched byte for
byte. The Q4_K and FP8 tests timed 18 alternating pairs per case
after three warmups, with six graph replays per Q4_K event and four
per FP8 event. GPU clocks varied. Battery and transition trials are
excluded.

## Reproduce the trials

Build the [standalone test](../../../tests/test_ds41_q4k_stage.cu)
in an ARM64 Visual Studio developer shell. Use the
[stage compilation command](q4k.md#reproduction), adding
`-DDS41_TEST_PIPE` or `-DDS41_TEST_FP8` and using a new executable
name. Run with argument `0` for parity alone. For the timings, pass
`18` and the path to the fixture directory.

Use local copies of the raw GGUF tensor bytes. Concatenate in layer
order with no alignment gaps. The Q4_K fixtures contain
`blk.i.<name>.weight` for i = 0 through 11, named
`attn_q_b.bin`, `ffn_gate_shexp.bin` and `ffn_down_shexp.bin`.
FP8 fixtures include each complete E4M3 plane and its E8M0 scale
plane before the next layer.

| File | Tensor name | Layer indices |
|---|---|---|
| engram_wkv.bin | `blk.i.engram_wkv.weight` | 1, 14 |
| mtp_q_b.bin | `mtp.i.attn_q_b.weight` | 0, 1 |
| mtp_output_a.bin | `mtp.i.attn_output_a.weight` | 0, 1 |
| mtp_output_b.bin | `mtp.i.attn_output_b.weight` | 0, 1 |
| mtp_gate.bin | `mtp.i.ffn_gate_shexp.weight` | 0, 1 |

For the full model, use a rebuilt hVQ server. The
[HTTP runner](decode-serving.py) requires a fresh output directory,
AC power and an idle GPU. Its guard stops the server below 2 GiB
available RAM. It does not install, replace or download any model.

```powershell
python docs/benchmarks/ds41-hvq-n1x-bench-2026-12-18/decode-serving.py target/repeat-decode --server target/n1x/ds4-server.exe
```
