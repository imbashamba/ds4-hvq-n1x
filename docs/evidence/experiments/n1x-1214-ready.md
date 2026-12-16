# N1X 1214 • cached expert work during SSD reads

2026-12-16. Windows ARM64 RTX Spark, CUDA 13.5, wall power.
OhRats DeepSeek-V4.1-Flash-1214-STCQuant, STC2 2.19, 48 GiB LRU,
262,144 context, DSpark depth three, greedy direct answers. Working
tree over `9fcb90ad`. Each fresh process requested 1,800 MHz on GPU 0
and restored automatic clocks afterward. Busy samples spanned 1,787–1,794
MHz with a median of 1,794 in all four runs. Peak GPU usage ranged from
88,771 to 88,776 MiB. At least 14.22 GiB of host memory remained available.

## Schedule

The baseline spent 13.44 of 26.53 decode seconds in routed experts,
including 5.82 s reading weights. The
[STBLarge scheduler](https://github.com/joyzhang14-14/STBLarge/blob/666817314a791269efd1dd2b4e646e6ab5a32d06/stbl/core/moe_sched.cu#L669-L764)
suggested processing cached routes immediately. In
[route.rs](../../../native/windows/stc/route.rs), queue the ready slots
before the host fetches misses. [fixed_split](../../../native/windows/stc/fixed.cuh)
rotates once and writes both subsets into original route positions.
Only the second pass combines them, in the original FP32 order. It reuses
scratch. A separate second upload buffer costs about 56 MiB of pinned
host memory. Neither change repacks the checkpoint.

## Matched timings

Use `perf::engram_session` with `STC_MANIFEST_ROWS=8520`,
`STC_MANIFEST_SEED=olive` and `DS4_STC_PROFILE=1`. Vary
`DS4_STC_OVERLAP` (0 or 1 for one or two stages) and `DS4_STC_READY`
(0 or 1 for serial or cached first). Freeze the embedded route.rs and weights.rs at `94be631a`
for all runs. Retrieve `72519`, resend the prompt, then request a 128-token
guide. The timings precede the final tool schema formatting change.
Seconds in run order, excluding model load. Request times include generation.

| Upload stages | Cached first | Cold prefill | First request | Resend | Guide request | Guide decode | Routed experts | Decode reads |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | yes | 130.29 | 131.259 | 0.690 | 25.464 | 22.478 | 10.053 | 5.804 |
| 1 | no | 130.66 | 131.633 | 0.688 | 29.498 | 26.534 | 13.436 | 5.817 |
| 2 | no | 125.95 | 126.892 | 0.695 | 29.607 | 26.653 | 13.466 | 5.964 |
| 2 | yes | 125.43 | 126.361 | 0.681 | 25.396 | 22.417 | 9.968 | 5.875 |

Cached-first reduced decode time 15.3% and 15.9% in opposite orders.
The final run split 1,471 calls with 30,863 cached routes. Both two-stage
prefills were faster, though stage count was tested in one order only.
The old and new defaults gave 65.2 and 67.9 prefill tokens/s, then
4.82 and 5.71 decode tokens/s. Recheck on different prompts.

All four runs had 24,979 cold prefill misses (225.117 GiB of expert
payload) and 3,516 guide decode misses (31.687 GiB). The gain came
from overlapping work. Payload counts exclude physical read amplification. All 56 logged target logit hashes matched, including the
previous baseline. Each reused 8,519 and 8,522 prompt tokens and accepted
76/153 proposals on the guide. `perf::fixed_parity` compared three split
masks across four widths and the supported route counts with the
unsplit CUDA path.

## Other experiments

A separate instrumented run predicted up to two experts per row from
the previous layer's pre-FFN streams using the next attention mixing
coefficients and FFN normalization. No speculative reads were issued.
Of 3,252 eligible cold experts this predicted 786 in 986 guesses versus
755 in 969 using the simpler stale-input predictor. Requiring two previous
misses left 569 hits in 704 guesses. Computing the projection and routing
cost 1.076 s across 1,989 calls (median 492 µs). Keep demand reads.
SSD savings remain unmeasured.

At positions 0–127 on layers 0, 2 and 14, more than 99.99% of sampled
FP32 query and raw KV entries had nonzero low 16 bits. A BF16 attention
kernel would change the arithmetic. Keep FP32 pending a measured output
noise floor and a speed comparison. This probe says nothing about the
size of the quality effect.

## Input checks

Both 1214 formats share the [prompt encoder](../../../native/windows/stc/inputs.rs).
Against the [official encoder](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/encoding.py#L143-L187),
64/64 comparisons matched token IDs from separately encoded literal
and control spans. The fixtures used sorted JSON keys, four message
and schema cases, eight inputs and reasoning off or at 90.
`tool_checks::literal_markers` covers literal controls, assistant
grounding, schema spacing, the reserved image placeholder and a separator
collision. This measures prompt fidelity only.

The final release answered four short checks correctly on both 1.5 and
2.19. At effort 90, 2.19 passed [JSON and streaming calls](../../../tests/stc_1214/tools.py)
and used the tool result after reusing 326/326 tokens.
