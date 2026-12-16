# DSpark verification cost on N1X 1214

2026-12-15, base `f68286bc` plus local 1214 changes. Windows ARM64,
RTX Spark N1X, CUDA 13.5, automatic clocks. OhRats DeepSeek V4.1 Flash
1214 STC2 2.19 with the bundled DSpark stages, 48 GiB expert cache,
262,144 context, CUDA key selection and up to three proposals.

## Trial cost

Start at the same 8,173-token branch of the 8K ledger. In the first
128-token greedy decode, target verification took 22.381 of 24.343 s
including 5.976 s of direct expert reads. Drafting took 1.850 s.
With the branch primed, median verification times less direct reads
were 239, 261 and 307 ms for one, two and three proposals.

The [scheduler](../../../native/windows/stc/generate.rs) follows the
[DeepInfer](https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md)
idea of ranking prefixes by expected progress per unit time. Use the
[1214 confidence head](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/inference/model.py)
before vocabulary normalization, including the previous token's Markov
embedding. The first 50 full blocks predicted 70%, 71% and 63% for
positions reached. Observed conditional acceptance was 34/50, 26/34
and 15/26.

* Estimate progress as one pending token plus the sum of the cumulative
  products of confidence. Adjust each probability using first-position
  hits divided by predicted hits, adding eight to both counts to limit
  early changes. Only the first proposal is always tested.
* Add 33 ms for drafting at all widths. Charge each target row the recent
  direct read time per row, weighting the newest trial by 1/4. Reset both
  estimates per request. Keep fixed depth if the head is missing or invalid.
* Truncate before target verification. Keep the original target sampler,
  compressor rollback and draft injection. A shorter block spends fewer
  random draws, so a seed can yield different sampled text.

Replaying only the original full blocks predicted 5.6% higher cold
greedy throughput, 0.6% higher warm throughput and 10.0% higher sampled
throughput. Replay misses the cost of drafting again at a new position.

## Fresh processes

Run the ignored [perf::draft_costs](../../../native/windows/stc/perf.rs)
test with the [1214 test environment](../../../native/windows/stc/README.md),
`STC_ROOT` set to the artifact directory and no model server. Set
`DS4_STC_ADAPTIVE` in order 0, 1, 1, 0. Set `DS4_STC_DRAFT_TRACE=1`
only for the first pair to record trials and calibrate shorter depths.
The reverse pair skips calibration and adds two seeds. OS pages can stay
warm. Cold means the first writing request after retrieval, resend and
continuation. Warm means the last 64-token greedy replay before sampling.
All times are seconds.

| Policy | Prefill | Resend | Follow-up | Cold 128 | Warm 64 | Seed 1214 | Seed 17 | Seed 42 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed | 93.240 | 0.586 | 3.281 | 24.343 | 7.446 | 21.253 | - | - |
| Adaptive | 93.430 | 0.553 | 3.215 | 23.332 | 7.901 | 19.355 | - | - |
| Adaptive | 93.430 | 0.589 | 3.266 | 23.853 | 7.961 | 18.257 | 17.412 | 19.168 |
| Fixed | 94.630 | 0.593 | 3.246 | 23.911 | 7.472 | 19.310 | 19.740 | 18.388 |

| Run | Policy | Accepted / verified | Misses | Direct read | Prompt suffix | Total |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Cold | Fixed | 76/151 | 4,992 | 8.077 | 3.53 | 27.873 |
| Cold | Adaptive | 70/115 | 4,806 | 7.675 | 3.26 | 26.592 |
| Cold | Adaptive | 70/114 | 4,803 | 7.840 | 3.31 | 27.163 |
| Cold | Fixed | 76/151 | 4,992 | 8.029 | 3.31 | 27.221 |
| Warm | Fixed | 41/63 | 0 | 0.000 | 1.11 | 8.556 |
| Warm | Adaptive | 37/54 | 6 | 0.013 | 1.11 | 9.011 |
| Warm | Adaptive | 37/54 | 10 | 0.029 | 1.17 | 9.131 |
| Warm | Fixed | 41/63 | 0 | 0.000 | 1.14 | 8.612 |
| 1214 | Fixed | 51/130 | 2,227 | 3.745 | 1.14 | 22.393 |
| 1214 | Adaptive | 46/87 | 1,928 | 3.290 | 1.12 | 20.475 |
| 1214 | Adaptive | 46/87 | 1,962 | 3.410 | 1.14 | 19.397 |
| 1214 | Fixed | 51/130 | 2,262 | 3.871 | 1.16 | 20.470 |
| 17 | Adaptive | 56/80 | 3,309 | 5.373 | 2.65 | 20.062 |
| 17 | Fixed | 55/120 | 3,470 | 5.635 | 2.59 | 22.330 |
| 42 | Adaptive | 50/84 | 3,270 | 5.391 | 2.65 | 21.818 |
| 42 | Fixed | 57/112 | 3,334 | 5.441 | 2.56 | 20.948 |

The first table includes prefill of 8,192 tokens. Resend and follow-up
include their suffix prefill. Other columns time decode alone. Samples use
96 tokens at temperature 1.0 and top-p 0.95. The second table counts
expert misses and read time across suffix prefill and decode together.
Total adds those two phases, excluding model load. First-pair suffix
times are rounded to 10 ms by the engine.

## Decision

Keep three fixed proposals. The first greedy decode saved 4.2% then
0.2% in reverse order. Direct verification reads fell from 5.976 to
5.585 s in the traced pair. Verification fell to 21.210 s but drafting
rose to 2.001 s. Warm greedy decode took 6.1% and 6.5% longer. It
accepted 37 instead of 41 drafts, needing four more target calls.
A further warm replay in the first adaptive process took 7.771 s
adaptive then 7.264 s fixed. Exclude the opposite order from that
comparison because its fixed arm had 2,257 misses.

In the untraced pair, three sampled decodes took 54.837 s adaptive
versus 57.438 s fixed, saving 4.5% or 3.9% including prompt suffixes.
Misses fell from 9,066 to 8,541. Seed 42 took 4.2% longer despite fewer
misses. The other two saved 5.5% and 11.8%. The reverse pair had median
busy SM clocks of 1,976 and 1,996 MHz, sampled every five seconds above
20% utilization. No continuous clock trace for the first pair. CUDA
reported 19.09 GiB free after each decode.

Retrieval, identical resend and continuation passed in all four runs.
The two adaptive 128-token greedy answers matched the fixed control.
All six untraced samples included the correct tracking number. They are
partial answers on one prompt. Width depends on timing and can change
seeded output. No general quality or reasoning-effort comparison yet.
Keep `DS4_STC_ADAPTIVE=1` diagnostic on 2.19 with three proposals.
Retest on varied tool sessions before changing the default.
