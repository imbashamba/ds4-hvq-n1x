# DeepSeek 1214 sparse index selection on N1X

2026-12-15. Windows ARM64, RTX Spark N1X SM 12.1, CUDA 13.5, driver
621.47, automatic clocks. Base `f68286bc` plus the local STC2 changes.
OhRats DeepSeek-V4.1-Flash-1214 STC2 2.19, 48 GiB expert slots,
262,144 context, greedy, three DSpark proposals. Full tail sweep on,
compressed prefix sweep off. One model at a time.

## Why change selection

The initial CPU run took 94.04 s to prefill the 8K ledger. Ranking with
readback took 2.166 s and selecting indices another 0.531 s. The combined
2.697 s accounts for 2.87% of prefill. Only 0.025 s of the 25.199 s
writing decode went to CPU selection. Keep narrow decode unchanged.

The [CUDA selector](../../../native/windows/stc/select.cuh) reads the
existing FP32 scores. It counts one byte of the cutoff per pass, then
compacts in ascending order, breaking ties by lower ID. The input query
storage is free by then. One CTA processes each causal row. Layer 20
still builds the block map on the CPU when more than 16,384 keys exist.
Later layers reuse its ordered blocks, including the newest partial one.

## Fresh processes in both orders

Run `bench` from [the 1214 instructions](../../../native/windows/stc/README.md)
with `DS4_STC_PROFILE=1`. Set `DS4_STC_SELECT` in order 1, 0, 0, 1.
Each process starts with empty expert slots. OS file pages can remain
warm. The first column gives the selector. Times are seconds. Ranking
includes GPU selection when enabled and either form of readback. Host
covers remaining CPU work on index rows. Both are inside attention.
SM MHz is the median across five-second samples above 20% utilization.

| Selector | Rank | Host | Attention | Experts | Prefill | Resend | Follow-up | Decode 128 | SM MHz |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CUDA | 2.098 | 0.010 | 35.70 | 45.40 | 93.99 | 0.643 | 3.458 | 24.980 | 2,028 |
| CPU | 2.152 | 0.517 | 36.38 | 44.91 | 94.13 | 0.651 | 3.470 | 24.888 | 1,995 |
| CPU | 2.169 | 0.515 | 36.66 | 45.22 | 94.90 | 0.665 | 3.553 | 24.847 | 2,005 |
| CUDA | 2.110 | 0.012 | 35.05 | 44.37 | 92.12 | 0.628 | 3.421 | 24.378 | 2,002 |

Readback fell from 630 to 72 MiB per prompt. These are logical memory
copies on a unified-memory machine. Both orders saved about 0.56 s in
ranking plus selection. Mean prefill fell from 94.515 to 93.055 s
(86.7 to 88.0 tokens/s). The paired gains of 0.14 and 2.78 s include
variation outside selection, including 0.85 s less expert time in the
second pair. Attribute only the repeatable selection saving to the kernel.
Mean writing rates were 5.15 and 5.19 tokens/s. No decode gain established.

Each run passed retrieval, resend and follow-up. All 59 target logit
hashes and generated text matched. All accepted 76 of 151 writing
proposals. Enable wide selection on 2.19. Use `DS4_STC_SELECT=0` to
revert. There is no corresponding full-model result for STC-1.5.

## Isolated checks

Run `perf::index_screen`, `checks::long_rank` and
`checks::filtered_selection` with `--ignored --test-threads=1 --nocapture`.
The screen compares a prepared tile including readback, ordering and
allocation. It excludes producing scores. Timings below are from the
final screen. Wider contexts here use synthetic compressed keys.

| Query rows | Scores per row | Host ms | CUDA ms |
| ---: | ---: | ---: | ---: |
| 1,024 | 8,192 | 30.21 | 0.97 |
| 1,024 | 16,384 | 53.47 | 1.09 |
| 1,024 | 32,768 | 98.16 | 2.60 |
| 256 | 131,072 | 86.57 | 2.69 |

The tests compare ordered IDs against the Rust selector, covering
equal scores, signed zeros, arbitrary FP32 bit patterns, hidden future
keys, noncontiguous blocks, padding and the 262,144-key capacity.

## Live boundary and reuse

With CUDA selection enabled, `tests/stc_1214/live_long.ps1 -Profile ds41f -Extended`
crossed the 16,384-key block boundary. The server used effort 90 by
default. This fixture requests direct answers at temperature zero.
The 16,977-token prompt, resend and follow-up all returned `72519`.
Server prefill took 169.35, 0.28 and 1.68 s. Reuse was 0, 16,976
and 16,979 tokens. This checks correctness and reuse only. No paired
long-context speed comparison was run.
