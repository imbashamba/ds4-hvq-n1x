# DSA index scoring and selection

## Applicability and state

Separate selector state from the latent KV rows consumed by attention. ERNIE uses 64 index heads, a 132-byte index row and up to 2,048 older positions plus recent keys. GLM and A.X-K2 share radix selection with different K values. Check the layout, causal cutoff, tie order and recent window before sharing a selector. [ERNIE](../../models/ernie55-vq.md) · [A.X-K2](../../models/axk2-vq.md)

## Prefill and decode

Wide appends reuse index keys across many queries. Stride the temporary score matrix by live candidate count and tile query rows so top-k can still find its inputs in L2. At long contexts where even small tiles exceed L2, widen again to amortize streamed keys. For one to eight queries, split a long radix histogram over CTAs and place winners in the original order.

## Validated and rejected techniques

For 1214 STC on N1X, each 512-thread block consumes at most 640
selected and raw keys. Reduce the softmax peak and mass across 16
warps, counting the learned sink once. Preserve value order. Leave
this opt-in because 8K wall times were mixed. Keep
both output projections on device. The 128-row, 640-key attention
probe fell from 8.99 to 7.83 ms with relative L2 4.0e-7. Check sink
handling across 1, 128, 513 and 640 keys in `perf::kernel_screen`.
The full comparison includes other changes and the arithmetic gate.
[N1X STC measurements](../../../native/windows/stc/README.md#isolated-measurements)

On N1X 1017, sorting selected IDs fixes gather order but cannot fix
membership when scores tie at the cutoff. Direct lightning indexer scores
use the existing radix path in place of CUDA DeviceTopK so lower columns
win ties. Compare sorted ID sets on identical scores. The
[CUDA smoke test](../../../native/windows/test_ds41_index.cpp) covers
widths 1–4 and a masked winner. [Guide trace and replay](../../evidence/experiments/n1x-1017-ssd.md#guide-attention-cutoff-ties)

On N1X 1017 the 512-wide sparse MMA kernel gathers one list per query.
The eight-query union belongs to the 256-wide variant. Use the original
causal mask to filter 512 unsorted IDs, sort and deduplicate them, then
prepend visible physical window rows. A broadcast zero row suffices for
the retained binary mask loads. This requires zero bias on visible rows.
The general indexed-row interface lost even with precomputed IDs.
[CUDA stages and session checks](../../evidence/experiments/n1x-1017-ssd.md#compact-sparse-attention)
support direct lists for single-stream prefill with ≥256 queries and
≥32,768 compressed keys. Keep shorter inputs on the original path.

The [1214 STC host](../../../native/windows/stc/layer.rs) already emits
selected indices at every length. The [CUDA attention kernel](../../../native/windows/stc/batch.cuh)
consumes a count and up to 128 window and 512 compressed positions.
At 8,192 tokens the source layers have 4,096 or 8,192 compressed rows.
Padding the cache to the 1017 dispatch threshold cannot shorten these
lists. Compare sparse MMA against the existing indexed FP32 path directly.

On N1X DeepSeek 1017 zero-output sweeps, stop a tile after the first
attention whose entire FFN expires before the checkpoint. Keep its key
writes. Later layers share compressed keys and their raw windows expire.
Fill missing draft taps with zeros only for those expired positions.
The [five-pair test](../../evidence/experiments/n1x-1017-ssd.md#expired-attention)
found 5.5% and 1.9% lower mean initial prefill time with one regression.
Compare draft state at observable checkpoints and after divergent restores.
Intermediate draft windows can differ. `DS4_N1X_TRIM_ATTN=0` keeps all
attention layers.

On N1X DeepSeek 1017, the 32-head F16 path already shares each query across 32 keys using tensor cores. Eight-key vector warps lost at 21K keys. Skipping individual masked loads in mixed tiles helped a synthetic four-row 250K scorer, but the combined tile and load change lost both quiet full-model pairs at 20,635 tokens. Keep the current dispatcher. [Scores, profile and repeated timings](../../evidence/experiments/n1x-1017-ssd.md#index-query-reuse)

On the N1X DeepSeek 1017 sparse path, skip scoring when top-k selects every compressed row. Supply ascending IDs to the gather and keep the causal mask. Skip the block shortlist when it admits every block. `DS4_N1X_PRUNE=0` restores the original graph.

Above 16,384 keys, the [32-head F16 indexer](../../../native/windows/ds41-index-skip.patch) combines causal visibility and the 2,048 selected eight-key blocks once per source visit. A fully hidden 32-key tile writes negative infinity before loading queries or keys. Mixed tiles still mask individual scores. Compare sorted IDs and continuation logits. The [65,536-token fixture](../../evidence/experiments/n1x-1017-ssd.md#candidate-mask-checkpoint) cut mean decode time by 2.56% and added 0.85% to prefill. `DS4_N1X_INDEX_SKIP=0` disables this default. Test appends and repeated sources with `python native/windows/test_layer_loop.py --cuda`.

For full 2,048-row lists, one resident FP8 K/V pair per index and 32
query heads, expand the selected rows in shared memory and merge four
partial softmax results per head. On GB10 this took 180 ms across 1,152
tiles versus 1,793 ms through a global gather and two products. The
4K–16K prefill gain was 13–28%. Frontier KL stayed below the measured
chunk control. Keep a gather for partial lists and evicted rows.
See `cuda/nemochonk_flash.cuh`, `make gate-nemochonk` and the
[NemoChonk sweep](../../evidence/campaigns/2026-12/nemochonk-optimization.md#fused-sparse-attention).

Past L2 the score rows cost more than the scores. At 258K keys NemoChonk's
radix select took 989 ms per 4,096-row chunk against 504 ms of scoring.
For appends of at least 128 queries over at least 32,768 keys, score one
key in 32, take each query's 128th sampled score as a floor, rescore every
key and keep the (score, key) pairs at or above it, then select exactly
among about 4,100 pairs. A row keeping fewer than 2,048 or more than 8,192
pairs returns its layer-chunk to the full select. The IDs keep the full
selector's order. Take the append in 32,768-key stripes so every query
block meets a stripe while it is in L2. Score and select fell to 255 ms.
See `nemo_pick`, `pick_select` and `DS4_NEMOCHONK_PICK`.

Store a block's query codes by 32-dim step and then lane: a warp's MMA
operand becomes 256 contiguous shared-memory bytes. Head-major rows put
eight lanes on one bank and held E4M3 scoring near 56 TFLOP/s. With that
layout and 16 queries per block reusing the keys in registers, the same
work took 223 instead of 481 ms, about 120 TFLOP/s.

Index selection has little recency bias: 26% of a 131K–262K append's
choices fell outside a 131,072-row ring. Reading each chosen spilled row
held that append at 247 tok/s. For a wide append, read the layer's whole
spill once, in order, into device memory and address ring and staged rows
in the fused kernel. A one-row decode keeps per-row reads.
[Long-context round](../../evidence/campaigns/2026-12/nemochonk-optimization.md#long-context-prefill).

At 64 queries × 131,072 candidates, ERNIE's FP8 score tile (`b410bc9c`) used packed codes directly and applied the power-of-two scales after the dot. Replay fell from 3.52 to 0.82 ms. Allowing score tiles to fill all available scratch instead lowered a real 270K append from 745.70 to 728.03 tok/s. At 270,208 candidates, shortening the reproducer tile from 155 to 16 rows raised the selector L2 hit rate from 7.7% to 80.4%. At 1M candidates split selection reduced one row from 494.6 to 64.6 µs. [Long-context score and select campaign](../../evidence/campaigns/2026-11/ernie55-optimization-2026-11-30-r2.md)

DeepSeek V4.1 replay can repeat a selector only if the loop interval contains one of the artifact's index sources. For the N1X 1017 UD-IQ2_XXS artifact, replay of layers 15–18 already consumes layer 14's compressed KV and top-k on both visits. The 19–22 interval repeats layer 20's index, candidate-block selection, and compression. A first-visit reuse experiment for that range needs separate checks for selected row positions and the retained visit's KV. [Artifact metadata and replay wiring](../../evidence/experiments/n1x-layer-loop-2026-11-30.md#where-attention-reuse-could-remove-work)

The model-free 19–22 replay check identifies logical layers 24–27 as consumers that would switch from selector 24 to selector 20. Their compressed KV owner stays at 24. Logical layer 28 still computes a new selection. In a runtime probe, keep the compression and raw-window writes for each visit, verify equal row-to-position mappings across the two compressed stores, and key gathered values by both KV owner and selector owner. Layer 20 also supplies candidate blocks to later selectors, so trace the candidate source when bypassing the second selection. Verify both short decode gathers and wide prefill with causal masks before measuring speed.

An isolated N1X prototype reused first-visit positions and candidate blocks, with compression and attention values still computed per visit. The initial 4K prefill gain did not reproduce when the concurrent checkpoint download was paused. Prefill was slightly slower with reuse at 7K. Both arms passed the tested cache-continuation checks and matched on the four RULER cases. The GPQA screen recorded one fewer correct answer with reuse under the output cap. Keep this policy experimental. [Selector timing and quality evidence](../../evidence/experiments/n1x-layer-loop-2026-11-30.md#selector-reuse)

Xing’s 64 FP8 index heads rank every causal key including the current position. It has no reserved recent band or attention sinks. Its 32-real-query layer-zero replay at 64K reproduced all 65,536 selected IDs with the shared score kernel. [Xing score and selection](../../evidence/campaigns/2026-12/xing41-gb10.md#sparse-mla-and-index-scoring)

## Numerical constraints and performance bound

FP8 scoring reached 168 TFLOP/s, about 78% of this host's measured-clock FP8 peak. Compare the resulting model at lengths where sparse scoring runs. At 32K/64K, FP8 scoring moved paired absolute NLL by 0.080/0.152 vs 0.131/0.166 for the accepted projection switch. Independently compare ordered IDs with a CPU selector on ties, padding and masked candidates when changing only scheduling. [Controls and shared K=512/2048 checks](../../evidence/campaigns/2026-11/ernie55-optimization-2026-11-30-r2.md)

## Implementation and evidence

[Scoring and attention](../../../cuda/ernie55_attn.cuh) · [Attention fixture](../../../tests/test_ernie55_attention.cu) · [GLM scoring fixture](../../../tests/test_glm_vq_index.cu) · [CPU comparison for ordered top-k](../../../tests/test_axk2_topk.cu) · [Consumer of selected latents](mla.md)

For Xing’s 64 index heads and top-2,048 keys, compare the complete shortlist and exact rescore with the full FP8 selector at each live candidate count. The 4,096-key FP4 shortlist took 2.38 ms more per layer at 16K and 2.12 ms less at 64K. Over 512 real queries at 64K it retained 98.72% of selected FP8 keys. [Crossover and teacher receipts](../../evidence/campaigns/2026-12/xing41-optimization.md#index-score-and-selection-crossover)

A four-query tile rounds its largest causal prefix up to 16 keys for each participating warp. Count the one-query, 4,096-slot E4M3 rescore separately. In Xing’s 64K append the NVFP4 scoring pass took 280.56 ms per 2,048 new queries. An isolated 48-query tile reached 81.40% load/store-pipe utilization and 44.26% tensor-pipe utilization. [Xing arithmetic and counters](../../evidence/campaigns/2026-12/xing41-optimization.md#sparse-mla-and-index-work-at-64k)

At 45,056 keys on Xing, an NVFP4 screen followed by exact FP8 rescoring of 4,096 candidates recovered 14–19 ms per 2,048 newly appended rows at 64K. [GB10 measurements](../../evidence/campaigns/2026-12/xing41-optimization.md#release-prefill-paths)

### DeepSeek 1214 STC on N1X

For DeepSeek 1214 STC, distinguish the last selector (36) from the
last compressed consumer (39). Layers 37–39 supply DSpark taps but
still consume selector 36 and source 20. Treating them as window-only
also selects incorrect rotary frequencies. With the 37-token toll
prompt, last-row relative L2 against the tokenwise reference rose from
3.38e-6 at layer 36 to 0.305 at 37. Validating the entire compression
schedule against the checkpoint and keeping compressed attention through
39 restored the measured top-two gap to about 0.00002 of the reference.
[Correctness trace and layer replay](../../../native/windows/stc/README.md#1214-correctness-and-cuda-checks-on-n1x)

With this checkpoint, layers 2, 8, 14 and 20 produce the compressed KV
and index keys. Later selectors can change the shortlist but still use
layer 20's rows. Keep each source in a separate FP32 device bank. Only
publish completed rows and limit reads on rewind. Once more than
`20 × (128 − 1) + 128` prompt positions remain, a whole chunk can finish
at layer 20's compressor. Resume only beyond the last omitted chunk plus
that distance. Otherwise rebuild the prefix. Other compression graphs
need their own dependency bound.

On the 8,192-token N1X retrieval fixture, combined prefill fell from
445.81 to 305.41 s. The additional 109 MiB of persistent device storage
avoided uploading old compressed rows per consumer. Three short decodes
totalled 6.356 vs 5.187 s. Top choices matched on 14 rows and mean KL
was comparable to changing the reference expert cache. [Implementation,
rewind tests and measurements](../../../native/windows/stc/README.md#long-prompt-and-decode-changes-on-n1x)
