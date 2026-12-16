# SSD-backed expert weights

## Applicability and state

Use this when the fixed weights, active banks and workspace fit but all routed weights do not. GLM-5.3 CUDA keeps mandatory spans resident and caches expert gate/up/down triplets in a bounded device pool. Gemma-4 VQ has a separate slot driver. Rust admits the configured workload before sizing an automatic pool. File page cache, transfer staging and device slots have different lifetimes. [Supported families, flags and fitting](../../serving/ssd-streaming.md)

## Prefill and decode

A wide layer touches many experts. Fund two staging groups when possible, process multiple chunks of activations layer by layer, and overlap reading the next layer with GPU work. Narrow appends and single-token decode resolve selected experts. Retain recently used distinct routes in already-funded slots at the last prefill window to reduce first-decode misses. Active attention and recurrence still occupy their own memory.

## Validated and rejected techniques

For N1X 1214 STC2 at 48 GiB, [cache replay](../../evidence/experiments/n1x-1214-battery.md#expert-cache)
favored shared LRU over fixed layer budgets and a protected half on
both 8K decodes. In verification, touch resident slots before loading
confirmed misses in groups of six. Preserve original route slots through the final
reduction. The ledger needed 1,633 read batches versus 2,695, with
five more misses. This requires enough slots for all verified rows.

On Windows N1X 1214 STC2 with resident inputs and enough slots for
verification, queue cached experts before reading confirmed misses.
`fixed_split` shares rotated inputs and keeps down projections separate
from gate scratch. All-hit and all-miss groups still use one launch
sequence. `perf::fixed_parity` checks the original FP32 reduction.
[Two run orders](../../evidence/experiments/n1x-1214-ready.md)
cut 128-token decode time 15.3% and 15.9% at equal payload. A separate
second pinned stage helped prefill for about 56 MiB of host memory.

For the last three full-layer tiles of a 1214 STC2 prompt, `prefill_end`
lets each layer serve all tiles before advancing. Keep one selector per
tile and inject draft taps in position order. At 8K with 48 GiB of slots
this cut prefill payload from 161.83 to 70.55 GiB. LRU order changes
the floating-point sum. Check `sweep_scores` against a chunk-size change.
In `fixed_tail`, predicting two experts per row from the previous layer
would have served 459 of 2,090 observed cold requests while wasting
229 reads. Prefer overlapping confirmed reads with the shared FFN.
[1214 measurements](../../../native/windows/stc/README.md#n1x-cuda-changes-for-both-1214-profiles)

Treat the earlier compressed prefix separately. With 48 GiB of STC2
slots on N1X, sweeping four tiles left a fifth tile that reloaded 2,345
experts versus 647 in the single-tile schedule. The 8K ledger saw no
change in reads. Use `perf::prefix_profile` in fresh processes, check
the final short group and measure mapped Engram work separately. Use
`perf::prefix_scores` for numerical drift.
[Compressed prefix trial](../../../native/windows/stc/README.md#compressed-prefix-trial)

When five or six prefix tiles remain and the full tail fits one sweep,
[join them through layer 19](../../evidence/experiments/n1x-1214-prefix.md).
Keep per-tile selectors. Publish the skipped rows at layer 20 before
running the full tail. Offset DSpark taps by the skipped length. On 9,177
Rust tokens this cut misses from 32,514 to 12,866 and mean prefill by
7.6% with unchanged replies and reuse counts. The separate prefix sweep
can increase misses, so it stays diagnostic. Compare with
`DS4_STC_PREFIX_SWEEP=0` before launch.

For a fourth partial tail tile on N1X STC2, try the
[17-tile sweep](../../evidence/experiments/n1x-1214-prefix.md#wide-sweep)
with `DS4_STC_PREFIX_SWEEP=3`. Keep the full dependency boundary and
cap the total host activation count. The 16,819-token tool session
needed 70% fewer expert loads, with about 1.5 GiB less host headroom.
The first run stalled and finished slower. Use fresh processes in
both orders and track mapped lookups separately from expert reads.
Run `perf::wide_session` and `perf::wide_scores` on the same source.

On N1X 1214 STC2, [gather mapped Engram rows ahead of use](../../evidence/experiments/n1x-1214-engram.md).
Token IDs determine these rows before expert routing. Start one layer
early for passes of at least 1,024 tokens. Carry three prior IDs and
consume in token order. Four tiles take up to 96 MiB of host memory.
Across four new 8K manifests, mean prefill fell 17.9%. Expert read
time barely changed. Check rows with `perf::engram_tiles` and compare
logit hashes on the same `perf::engram_session` seed. For one-tile
compression passes, [queue across passes](../memory/ssd-engram.md)
within the same budget. Disable both with `DS4_STC_ENGRAM_AHEAD=0`.

Resident compressed weights can still be unpacked once per tile.
For N1X STC2 with device gathering, [batch the routed FFN](../../evidence/experiments/n1x-1214-ffn.md)
after attention advances each tile in order. Three tiles fit the
existing input and shared-output buffer. Add 232 MiB of gathered
rows and split individual experts above 1,024 rows. The 9,177-token
request needed 13,525 full expansions instead of 22,005. Warm prefill
fell 21.8%. Keep this opt-in because mean KL exceeded the width
control and a 16K guide changed. Test `perf::ffn_tiles` for split
groups and `perf::ffn_scores` for target scores.

In [sampled 1214 sessions](../../evidence/experiments/n1x-1214-tool-replay.md),
grouping reduced wide-sweep prefill from 166.20 to 137.77 s at
16,392 tokens. With a split 9,231-token prompt it saved only 1,622
expansions and the first, colder grouped visit took 2.59 s longer.
Check both the number of eligible multi-tile passes and mapped waits.

For the [1214 STC2 comparison](../../../native/windows/stc/README.md#stc2-versus-stc-15-on-n1x)
on Windows ARM64 N1X (CUDA 13.5, base `f68286bc`), keep the two shape
gaps in the first of three direct reads per expert. A 48 GiB cache
holds 5,326 fixed-width slots versus 6,319 rANS slots. On the 8K
retrieval prompt, misses rose from 7,675 to 17,957. Raising just the
STC2 ceiling to 54 GiB reduced misses to 8,777 in one run. Size the
cache by the working set across chunks, then measure traffic again
on different prompts. Use `perf::fixed_parity` for the 128-weight
trellis and routed output checks. Switch to expanded SGEMM above
12 rows per expert for this layout. Recheck the crossover on other
GPUs. Both formats passed retrieval, resend and continuation. The
writing answers and draft acceptance differed across formats.

For N1X 1214 STC-1.5, dispatch by the number of rows per expert inside
a grouped prefill. Through 16 rows, accumulate packed dots directly.
For larger groups, rotate inputs and the gated result, then reuse
expanded signed levels and scales in SGEMM. Retain gathered rows on
the device and sum contributions in the original host order. Verify
up to six rows together, keeping their distinct slots live until launch.
With two pinned stages, record each event after its last upload. Serialize
slot reuse on the consumer stream. The extra stage costs 46.77 MiB
and remains opt-in after mixed full-model timings.
Across two orders the combined paths cut routed prefill time from
106.40–106.56 to 53.63–54.62 s. Direct reads took about 10 s in either
case. Use `cold_groups` for eviction stress, `forced_scores` for arithmetic
drift and `perf_long` for generation and prefix reuse.
[8K comparison and controls](../../../native/windows/stc/README.md#8k-full-model-comparison)

For the [1214 STC-1.5 N1X diagnostic](../../../native/windows/stc/README.md),
mapped expert reads tripped the 2 GiB host guard. Direct overlapped reads
of two spans per expert completed all four prompts with the expected answers.
The fused expert output differed from expanded matvecs by 6.19e-7 relative
RMS on one layer. Of 6,128 misses with 36 GiB LRU, 5,881 were first uses.
Replay the selected routes before changing eviction policy. Protecting
reused experts helped at 36 GiB and increased reads at 16 and 24 GiB.

The [native 1214 prefill](../../../native/windows/stc/route.rs) groups
selected rows within each 1,024-token chunk and reuses one expanded matrix.
On the 8,192-token retrieval fixture with 48 GiB of packed slots, direct
expert reads occupied 20.49 s of a 496.68 s prefill. These calls can
overlap computation. Measure expansion and host transfers before tuning
SSD throughput. A [1017 layer sweep](../../evidence/experiments/n1x-1017-ssd.md#sharing-expert-reads)
would need to share unpacked expert work as well as reads. Recheck
compressed frontiers and draft taps at chunk boundaries.

For the seven N1X 1017 UD-IQ2_XXS banks, split a fixed budget by measured
miss savings. Match all group sizes and expert strides before applying any
shift. Retain the old slot threshold for batch admission so a larger bank
cannot change the execution path. [Two live workloads](../../evidence/experiments/n1x-1017-ssd.md#expert-bank-allocation)
saved 4.68–5.11 GB of reads and 2.2–2.7% of decode time with identical
answers and cache reuse. [Policy and tests](../../../native/windows/pressure.rs) ·
[Integration](../../../native/windows/ds41-bank-balance.patch) ·
Compare with `bench-dspark.ps1 -Compare ExpertBanks`.

On a single RTX Spark N1X with the default three-slot 1017 DSpark profile, [54 GiB of expert slots](../../evidence/experiments/n1x-1017-ssd.md#adaptive-expert-cache) cut mean decode time 6.2–8.8% versus about 47.5 GiB. Preserve bank addresses for graph replay. Synchronize at batch boundaries, unmap trailing slots and retire their LRU entries before resuming. Refill new slots as misses. Use dedicated memory for pressure decisions because the Windows CUDA budget missed releases. Identical answers, reuse and draft counts survived a live shrink and recovery. [Backing](../../../native/windows/ds41-adaptive-cache.patch) · [Threshold tests](../../../native/windows/pressure.rs) · Compare with `bench-dspark.ps1 -Compare ExpertCache`.

On Windows N1X, CUDA over-budget events wake the [pressure worker](../../../native/windows/budget.rs).
Poll every second even with callbacks. A competing allocation left only
3,940 MiB dedicated free while the process still had 16,816 MiB of local
budget. Recheck both Windows segments, NVML and host headroom after
acquiring the bank lock. A prefill can outlast the competing allocation.
Count only scheduled polls toward growth. [Live pressure checks](../../evidence/experiments/n1x-1017-ssd.md#cuda-budget-notifications)

For balanced 1017 banks with 85.25 GiB dedicated free at allocation,
[one more step](../../evidence/experiments/n1x-1017-ssd.md#ssd-waits-and-a-fourth-cache-level)
removed 0.86–1.54 s of decode read waits for 3,342 MiB more mapped.
Keep the pressure floor and size each VMM span from the admitted ceiling.
Two sampled continuations occurred at both ceilings. Each matched across
resizing by FFN input hash. Deeper queues barely changed layer time and
longer retention saved bytes without reducing wall time.
[Patch](../../../native/windows/ds41-extra-banks.patch) ·
[Live comparison](../../../native/windows/bench-dspark.ps1) with `-Compare ExtraBanks`.

In [two N1X DeepSeek 1017 traces](../../evidence/experiments/n1x-1017-ssd.md#deepseek-1017-research-leads), four-row verification repeated 29–32% of expert selections. The slot cache already avoids duplicate reads within a layer. [Interleaving CUDA blocks](../../evidence/experiments/n1x-1017-ssd.md#verification-block-order) failed the second workload. Keep the existing launch order.

On N1X DeepSeek 1017 with direct reads and the default DSpark profile, score the next router on the current normalized FFN input for up to four rows. Stage one uncached expert from the first two ranks after issuing all confirmed reads. [Overlap the final read](../../evidence/experiments/n1x-1017-ssd.md#overlap-the-last-confirmed-read) only when it owns a separate slot. Launch any ready gate/up prefix first and flush that slot before returning. Rust decode fell 1.2% at 57.25 GiB with unchanged bytes and answers in both orders. Test with `bench-dspark.ps1 -Compare ReadOverlap`. Only reuse an exact source and size match. Wait for disk and CUDA before recycling the buffer. Keep predictions outside the slot map and LRU. [Four paired sessions](../../evidence/experiments/n1x-1017-ssd.md#next-layer-expert-reads) saved 4.3–6.0% of decode time for about 16 MiB pinned memory and 1.1–1.3% more total read bytes. [Router](../../../native/windows/ds41-predict.patch) · [Staging](../../../native/windows/ds41_expert_upload.hpp) · Test with `bench-dspark.ps1 -Compare PredictExperts`.

On N1X DeepSeek 1017, layer 20 is the last compressed KV writer. A zero-output tile can omit FFN rows outside the dependency window of the next checkpoint. Count all 128 final keys, the DSpark anchor, rollback and 127 prior keys per subsequent attention. Keep at least 1,024 rows for partial FFNs. Narrower projections changed live features and draft counts. [Implementation](../../../native/windows/ds41-decoder-rows.patch) · [Performance Boost comparisons and cache checks](../../evidence/experiments/n1x-1017-ssd.md#decoder-row-pruning) · [Restore test](../../../native/windows/test_decoder_rows.py)

For adaptive N1X 1017 DSpark batches of 1?4 rows, [queue gate and up early](../../../native/windows/ds41-early-gate.patch) at the [first confirmed down read](../../../native/windows/ds41_expert_upload.hpp). Require the final host weight callback, a device-only slot lookup and three matching bank views. Upload the slot map first. FIFO order puts all gate and up copies before the prefix. Queue the remaining graph on the same stream after down copies. Predicted-only hits retire without splitting. [Both orders](../../evidence/experiments/n1x-1017-ssd.md#early-gate-launch) saved 1.1?1.6% of mean decode time with matching answers, cache reuse and draft counts. A second stream added no consistent gain. Test with `bench-dspark.ps1 -Compare EarlyGate`. Disable with `DS4_N1X_EARLY_GATE=0`.

On the default adaptive N1X 1017 profile, [join the checkpoint tile](../../../native/windows/ds41-checkpoint.patch) for a single text prompt ending by 24,576 tokens. Serialize the prefix header and metadata before advancing KV. Stage the rolling tensor slices before the trailing tile writes each layer. Keep DSpark injection and row pruning split at the original checkpoint. [Both orders](../../evidence/experiments/n1x-1017-ssd.md#checkpoint-sweep) saved 49?62 GB of process reads with matching states and answers. Check with `bench-dspark.ps1 -Compare CheckpointSweep` and `test_decoder_rows.py --checkpoint`. Disable with `DS4_N1X_CHECKPOINT_SWEEP=0`.

The [four-tile extension](../../../native/windows/ds41-four-tiles.patch) applies to one active 1017 Q8_0 DSpark prompt on the default three-slot configuration. Stage each earlier tile's inputs before advancing KV. Group routers only while their FFNs remain live. Bound the start position to 16,384 tokens to limit workspace. [Both run orders](../../evidence/experiments/n1x-1017-ssd.md#four-tile-prefill) saved 72–147 GB of reads for up to 242 MiB more GPU memory per pair. Shared checkpoint state and logits matched. Check with `bench-dspark.ps1 -Compare SweepTiles` and `test_decoder_rows.py --four-tiles`. Set `DS4_N1X_SWEEP_TILES=2` to restore pairs.

For N1X DeepSeek 1017 with DSpark device capture, pair adjacent zero-output prompt tiles before copying host experts. Run both routers, upload each selected expert once and seed from the first tile. Stage the first tile's masks and Engram inputs before advancing the KV plan. Keep the drafter at the original microbatch width too. Widening its injection changed proposal scores. The [paired schedule](../../../native/windows/ds41-sweep.patch) saved 99–119 GB of process reads with matching answers, cache reuse and draft counts in [Performance Boost tests](../../evidence/experiments/n1x-1017-ssd.md#sharing-expert-reads). Check with `bench-dspark.ps1 -Compare LayerSweep`. Disable with `DS4_N1X_LAYER_SWEEP=0`.

For Windows N1X DeepSeek 1017 with two reads in flight, dispatching the shared FFN before the first read wait preserved expert routes, answers and continuation across six long sessions. Guide decode tied. Rust mean decode fell 2.8%, but the overlap runs varied by 5.24 s and had higher median clocks. Keep the existing scheduling until the benefit of splitting the graph is clear. [Timing and output checks](../../evidence/experiments/n1x-1017-ssd.md#shared-expert-overlap)

On N1X DeepSeek 1017 with 2,048-row batches, charge startup reads and displaced prompt seeds to any preload. The first eligible batch fills vacant slots from the experts it already needs. In [two full route replays](../../evidence/experiments/n1x-1017-ssd.md#expert-prewarming), preloading 16 experts per layer added 1.93–2.14 GB. Reordering only experts requested by that batch saved up to 2.62 GB in simulation. Keep equal prompt seeding pending a live speed comparison.

For SSD-backed N1X DeepSeek 1017, a wider prefill shares expert reads across more prompt rows. At 3,985 tokens, moving from 2,048 to 4,096 rows cut first-request reads from 221.06 to 145.54 GB. Check the cost of replaying the last batch on a changed question. The [N1X trials](../../evidence/experiments/n1x-1017-ssd.md#prompt-width) cover the memory cost, rollback policy and output differences. The final FFN can be omitted on chunks with zero requested logits after all KV writes and DSpark taps. Earlier layers still feed those writes.

On the mixed GLM 2K fixture with a 24 GiB expert pool, retaining recent routes moved first decode latency from 1.38–1.46 s to 0.51–0.53 s and decode from 2.14–2.21 to 2.47–2.48 tok/s. With a 10,000-slot pool, copying hot experts after *every* window reduced 8K prefill and made the whole 8K + 64 workload about 0.9% slower. Copy only at the final frontier and include its cost in the comparison. [GLM partial-offload campaign based on d96840cb](../../evidence/campaigns/2026-10/glm53-prefill-2026-10-08.md)

On Windows N1X, the split DeepSeek 1017 UD-IQ2_XXS already reads routed weights asynchronously. Grouping each gate/up/down triplet cut process read operations from 14,092 to 5,698 on a 71-token prompt plus 16 generated tokens, but the synchronous grouped reader increased mean response time from 14.43 to 29.04 seconds. XPRESS-Huffman saved 0.44% of expert storage and increased the mean to 158.54 seconds. Compare returned bytes and full request latency at the same device cache size when changing the reads. [N1X experiments](../../evidence/experiments/n1x-1017-ssd.md)

For the same N1X quant, an asynchronous gate/up pair plus early down read showed a startup cost even without decompression or hot-path CRCs. With DSpark, the first 71+16 request rose from 15.17 to 23.72 seconds on average. On the next 37+16 request, mean decode rose from 5.44 to 6.59 tok/s. Time cold starts and warm sequences separately; repeat in reverse prompt order before attributing the difference to request length. [Measurements](../../evidence/experiments/n1x-1017-ssd.md)

On the same N1X profile, [a third rank after two cached choices](../../evidence/experiments/n1x-1017-ssd.md#third-ranked-expert-prediction)
supplied useful bytes for 44–54% of guesses. Later layers did better across
three sessions, but usefulness varied with context. Scoring recent hits per
layer still added 2.30–2.37 GB per session without consistent decode gains.
Keep the two-rank search. Check whole-session time alongside blocked reads.
Operations spent 1.26 s less waiting but decoded slightly slower.

## Numerical constraints and performance bound

Use the logical forward width when dispatching arithmetic for staged experts. An eight-slot Gemma pool split wide prefill into one-row transfers. Selecting the decode kernel at each transfer moved 80-position NLL from 3.934 to 4.330. Keeping prefill arithmetic across the transfers brought it to 3.981 and restored the 96-token frontier. [Dispatch](../../../ds4_gemma4_graph.inc) · [Regression](../../../tests/test_gemma4_mix.py) · [GB10 controls and workload](../../evidence/campaigns/2026-12/gemma4-hvq-review.md)

For identical weight bytes and execution width, compare outputs between mapped and padded-cache paths, including eviction and failure cases. The ideal supply time is missed bytes divided by measured storage throughput, plus unhidden I/O latency. Observe logical reads, actual storage bytes, initial file residency and time to first token. A hit in the OS page cache can conceal a cold-file bottleneck. [Verification conditions](../../serving/ssd-streaming.md)

On N1X DeepSeek 1214 STC, prompt work can affect both expert misses and
floating-point order. The grouped path visits cached experts first and
adds their outputs in that order. Stopping old chunks at the last
compressor reduced misses from 9,794 to 7,697 on an 8,192-token ledger,
saving 17.10 GB of expert payload. A 36 vs 48 GiB LRU control on the
original path reproduced the small shift in token scores. [N1X results
and numerical check](../../../native/windows/stc/README.md#long-prompt-and-decode-changes-on-n1x)

On N1X 1214 STC the 57-byte entropy table bounds signed odd levels to
±39. Stage four signed bytes per vector in the existing output row,
then scale before the inverse transform. Keep fused dot accumulation in
original order with a vector load per four activations. The
corrected 8K prefill spent 107.73 vs 149.85 seconds in routed experts.
The 95-byte path still writes floats. [CUDA timings, scalar cross-check
and limitations](../../../native/windows/stc/README.md#cuda-expert-decoding)

## Implementation and evidence

[Rust admission and sizing](../../../crates/ds4-core/src/ssd.rs) · [GLM native supply](../../../ds4_glm53_stream.inc) · [Effective capacity check](../../../tests/test_glm53_ssd_stats.py) · [Resident index with SSD attention pages](../attention/msa.md)
