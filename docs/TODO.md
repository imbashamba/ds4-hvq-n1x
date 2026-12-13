# TODO

## N1X DeepSeek V4.1 Flash 1017 performance

### Next experiments in execution order

Baseline `a19a758b` on Windows ARM64, CUDA 13.5, RTX Spark N1X (SM 12.1).
Use the six original UD-IQ2_XXS shards, Q8_0 DSpark, three 250K slots,
up to three proposals at 0.55, four 2,048-row tiles plus a checkpoint tile and the
[adaptive cache](evidence/experiments/n1x-1017-ssd.md#adaptive-expert-cache).
Keep FP32 routers and sensitive reductions. Separate one active chat from
concurrency tests. Compare fresh servers in both orders on independent
8K+ sessions and cached continuations. Record power mode, clocks, pressure,
reads, prefill, decode, wall time, accepted tokens, answer hashes and reuse.
Benchmark at a stable 54 GiB for routine comparisons. Cover the other levels
in model-free checks. Reserve live pressure tests for changes to allocation
or resizing. Replay estimates are hypotheses. Require live timings before adoption.

1. [x] **Rebalance the seven expert banks.** [Both orders](evidence/experiments/n1x-1017-ssd.md#expert-bank-allocation)
   cut decode time 2.2–2.7% at 54 GiB. Enabled for the matching adaptive layout.
   Sized by bytes saved per extra slot, the new allocation moves
   `+100,+30,+60,+100,-50,-242,+80` slots
   in the 1017 group order. On older Guide and Rust training traces at 54 GiB,
   narrow reads fell 100.45 → 95.37 and 115.87 → 110.13 GB. Net savings
   after wide reads were 4.37 and 5.29 GB. Tested all three levels in replay
   and the upper transition live. Fixed budgets and narrow batch admission
   stay unchanged. [MoE-CORE](https://arxiv.org/abs/2610.01950)
2. [x] **Share reads across rollback checkpoints.** [Both orders](evidence/experiments/n1x-1017-ssd.md#checkpoint-sweep)
   saved 49–62 GB and cut mean session time by 7.5–11.6%. Enabled on the
   default adaptive profile. In layers 0–19 alone,
   54 GiB replay found 28.00 of 28.73 GB (Guide) and 30.92 of 32.38 GB
   (Rust) of cold weights in the final 2,044 rows also in the prior sweep.
   After #1 the [updated overlap](evidence/experiments/n1x-1017-ssd.md#checkpoint-read-overlap)
   is 25.54 GB on Guide, 28.44 GB on Rust and 27.35 GB on Operations.
   Checkpoint hashes, answers and edits on either side matched. The largest
   paired peak increase was 513 MiB. On the 20,635-token
   review, 2,048 + 154 + 2,044 rows start at 16,385, one past the four-tile
   cutoff. [Layered prefill](https://arxiv.org/abs/2510.08055)
3. [ ] **Overlap confirmed down transfers with gate/up compute.** Time exposed
   waits again at 54 GiB. [Earlier fills](evidence/experiments/n1x-1017-ssd.md#next-layer-expert-reads)
   took 61–62% of decode before cache growth. Queue gate/up as soon as ready,
   transfer down on a separate stream, wait at consumption and before buffer
   reuse or resizing. Preserve predicted reads and graph dependencies.
   This differs from the shared-expert trial. [CUDA events](https://docs.nvidia.com/cuda/archive/13.5.0/cuda-runtime-api/cuda_runtime_api/group__CUDART__STREAM.html)
4. [ ] **Adapt DSpark depth to cost.** Guide accepted 72/90, 48/63,
   34/47 at positions 1–3. Its Python continuation accepted 57/73, 37/55,
   16/33, counting suffixes lost to earlier rejections. Compare depths
   1–3 at 0.55. Predict milliseconds per committed token from confidence,
   recent acceptance, misses, transfer latency and verification time. Check
   state after every rejection and sampled output quality. [CCAMoE](https://arxiv.org/abs/2611.28550)
5. [ ] **Measure expired attention after FFN pruning.** Two early tiles
   drop 38,912 FFN rows each. Profile up to 77,824 attention layer-rows
   across layers 21–39 per 8,192 tokens. Skip only demonstrably dead work.
   Preserve compressed writes, raw windows, taps, anchor and rollback.
   Check live states and divergent restores. Keep remaining projection shapes.
6. [ ] **Feed compact indices to sparse FlashAttention.** Wide prefill builds
   dense masks and CUDA reconstructs indices. At 2,048 queries × 65,536 keys,
   F16 mask storage is 256 MiB versus 4 MiB for 512 int32 IDs per query
   before unions. Profile mask, compaction, concatenation and attention
   separately on 64K/128K prefixes. Preserve sorted IDs, per-query validity,
   sinks, padding and the 128-row window. Adapt the [FlashMLA interface](https://github.com/deepseek-ai/FlashMLA)
   to SM 12.1. Check dispatch before assuming kernel compatibility.
7. [ ] **Evaluate sampled DSpark proposals.** The 1017 sidecar has no Markov
   head. It proposes argmax and verifies by target sample-and-match.
   Estimate overlap using the existing ten draft candidates. For nonzero
   temperature draw from normalized proposals and pass the exact distribution
   to the residual verifier. Test target distributions, grammar, tools,
   rollback and timings. Keep greedy controls. [Speculative sampling](https://arxiv.org/abs/2211.17192)
8. [ ] **Qualify accuracy independently.** Check effective request defaults.
   [1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)
   and the GGUF specify temperature and top-p 1.0. Compare backend top-k 40
   and min-p 0.05 with both filters disabled. Score independent factual,
   executable, math and tool answers across seeds. For greedy reproducibility,
   test consistent verification near ties. A diagnostic 0.1 logit gap flagged
   15/448 original and 12/448 smaller-draft decisions including token 43.
   Measure earlier KV drift before replaying one position. Calibrate against
   same-host numerical noise. [MarginGate](https://arxiv.org/abs/2605.30218)
9. [ ] **Add memory-budget notifications.** Probe Windows CUDA over-budget
   callbacks, wake the worker and recheck dedicated, shared and host pressure.
   Keep polling and 4/8 GiB hysteresis. Verify delayed release during prefill,
   recovery, unavailable notifications and competing allocations.
   [RTX Spark memory guide](https://docs.nvidia.com/rtx-spark/rtx-spark-porting-guide/latest/uma/umacuda.html)
10. [ ] **Profile Blackwell expert kernels.** N1X reports 48 SMs, 24 MiB L2,
    99 KiB opt-in shared memory per block, one asynchronous copy engine,
    mapped host memory, VMM, tensor maps and cluster launch. Concurrent
    managed access is unavailable. Isolate IQ1_S, IQ2_XXS and IQ2_S with
    real routes and widths. Test TMA staging, cluster reuse and occupancy
    against existing kernels. Gate arithmetic changes on logits, NLL and
    output quality. Recheck both phases on the full model.

### Prior decisions

- [x] **Share prompt reads across four tiles.** [Both run orders](evidence/experiments/n1x-1017-ssd.md#four-tile-prefill) saved 13–17% wall time with matching answers and draft counts.
- [x] **Profile repeated expert selections during DSpark verification.** [Reordering CUDA blocks](evidence/experiments/n1x-1017-ssd.md#verification-block-order) failed to improve Rust decode consistently.
- [x] **Evaluate the smaller 1017 draft as a replacement.** [Crossed proposal replay](evidence/experiments/n1x-1017-ssd.md#smaller-dspark-draft) explained the wording change. Keep the original pending broader accuracy tests.
- [x] **Resize the expert cache under pressure.** [Tested 54 GiB](evidence/experiments/n1x-1017-ssd.md#adaptive-expert-cache) on both long workloads and confirmed live shrink and recovery.
- [x] **Inspect rendered prompts locally.** [Seven encoder cases](evidence/experiments/n1x-1017-ssd.md#local-prompt-inspection) matched with the opt-in enabled.

Use the six-shard Unsloth UD-IQ2_XXS GGUF with the Q8_0 DSpark sidecar. The reference for these experiments is [antirez/ds4 at 68112aaa](https://github.com/antirez/ds4/tree/68112aaa8e8edefd8657d7f7a648c8f98666ed12). Record each decision in the [N1X measurements](evidence/experiments/n1x-1017-ssd.md).

- [x] **Prune low-confidence DSpark proposals.** The N1X DeepSeek server defaults to 0.55 after the [cutoff sweep](evidence/experiments/n1x-1017-ssd.md#dspark-confidence). Continue comparing with zero on independent sessions and sampled tool calls. [Reference](https://github.com/antirez/ds4/commit/a51e6ec)
- [x] **Evaluate startup prewarming.** [Full cache replay](evidence/experiments/n1x-1017-ssd.md#expert-prewarming) increased total reads at every tested preload size. Keep equal prompt seeding. A separate idea for a live A/B is prioritizing 64 previously frequent experts that the prompt already uses.
- [x] **Evaluate Engram deduplication.** Keep the Windows page merging. [Two long sessions](evidence/experiments/n1x-1017-ssd.md#engram-row-reuse) showed repeated IDs in one of 391 decode batches. All CPU gathers together cost at most 0.154% of first-prompt time. [Reference](https://github.com/antirez/ds4/commit/e3137ce)
- [x] **Evaluate overlap of confirmed reads and shared-expert compute.** [Six long sessions](evidence/experiments/n1x-1017-ssd.md#shared-expert-overlap) tied on guide decode. Rust decode improved in both pairs but varied more between runs. Keep the scheduler unchanged pending a comparison at matched clocks. [Reference](https://github.com/antirez/ds4/commit/3df94e1)
- [x] **Skip rejected index blocks.** Enabled by default to favor decode. [Selected rows and logits matched](evidence/experiments/n1x-1017-ssd.md#candidate-mask-checkpoint). Full-model timing without readbacks remains open. [Reference](https://github.com/antirez/ds4/commit/c7bb2d7)
- [x] **Share expert reads across prompt tiles.** Enabled for the default DSpark profile. [Performance Boost tests](evidence/experiments/n1x-1017-ssd.md#sharing-expert-reads) saved 99–119 GB per conversation at fixed 2,048-row arithmetic. [Reference](https://github.com/antirez/ds4/commit/e9e1baa)
- [x] **Prune unused decoder rows during prefill.** [Enabled with the 1017 DSpark profile](evidence/experiments/n1x-1017-ssd.md#decoder-row-pruning). Keep at least 1,024 rows in partial FFNs. Verified the raw window, compressed state, live DSpark features and [checkpoint restores](../native/windows/test_decoder_rows.py). [Reference correction](https://github.com/antirez/ds4/commit/ae40c5c)
- [x] **Predict next-layer expert reads.** Stage one cold expert from the top two ranks on the default DSpark profile. [Four paired trials](evidence/experiments/n1x-1017-ssd.md#next-layer-expert-reads) cut mean decode time 4.3–6.0% with 1.1–1.3% more process reads. [Reference](https://github.com/antirez/ds4/commit/a646358)
- [x] **Evaluate index query reuse.** Retain 32-key tensor-core tiles. The eight-key vector mappings lost at 21K keys. A wider tensor-core alternative [lost both quiet pairs](evidence/experiments/n1x-1017-ssd.md#index-query-reuse). [Reference](https://github.com/antirez/ds4/commit/d61aa0c)
