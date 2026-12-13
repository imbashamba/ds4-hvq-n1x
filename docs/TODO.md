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
3. [x] **Overlap confirmed down reads with gate/up compute.** At 54 GiB
   the Guide control spent 5.2 s waiting on down reads during decode.
   [Launching early](evidence/experiments/n1x-1017-ssd.md#early-gate-launch)
   on the existing stream saved 1.1–1.6% mean decode time in ordinary runs.
   A second stream and event added no consistent benefit. Timing variation
   in wide prefill dominated whole-session differences. Keep read-ahead,
   FP32 routing, the existing buffers and resize barriers.
4. [x] **Evaluate DSpark depth against cost.** Keep three at 0.55.
   [Cost-based verification](evidence/experiments/n1x-1017-ssd.md#dspark-depth-and-confidence)
   saved 0.35 s on Operations but lost 0.50 s on exact copy. Depth two
   helped open-ended decode with different answers. No cutoff optimum
   established. Rejection positions matched. All sampled variants missed
   the same sort order. [CCAMoE](https://arxiv.org/abs/2611.28550)
5. [x] **Skip expired attention after FFN pruning.** Stop each tile after
   its last required key write. [Five pairs](evidence/experiments/n1x-1017-ssd.md#expired-attention)
   saved 5.5% mean Guide and 1.9% mean Operations initial prefill time.
   One Operations pair regressed 5.2%. Live state, logits, checkpoints
   and both divergent restores matched. Enabled with decoder pruning.
6. [x] **Feed compact indices to sparse FlashAttention.** Reuse the SM 12.1
   single-query gather with sorted visible IDs, sinks and the raw window.
   [Two orders](evidence/experiments/n1x-1017-ssd.md#compact-sparse-attention)
   saved 8.6% and 1.9% on cached prefill at 58,794 reused tokens. Both
   20K comparisons lost. Enable at 32,768 compressed keys and 256 queries.
   Keep clock locking optional and confined to benchmarks.
7. [x] **Evaluate sampled DSpark proposals.** [Keep argmax proposals](evidence/experiments/n1x-1017-ssd.md#sampled-dspark-proposals).
   At temperature and top-p 1.0, sampling ten candidates lost both Boost
   Guide comparisons. Keep the target sampler independent of draft policy.
8. [ ] **Qualify accuracy independently.** [Two seeds and eight tasks](evidence/experiments/n1x-1017-ssd.md#independent-sampling-checks)
   scored 11/16 at the HTTP defaults and 10/16 with both filters off.
   With working and a longer allowance both scored 4/4 on math. Keep
   current settings pending a larger sample.
   [1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)
   and the GGUF specify temperature and top-p 1.0. Start from [Unsloth's
   llama.cpp settings](https://unsloth.ai/docs/models/deepseek-v4.1-flash)
   with top-k and min-p disabled. For greedy reproducibility,
   test consistent verification near ties. A diagnostic 0.1 logit gap flagged
   15/448 original and 12/448 smaller-draft decisions including token 43.
   Measure earlier KV drift before replaying one position. Calibrate against
   same-host numerical noise. [MarginGate](https://arxiv.org/abs/2605.30218)
9. [ ] **Add memory-budget notifications.** Probe Windows CUDA over-budget
   callbacks, wake the worker and recheck dedicated, shared and host pressure.
   Keep polling and 4/8 GiB hysteresis. Verify delayed release during prefill,
   recovery, unavailable notifications and competing allocations.
   [RTX Spark memory guide](https://docs.nvidia.com/rtx-spark/rtx-spark-porting-guide/latest/uma/umacuda.html)
10. [x] **Profile Blackwell expert kernels.** [Route replay and full sessions](evidence/experiments/n1x-1017-ssd.md#blackwell-expert-tiles)
    ruled out two-block sharing. TMA staging varied by shape.
    Four-row tiles saved 7.7% on eligible kernels but lost three of four
    decode comparisons. Keep the existing IQ1_S, IQ2_XXS and IQ2_S paths.

11. [x] **Reduce SSD waits during decode.** [A fourth adaptive level](evidence/experiments/n1x-1017-ssd.md#ssd-waits-and-a-fourth-cache-level)
    saved 0.86–1.54 s of blocked time and 3.8–4.0% decode time with
    3,342 MiB more mapped. Keep the current queue depth and eviction policy.
12. [x] **Submit predicted reads earlier.** [Overlap the last confirmed read](evidence/experiments/n1x-1017-ssd.md#overlap-the-last-confirmed-read).
    Rust decode improved in both orders at both cache sizes. The clean
    57.25 GiB build saved 1.2% on decode with unchanged read volume.
13. [x] **Trace the sampled Guide variation.** At lookup 8,550 two layer 32
    [attention rows tied for last place](evidence/experiments/n1x-1017-ssd.md#guide-attention-cutoff-ties).
    Radix selection chose the lower ID in 33/33 replays. Two fresh 54 GiB
    runs matched both answers, draft counts and all six checkpoints.
14. [x] **Measure missing prediction coverage.** [Third choices](evidence/experiments/n1x-1017-ssd.md#third-ranked-expert-prediction)
    were useful 44–54% of the time. Adaptive reads added 2.30–2.37 GB
    without a repeatable decode gain. Keep one prediction from two ranks.
    A second unrestricted guess previously
    [hit only 39%](evidence/experiments/n1x-1017-ssd.md#next-layer-expert-reads).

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
