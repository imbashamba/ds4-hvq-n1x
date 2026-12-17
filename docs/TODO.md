# TODO

As of 2026-12-16, focus N1X optimization on 1214 hVQ. The STC2 and
1017 sections preserve earlier measurements and decisions.

## N1X DeepSeek V4.1 Flash 1214 hVQ

Use `ds41f-1214-hVQ` at `55d3b3e4` as the [baseline](evidence/experiments/n1x-1214-hvq.md).
Compare fresh servers in both orders with new and repeated prompts.
Track time to first token, total wall time, prefill and decode rates,
peak GPU use and minimum free RAM. Check answers and tool results.

1. [x] **Add a multi-turn OpenCode benchmark.** The [HTTP session](evidence/experiments/n1x-1214-session.md)
   checks five turns through 17,414 tokens, including a rejected edit,
   retry and tool results. Record cached tokens and latency per turn.
2. [x] **Test a persistent Engram reader pool.** [Four readers](evidence/experiments/n1x-1214-session.md#engram-readers)
   kept row order after rejection. Keep opt-in. Compare serial reads,
   the [single async worker](evidence/experiments/n1x-1214-hvq.md#asynchronous-engram-reads)
   and bounded parallel reads during decode. Measure time blocked at
   each layer and check row order after draft rejection.
3. [x] **Tune adaptive DSpark verification.** [Three, five, off and automatic](evidence/experiments/n1x-1214-session.md#verification-width)
   matched tool, arithmetic and code tokens. Confidence thresholds
   cut graph captures but slowed both first mixed passes. Keep automatic.
4. [x] **Stream VQ alignment during weight loading.** [Four bounded buffers](evidence/experiments/n1x-1214-session.md#staged-alignment)
   relocated 46,080 payloads. GPU table and header checks passed with
   3.57 GiB minimum host headroom. Opt in with `DS41_N1X_STREAM_VQ=1`.
5. [x] **Check FP8 expert prefill eligibility.** [39 layers qualified](evidence/experiments/n1x-1214-session.md#precision-comparison).
   Both orders improved 8K and 16K prefill. The 16K mean KL exceeded
   the local BF16 chunk-size control. Keep FP8 opt-in.
6. [x] **Reuse partial KV prefixes.** [Edited 8K suffix](evidence/experiments/n1x-1214-session.md#edited-ledger)
   reused 6,144 or 7,168 tokens. Compressed state, logits and answers
   matched fresh prefill. Opt in with `DS41_N1X_PREFIX=1`.
7. [x] **Reduce GPU scratch memory.** [Sharing prefill buffers](evidence/experiments/n1x-1214-session.md#scratch-memory)
   saved 224 MiB of scratch at 17K with matching decode. Overall GPU
   peaks stayed flat. Keep `DS41_N1X_SHARE_SCRATCH=1` opt-in.
8. [x] **Evaluate a bounded Engram row cache across turns.** [Two passes](evidence/experiments/n1x-1214-session.md#engram-readers)
   hit 32–36% with 8 MiB total. No repeatable speed gain over Windows caching.
9. [x] **Overlap weight loading with initialization.** [Concurrent vision hashing](evidence/experiments/n1x-1214-session.md#startup)
   removed about one second after model load. First answers were
   1.64 s slower and 0.33 s faster. Leave overlap off by default.
10. [x] **Profile CUDA graph dispatch.** [Per-width timings](evidence/experiments/n1x-1214-session.md#graph-dispatch)
    identified Engram preparation as the main wait. All 192 tokens
    matched eager execution across 16,384 with fixed and automatic widths.

## N1X DeepSeek V4.1 Flash 1214 performance and correctness

**Archived STC2 work.** Retired the low-headroom sweep and the matched
16K tool and records comparison before qualification. Mode 3 remains opt-in.

Start with [STC2 2.19](../native/windows/stc/README.md) (`ds41f`), CUDA 13.5,
48 GiB of expert slots, 262,144 context and three DSpark proposals.
Use the existing shards. Keep FP32 reductions. Compare fresh processes in
both orders at matched power and clock conditions. Record prefill, cached
follow-up, decode, wall time, misses, blocked reads, memory and acceptance.
Check 8K retrieval, resend and continuation, then a varied 16K+ tool session.
Compare frontier KL, teacher-forced NLL and top-1 with the local chunk-size
noise floor when arithmetic changes. Check actual answers and tool results.
Qualify 1.5 separately. External speedups are workload-specific.

1. [x] **Sweep the compressed prefix by layer.** [Join the tail](evidence/experiments/n1x-1214-prefix.md)
   through layers 0–19 when five or six compressed tiles remain and the
   full tail fits one pass. On 9,177 Rust tokens both orders improved.
   Mean prefill fell 7.6% and misses fell 60.4%. All 25 forced top tokens
   matched. Keep separate sweeps diagnostic.
   - [x] Test [split tails at 16K](evidence/experiments/n1x-1214-prefix.md#wide-sweep).
     Opt-in mode 3 cut 44,952 expert loads to 13,368. Prefill saved
     37.54 and 29.62 s in two pairs and lost 6.02 s on the first.
     All 128 forced guide positions matched the reference top token.
   - [x] [Overlap Engram lookups at layers 1 and 14](evidence/experiments/n1x-1214-engram.md).
     Mean prefill fell 17.9% across four fresh 8K manifests. Both
     repeated prompts matched all logged logits and replies.
   - [x] [Queue across single-tile passes](evidence/experiments/n1x-1214-engram.md#across-single-tile-passes).
     Two tiles per layer cut prefill 10.4% at 8,520 and 13.0% at
     16,384 tokens. Low GPU samples fell from 50 to five. Enabled on
     STC2 within the original four-tile budget.
   - [x] [Batch expert work across three tiles](evidence/experiments/n1x-1214-ffn.md).
     Warm 9,177-token prefill fell 21.8% for 232 MiB extra GPU scratch.
     All six HTTP runs matched. Keep `DS4_STC_FFN_BATCH=1` opt-in.
   - [x] [Compare sampled code and tools](evidence/experiments/n1x-1214-tool-replay.md).
     Grouping matched both 9,231-token code answers but missed both
     mixed-context code questions. Keep grouping opt-in.
2. [x] **Round-trip tool calls.** Compare streamed and complete messages
   against [the 1214 encoder](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)
   and [deepseek-recipe](https://github.com/deepseek-ai/deepseek-recipe).
   Check the first differing token on replay. Three follow-ups lost 52
   tokens each. Test duplicated separators, JSON key order, parallel calls,
   reasoning and edited arguments. Preserve genuine prose and client edits.
   The separator fix passes the pinned tokenizer round trip at effort 90.
   The live 2.19 time check reused all 323 prior tokens on tool return.
   [Replay unchanged parallel calls](evidence/experiments/n1x-1214-tool-replay.md)
   with up to 1 MiB of sampled DSML. All six result turns reused
   every prior token. Typed edits fall back to the pinned template.
3. [x] **Select attention keys on CUDA.** Profile score readback and CPU
   selection at 8K, 64K and 262K. Adapt [DeepSelect](https://github.com/deepseek-ai/DeepSelect)
   for FP32 top-512, newest-block retention and stable ties. Compare ordered
   IDs and logits given [SGLang's ordering report](https://github.com/sgl-project/sglang/issues/46798).
   [Measured on 2.19](evidence/experiments/n1x-1214-select.md). Wide prefill
   tiles use stable FP32 selection by default. All 59 logit hashes matched.
   64K and 262K checks used synthetic tiles. Keep the layer-20 block
   reduction on CPU and qualify 1.5 separately before enabling it there.
4. [x] **Price DSpark verification** using [DeepInfer](https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md).
   [Adaptive depth on 2.19](evidence/experiments/n1x-1214-dspark.md)
   saved 4.5% across three sampled decodes but cost 6.1–6.5% on warm
   greedy replay. Keep three fixed. Test the opt-in scheduler on varied
   tool sessions before considering a default change.
5. [x] **Allocate expert slots by reuse per byte.** Keep shared LRU.
   [Per-layer and protected caches](evidence/experiments/n1x-1214-battery.md#expert-cache)
   increased Rust edit misses. Batch confirmed verification misses on
   2.19. The ledger needed 39% fewer read batches.
6. [x] **Overlap independent CUDA work.** On 2.19, prepare the shifted
   mHC input alongside coefficient work. [Measured prefix mixing](evidence/experiments/n1x-1214-battery.md#balanced-runs)
   fell from 7.69–7.87 to 4.94–5.05 s.
7. [x] **Verify copied draft tokens.** [Copy plus DSpark](evidence/experiments/n1x-1214-battery.md#copy-proposals)
   saved 1.8% on the Rust edit with more misses. The time tool offered
   no usable copy. Keep opt-in and test varied sampled edits before adoption.
8. [x] **Reduce decoder work without removing dependencies.** The
   [per-layer bound](evidence/experiments/n1x-1214-battery.md#decoder-dependency-bound)
   removed 16 of 60 ledger decoder tile visits. Compressed history matched
   and 22 forced positions retained top-1. Keep approximate replay separate.
9. [x] **Compare sampling at effort 90.** [Two seeds on three tasks](evidence/experiments/n1x-1214-sampling.md)
   passed at top-p 0.95 and 1.0 with enough room. At 384 tokens, 0.95
   truncated one reply and 1.0 truncated two. Keep temperature 1 and
   top-p 0.95. Guided replay added no correct answers and the diagnostic
   took 28.2% longer on Rust prefill.

## N1X DeepSeek V4.1 Flash 1017 performance

### Archived experiments

Retired the concurrent checkpoint investigation after the isolated
warmup and two requests. The [earlier three-client result](evidence/experiments/n1x-1017-vs-1214.md)
remains unexplained. No scheduler change was made.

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
8. [x] **Qualify accuracy independently.** [Two seeds and eight tasks](evidence/experiments/n1x-1017-ssd.md#independent-sampling-checks)
   scored 11/16 at the HTTP defaults and 10/16 with both filters off.
   With working and a longer allowance both scored 4/4 on math. Keep
   current settings pending a larger sample.
   [1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)
   and the GGUF specify temperature and top-p 1.0. The comparison used
   [Unsloth's settings](https://unsloth.ai/docs/models/deepseek-v4.1-flash).
   [Greedy replay](evidence/experiments/n1x-1017-ssd.md#greedy-verification-near-ties)
   found KV differences from the first generated position. Splitting the
   last batch disagreed with single-row decoding from the start. Keep
   verification unchanged. [MarginGate](https://arxiv.org/abs/2605.30218)
9. [x] **Add memory-budget notifications.** [Live pressure checks](evidence/experiments/n1x-1017-ssd.md#cuda-budget-notifications)
   confirmed delayed release, stale request cancellation and recovery.
   Keep one-second polling and 4/8 GiB hysteresis. Driver registration
   worked. Only synthetic events exercised early wakeup.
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
