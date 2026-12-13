# TODO

## N1X DeepSeek V4.1 Flash 1017 performance

- [x] **Share prompt reads across four tiles.** [Both run orders](evidence/experiments/n1x-1017-ssd.md#four-tile-prefill) saved 13–17% wall time with matching answers and draft counts.
- [x] **Profile repeated expert selections during DSpark verification.** [Reordering CUDA blocks](evidence/experiments/n1x-1017-ssd.md#verification-block-order) failed to improve Rust decode consistently.
- [x] **Evaluate the smaller 1017 draft as a replacement.** [Crossed proposal replay](evidence/experiments/n1x-1017-ssd.md#smaller-dspark-draft) explained the wording change. Keep the original pending broader accuracy tests.
- [x] **Resize the expert cache under pressure.** [Tested 54 GiB](evidence/experiments/n1x-1017-ssd.md#adaptive-expert-cache) on both long workloads and confirmed live shrink and recovery.
- [x] **Inspect rendered prompts locally.** [Seven encoder cases](evidence/experiments/n1x-1017-ssd.md#local-prompt-inspection) matched with the opt-in enabled.
- [ ] **Score open-ended answers.** Check factual claims and executable examples against independent references across prompts and seeds before changing the draft.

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
