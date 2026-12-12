# TODO

## N1X DeepSeek V4.1 Flash 1017 performance

Use the six-shard Unsloth UD-IQ2_XXS GGUF with the Q8_0 DSpark sidecar. The reference for these experiments is [antirez/ds4 at 68112aaa](https://github.com/antirez/ds4/tree/68112aaa8e8edefd8657d7f7a648c8f98666ed12). Record each decision in the [N1X measurements](evidence/experiments/n1x-1017-ssd.md).

- [x] **Prune low-confidence DSpark proposals.** The N1X DeepSeek server defaults to 0.55 after the [cutoff sweep](evidence/experiments/n1x-1017-ssd.md#dspark-confidence). Continue comparing with zero on independent sessions and sampled tool calls. [Reference](https://github.com/antirez/ds4/commit/a51e6ec)
- [x] **Evaluate startup prewarming.** [Full cache replay](evidence/experiments/n1x-1017-ssd.md#expert-prewarming) increased total reads at every tested preload size. Keep equal prompt seeding. A separate idea for a live A/B is prioritizing 64 previously frequent experts that the prompt already uses.
- [x] **Evaluate Engram deduplication.** Keep the Windows page merging. [Two long sessions](evidence/experiments/n1x-1017-ssd.md#engram-row-reuse) showed repeated IDs in one of 391 decode batches. All CPU gathers together cost at most 0.154% of first-prompt time. [Reference](https://github.com/antirez/ds4/commit/e3137ce)
- [x] **Evaluate overlap of confirmed reads and shared-expert compute.** [Six long sessions](evidence/experiments/n1x-1017-ssd.md#shared-expert-overlap) tied on guide decode. Rust decode improved in both pairs but varied more between runs. Keep the scheduler unchanged pending a comparison at matched clocks. [Reference](https://github.com/antirez/ds4/commit/3df94e1)
- [x] **Skip rejected index blocks.** Enabled by default to favor decode. [Selected rows and logits matched](evidence/experiments/n1x-1017-ssd.md#candidate-mask-checkpoint). Full-model timing without readbacks remains open. [Reference](https://github.com/antirez/ds4/commit/c7bb2d7)
- [x] **Share expert reads across prompt tiles.** Enabled for the default DSpark profile. [Performance Boost tests](evidence/experiments/n1x-1017-ssd.md#sharing-expert-reads) saved 99–119 GB per conversation at fixed 2,048-row arithmetic. [Reference](https://github.com/antirez/ds4/commit/e9e1baa)
- [ ] **Prune unused decoder rows during prefill.** Zero-output chunks skip the last FFN. Preserve all 128 terminal raw rows, compressed state, DSpark captures and checkpoint restores before extending to earlier layers. [Correction and regression cases](https://github.com/antirez/ds4/commit/ae40c5c)
- [ ] **Predict next-layer expert reads.** The router probe hit 2,772 of 4,619 guesses. Test fewer guesses and charge wasted bytes and router time before enabling speculative I/O. [Reference](https://github.com/antirez/ds4/commit/a646358)
- [ ] **Reuse index queries across keys.** Compare the existing CUDA vector and tensor-core paths with the eight-key warp mapping at long context. [Reference](https://github.com/antirez/ds4/commit/d61aa0c)
