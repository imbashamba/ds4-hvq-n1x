# What the single DGX Spark changes for N1X

Reviewed the [single-Spark release](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark/blob/b08c3201e943558f85cfce5b90d933b53051b542/README.md) at `b08c3201` on
2026-12-17. I compared the patch sets with the [two-Spark review](n1x-1214-mia.md)
and checked our local 1214 GGUF header, CUDA code and server traces.
76 of the 102 patch files match the earlier snapshot byte for byte
after newline normalization. The rest include renumbered work. I did
not run TensorFold or download EXL3 weights.

**The layer 20 experiment is complete.**
The relevant model dimensions match. A [boundary test](../../benchmarks/ds41-hvq-n1x-1214-2026-12-16/indexer.md#layer-20-block-selection-at-16k)
found a case where the CUDA selector filled spare slots with excluded
blocks. The [shared selector](../../benchmarks/ds41-hvq-n1x-1214-2026-12-16/indexer.md#parallel-block-and-token-selection)
keeps scoring, skips radix passes when all blocks fit and preserves
holes. The separate check for contiguous lists had mixed timings.

## Layer 20 and the 16K boundary

[Mia patch 0090](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark/blob/b08c3201e943558f85cfce5b90d933b53051b542/zig/patches-upstream/0090-dsv41-0078-L20-identity-candidates-ctx-16-384-exact-.patch) keeps token scoring but
bypasses the intermediate block list when the entire candidate range
fits. Our [earlier experiment](../../benchmarks/ds41-hvq-n1x-1214-2026-12-16/indexer.md)
could skip scoring itself when all visible **tokens** fit the final
selection. These limits come from different fields.

| Local 1214 hVQ GGUF field | Value |
|---|---|
| Main layers | 40, numbered 0–39 |
| KV sources | 2, 8, 14, 20 |
| Index sources | 2, 8, 14, 20, 24, 28, 32, 36 |
| Candidate source | 20 |
| Compression ratio at layers 20, 24, 28, 32, 36 | 1 |
| Candidate blocks × positions | 2,048 × 8 = 16,384 |
| Final index selections | 512 |

At 8,192 positions, 1,024 blocks fit and the later layers can still
need the best 512 **tokens**. At 16,385 positions there are 2,049
blocks, so the source can drop one. Read the limits from the
[model metadata](../../../crates/ds4-core/src/v41.rs#L325). Check the
end of the entire [CUDA graph bucket](../../../ds4_ds41_graph.inc#L228),
including the verification batch. A graph captured below the boundary
may be replayed for a later position.

Our [Python reference](../../../tools/vq_calib/ds41_ref.py#L448)
already omits candidate filtering when all blocks fit. The
[server](../../../ds4_ds41_forward.inc#L1033) still builds a list at
layer 20 and passes it to later indexers. The
[CUDA kernel](../../../cuda/ds41_indexer.cuh#L239) pins the newest
visible block but can omit another block containing only NaNs or
negative infinities. Dense scoring at a later layer could then admit
a token the compact path excluded. This rules out unconditional
bypass. Tests with missing blocks, ties and partial blocks passed
on direct execution and graph replay through the 16K boundary.

## Other experiments in priority order

1. **Schedule busy experts first.** [Patch 0098](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark/blob/b08c3201e943558f85cfce5b90d933b53051b542/zig/patches-upstream/0098-dsv41-0087-x3gm3-L2-128B-weight-streaming-ca-activat.patch) combines
   ordering by token count with cache hints. Test just the order of
   independent BF16 work items first. Leave the
   [pair map and weighted reduction](../../../cuda/ds41_vq_prefill.cuh#L193)
   in their current order. The [local kernel](../../../cuda/ds41_vq_prefill_mma.cuh)
   already has L2 prefetch. Measure any new hints separately, including
   the host scheduling cost, on skewed and even routing. The
   [N1X trial](../../benchmarks/ds41-hvq-n1x-1214-2026-12-16/expert-order.md)
   matched all intermediate values. The 8K and 24K results gave no
   consistent reason to change the scheduling order.
2. **Release memory before refusing a request.** Mia's
   [pressure guard](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark/blob/b08c3201e943558f85cfce5b90d933b53051b542/zig/patches-upstream/0088-server-add-zero-fork-5-state-hysteresis-unified-memo.patch) uses distinct thresholds for entering
   and leaving a low-memory state. [Patch 0102](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark/blob/b08c3201e943558f85cfce5b90d933b53051b542/zig/patches-upstream/0102-server-0091-configurable-memory-guard-thresholds-and.patch) makes
   them configurable. Our interrupted cold request had 4,585 MiB
   available against 4,892 MiB required. The
   [cold replay](../../benchmarks/ds41-hvq-n1x-1214-2026-12-16/admission.md)
   reduced the threshold to 3,088 MiB by budgeting for the same KV
   positions as generation. It kept the full prefill allocation,
   separate image budget and 2× margin. Test pressure again if we
   decide to retain attention buffers between requests.
3. **Make retention conditional.** [Patch 0100](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark/blob/b08c3201e943558f85cfce5b90d933b53051b542/zig/patches-upstream/0100-dsv41-0089-persistent-PF_4K-workspace-TF_DSV41_PF_4K.patch) keeps a
   prefill workspace only above a memory floor. Their
   [configuration](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark/blob/b08c3201e943558f85cfce5b90d933b53051b542/scripts/config.sh#L219-L233) leaves both
   4K mode and retention off. For our proposed 512 MiB attention
   buffers, compare a single retained pair with immediate release.
   Evict on pressure, test short-to-long transitions and include idle
   memory in the result. A refusal or a stale graph pointer outweighs
   a small teardown win.

## Which savings transfer

- [Paged RoPE](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark/blob/b08c3201e943558f85cfce5b90d933b53051b542/zig/patches-upstream/0085-dsv41-vmm-paged-rope.patch) addresses a large resident table. Our
  [rotation kernel](../../../cuda/ds41_attn.cuh#L65) evaluates sine
  and cosine from positions. There is no equivalent table to reclaim
  there.
- [Limiting scratch](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark/blob/b08c3201e943558f85cfce5b90d933b53051b542/zig/patches-upstream/0082-dsv41-stream-budget-mib.patch) and [sharing selection buffers](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark/blob/b08c3201e943558f85cfce5b90d933b53051b542/zig/patches-upstream/0084-dsv41-alias-stream-scores.patch)
  apply to TensorFold's alternative selection paths. Our
  [index scratch](../../../ds4_ds41_forward.inc#L707) grows with the
  actual groups and rows. Scores and block lists can both be live,
  so aliasing those two buffers would corrupt later reads.
- [FP8 gate/up](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark/blob/b08c3201e943558f85cfce5b90d933b53051b542/zig/patches-upstream/0101-dsv41-0090-FP8-E4M3-Tensor-Core-mma.m16n8k32-routed-.patch) changes arithmetic. The
  [TP=1 defaults](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark/blob/b08c3201e943558f85cfce5b90d933b53051b542/scripts/config.sh#L117-L165) also prune
  experts. Keep six selected experts and BF16 for parity tests.
  Linux display memory reclamation and headless setup do not apply
  to this Windows desktop.

## Reading the numbers

Mia reports [SparkDash results](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark/blob/b08c3201e943558f85cfce5b90d933b53051b542/README.md#L35-L58)
for 1.55 bpw EXL3, pruning at 0.85 and DSpark. Prose with sampling
at temperature 1 reached 34.0 tok/s on one stream. Three streams
reached 56.7 aggregate and 19.5 per stream as reported. A single
1,048,576-token pool is shared across four slots. Three 262,144-token
inputs leave 262,144 pool positions for all further use. This says
nothing about concurrent support in our serial server or how much
memory three independent Windows workspaces require.

| Source | Prompt tokens | Reported prefill tok/s | First token, s |
|---|---:|---:|---:|
| Single Spark | 8,209 | 2,145.2 | 4.11 |
| [Archived N1X sweep](../../benchmarks/ds41-hvq-n1x-1214-2026-12-16/sweep.csv) | 8,449 | 716.5 | 11.81 |
| Single Spark | 65,556 | 2,052.1 | 32.23 |
| Archived N1X sweep | 66,608 | 661.6 | 100.74 |

The N1X sweep predates the new optimizations. These are separate
reference points. For example, 8,209 / 4.11 is about 1,997 tok/s,
so the published prefill rate uses a different interval from
client first-token latency. A fair rerun needs the same prompt IDs,
uncached counts, sampling, output budget and timing boundaries.
This table cannot measure a Windows penalty.

Their [quality table](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark/blob/b08c3201e943558f85cfce5b90d933b53051b542/README.md#L88-L98) averages four suite
percentages equally. The smaller checkpoint scored 76.28% versus
77.20% on the two-Spark configuration, a loss of 0.92 percentage
points. The quoted 98.8% is the ratio. HumanEval dropped 3.05 points
while MBPP rose one point. Neither comparison measures hVQ accuracy.
The [short-answer routine](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark/blob/b08c3201e943558f85cfce5b90d933b53051b542/tools/compare_quality.py#L119-L154)
compares words and text despite its KL name. Use raw logits under
identical prefixes for distribution comparisons and report tool,
code, math and long-context scores separately. The coding checks run
generated Python in a subprocess and need isolation.
