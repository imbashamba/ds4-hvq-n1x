# Recurrent state, forks and rollback

## Applicability and state

A carried recurrence describes a specific token history. Editing an earlier token invalidates subsequent matrix and convolution state. Match weights, payload format, token prefix and cache regime. A mixed KDA/attention payload can also include latent keys, complete index pools and an unfinished pool tail.

## Prefill and decode

A GDP cut includes every matrix, three pre-convolution projection rows
and, for recursive speculation, the last target hidden row. NemoChonk
saves these in the verify pass. Its 257-row test compares each of three
cuts against serial updates. For an identical resend after generation,
a single-chunk prompt has no earlier chunk to replay from. Store its
terminal logits alongside the recurrent state and mark only prompt ends
valid for exact resends. Intermediate cuts still require a suffix.
[GB10 checks](../../evidence/campaigns/2026-12/nemochonk-optimization.md#serial-resends)

Capture a recurrent checkpoint at a useful prompt boundary. To fork, restore the latest compatible checkpoint at or before the common prefix, copy the attention rows it requires and replay the suffix. On speculative decode, save trial state for the legal accepted prefixes and restore the selected one. A disk-restore test must send a prompt extending the stored history. [Solar checkpoint design](../../evidence/campaigns/2026-08/solar-partial-reuse-2026-08-21.md) · [GLM bank payload](../../evidence/experiments/glm53-vq-state-2026-10-16.md)

## Validated and rejected techniques

Solar used a shared, bounded set of 32 demand-mapped checkpoints, each 157.5 MiB of virtual KDA state. In its 65,536-context, four-bank comparison, restoring 4,096 rows of a 6,079-token edited prompt cut TTFT from 5.32 to 1.87 s. GLM restored a 4,097-row checkpoint within a four-token pool and preserved the source bank after it advanced. A dense-only 2K payload was rejected on import into an 8K sparse session, leaving position and logits unchanged.

The N1X Qwen Flash Next replay experiment shared weights across visits to three recurrent layers and one QSA layer. Each logical layer kept its own history. Stock, replay, and replay with LoopCD agreed within each configuration on the next token across cold prefill, incremental decode, and RAM prefix reuse at 40 and 4,096 tokens. Replay cost 5.7–6.6% fixed-token decode throughput and tied stock on the six-task deadline score. This check covers those frontiers and that W4A16 artifact. [N1X layer replay and build identity](../../evidence/experiments/n1x-layer-loop-2026-11-30.md#qwen-flash-next)

On DeepSeek 1017 UD-IQ2_XXS, a two-visit LoopCD exit interacted with range selection. At a 2,048-token cap it saved 43.11 s with layers 11–14 and added 16.58 s with layers 15–18 across four held-out requests. All variants and stock answered correctly within 120 seconds. Stock was fastest in total. The same weights and exit coefficient were used in both ranges. [N1X range and exit comparison](../../evidence/experiments/n1x-layer-loop-2026-11-30.md#held-out-range-and-exit-comparison)

VarLoop can lower depth during a sequence because the visited core slots form a prefix, while the coda keeps the slots reserved at session open. A lower exit changes the history values used by future tokens. Increasing depth would read skipped history, so the runtime rejects that transition. The model-free test checks an unchanged four-visit path and a four-to-two drop after the first prediction. [VarLoop implementation](../../../crates/ds4-core/src/varloop/mod.rs) · [N1X adaptive-depth screen](../../evidence/experiments/n1x-layer-loop-2026-11-30.md#varloop-adaptive-depth)

VarLoop can also rebuild at full depth with the weights still resident. The diagnostic shallow-prefill runner clears every visit history, rebuilds the exact prefix at full depth, and appends the token selected by the shallow path. CPU and CUDA fixtures matched an independent full-depth continuation, and two N1X Q8_0 real-model prompts matched the two-process control token for token. Extra measured inference was 2.43 and 3.46 seconds for 60 and 112 input tokens. This technique removes a second model load, but the deep history still has to be computed. [N1X split-depth measurements](../../evidence/experiments/n1x-layer-loop-2026-11-30.md#fresh-varloop-depth-comparison)

## Numerical constraints and performance bound

The storage and copy floor scales with live checkpoints × recurrent bytes, plus any attention rows and logits required for replay. The TTFT break-even also includes checkpoint capture and suffix recomputation. Compare payload and continuation byte-for-byte for equal widths. For different chunk widths record arithmetic variation independently. Solar's partial-only gate passed while an earlier cold/warm assertion in the broader session test failed on that imported artifact. [Original gates and limits](../../evidence/campaigns/2026-08/solar-partial-reuse-2026-08-21.md)

## Implementation and evidence

[GLM payload codec](../../../ds4_glm53_payload.inc) · [Rust VQ state gate](../../../crates/ds4-cli/examples/glm_vq_state.rs) · [Solar branch gate](../../../tests/test_solar_session.c) · [GLM evidence and build identity](../../evidence/experiments/glm53-vq-state-2026-10-16.md)
