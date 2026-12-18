# DSpark block drafting

## Applicability and state

Identify the artifact's taps, projected context, anchor convention, draft layers, proposal head and supported lane. MiniMax-M3.1 uses five context taps, a 4,096-position BF16 ring per draft layer and a rank-256 Markov head. ERNIE bundles three draft blocks. Select depth from the actual workload. [MiniMax](../../models/minimax-vq.md#dspark-drafting) · [ERNIE](../../models/ernie55-vq.md) · [Inkling-2](../../models/inkling2-vq.md#dspark-drafting)

## Prefill and decode

On N1X DeepSeek 1017, compare the configured draft depth separately from
truncating a three-token block before verification. Truncation still pays
for the full draft and rollback capacity. A cost model saved 0.8% on
Operations and lost 4.2% on exact copy. Fixed depth two also lost on copy
and changed open-ended answers. Keep three at 0.55. Use
[`-Compare Depth`](../../evidence/experiments/n1x-1017-ssd.md#dspark-depth-and-confidence)
to test selected depth and confidence pairs in both orders.

For the DeepSeek 1017 N1X confidence head, count accepted tokens per fixed output length alongside acceptance rate. A 0.70 cutoff raised acceptance from 58.2% to 87.8% but reduced accepted tokens from 283 to 215 per 448 generated. Verify the active threshold in the server log. [N1X confidence tests](../../evidence/experiments/n1x-1017-ssd.md#dspark-confidence)

Fill context from target hidden states. Run the anchor and mask positions through the draft tower, score proposals in their trained row order, and verify together in the target. For MiniMax, row i predicts position p+i+1. The in-place row offset used by a different DFlash layout cost a third of accepted tokens here. [MiniMax drafting](../../models/minimax-vq.md#dspark-drafting)

## Validated and rejected techniques

For DeepSeek 1214 hVQ on Windows N1X, compare equal token sequences
before attributing a gain to CUDA graph reuse. At 8K, fixed widths
three and five each needed one direct verification and one capture.
Five saved a round but raised the median target graph span from 62 to
84 ms. Both widths matched plain greedy output. Keep automatic as
the general default and retest tools separately when changing width.
See the [width study and reproduction commands](../../benchmarks/ds41-hvq-n1x-bench-2026-12-18/width.md).

The [follow-up trials](../../benchmarks/ds41-hvq-n1x-bench-2026-12-18/scheduler.md)
found that pausing five steps after low acceptance lost 0.51% in
reverse order. Keep automatic. For unusually long runs of five proposals,
inspect the fitted slope. One expensive two-row cost can make it negative
and prevent further narrow samples. The offline replay checks all 314
recorded decisions.

On N1X 1214 STC2, an eight-token suffix match can supply proposals
without running the draft tower. Keep injecting committed target taps.
The [Rust edit](../../evidence/experiments/n1x-1214-battery.md#copy-proposals)
accepted 78/84 copied proposals. DSpark alone accepted 95/95. Copying
saved 1.8% on average but increased misses. No copy triggered on the
time tool. Keep this diagnostic off for ordinary serving.

Keep three 1214 STC2 drafts on N1X. In `fixed_tail`, 48 warm output
tokens took 5.56–5.58 s at depth three versus 6.31 s at two. The
shorter run had 77 extra expert misses. A 0.55 cutoff on a separate
128-token trace would have removed 10 of 76 accepted drafts. This
offline count does not model subsequent proposals or wall time.
[1214 measurements](../../../native/windows/stc/README.md#n1x-cuda-changes-for-both-1214-profiles)

On N1X 1214 STC2 2.19, `DS4_STC_ADAPTIVE=1` ranks prefixes of three
proposals using the learned confidence head and recent SSD read time.
The [8K trial](../../evidence/experiments/n1x-1214-dspark.md) saved 4.5%
across three sampled decodes. Warm greedy replay needed four extra target
calls and took 6.1–6.5% longer. Keep the policy opt-in. Compare accepted
counts and total time at fixed output lengths. Replay alone misses the
cost of revisiting a rejected position with a new draft.

On [N1X 1017](../../evidence/experiments/n1x-1017-ssd.md#sampled-dspark-proposals),
sampling the non-Markov head's top ten improved estimated overlap from
80.1% to 83.7%. Both Boost Guide sessions lost decode time. Compare
accepted tokens, expert reads and wall time at fixed target settings.

On N1X DeepSeek 1017, replacing nine draft expert tensors saved about 3.45 GiB and cut fixed-text decode time 3.6%. [Crossed replay](../../evidence/experiments/n1x-1017-ssd.md#smaller-dspark-draft) reproduced each open-ended answer with either sidecar when the proposed IDs and lengths were held fixed. Record target top-two scores from the first changed batch through the first changed token. Keep the original sidecar until independent quality tests support replacement.

Charge each candidate depth for its target verify width. ERNIE `bc70e39a` computed just the requested query block, improving a 2K/64 three-proposal run from 17.21 to 17.53 tok/s. Inkling-2's two gated drafts improved the five-request sampled mean from 32.60 to 33.98 tok/s, yet slowed the prose continuation from 32.02 to 29.65. Wider raw-prose trials kept few additional tokens. ERNIE's two-proposal cycle spent 89% verifying three rows; its Q8_0 GEMVs lost 9% of their one-row bandwidth to MMVQ's two-row CTAs, and one row per CTA raised DSpark-2 decode 1.5–2.9% bit-identically. Staging the Markov head's 272-byte rows cut it from 0.74 to 0.49 ms per cycle. Host gaps around each proposal add 0.94 ms per cycle; in nine of 32 cycles the host spent about 1.7 ms gathering the verify rows' BF16 embeddings from the mapped file. A resident 1.65 GB copy, made after the CUDA weights, raised cold DSpark-2 decode 0.96%. [Resident embedding](../../evidence/campaigns/2026-11/ernie55-optimization-2026-11-30-r4.md#resident-input-embedding-ds4_ernie55_embed_resident) [ERNIE DSpark rounds](../../evidence/campaigns/2026-11/ernie55-optimization-2026-11-30-r3.md#dspark-rounds) · [ERNIE campaigns](../../evidence/campaigns/2026-11/ernie55-optimization-2026-11-30.md) · [Inkling-2 comparisons](../../evidence/campaigns/2026-11/inkling2-optimization-2026-11-25.md)

## Numerical constraints and performance bound

Replay identical anchor text at each depth to separate proposal agreement from throughput. Check committed positions, sampled rows and restored state at matched width. In Inkling-2's measured two-draft case, estimates of 9.9 GB per trial and 5.45 GB per plain token put the bandwidth break-even at 1.81 kept tokens at equal bandwidth. Measure actual trial time and acceptance on each prompt. [Byte accounting](../../evidence/campaigns/2026-11/inkling2-optimization-2026-11-25.md) · [Target sampling](../../serving/speculative-sampling.md)

## Implementation and evidence

When greedy answers diverge at a close decision, compare the committed
cache at earlier shared positions. Record width one whenever a proposal
is absent. N1X 1017 matched the last 14 verification decisions in width
and proposals yet chose different tokens at the last one. Splitting the
last batch could not reproduce the single-row reference.
[Replay and KV measurements](../../evidence/experiments/n1x-1017-ssd.md#greedy-verification-near-ties)

On the N1X 1017 HTTP path, greedy DSpark proposals leave the target
sampler under request control. Check `__verbose.generation_settings`
on a local `verbose: true` request. Temperature and top-p 1.0 still
left top-k 40 and min-p 0.05 active. Score final answers separately
from draft acceptance and distinguish length stops from wrong answers.
[Two-seed sampling checks](../../evidence/experiments/n1x-1017-ssd.md#independent-sampling-checks)

[MiniMax rate gate and tests](../../../crates/ds4-core/src/minimax_mtp.rs) · [Inkling-2 draft execution](../../../ds4_inkling2_draft.inc) · [Serving checks](../../../crates/ds4-core/src/serving_check.rs) · [MiniMax DSpark sweep](../../benchmarks/minimax-vq-spark-64k-2026-10-27/README.md)
