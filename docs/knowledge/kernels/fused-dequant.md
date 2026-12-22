# Fusing dequantization with matrix products

## Applicability and state

Use a packed source tensor and the consumer's operand layout to avoid an expanded copy in device memory. GLM's wide Q4_K projection stages FP16 fragments in shared memory. Separate producer warps decode each weight once and consumer warps load the fragments directly for MMA.

## Prefill and decode

For wide GEMMs, overlap unpacking with compute across stages. GLM uses this path from 256 tokens and retains MMQ below that width. In one-token VQ decode, fusing lookup, gain and dot saves an entire restored expert write/read even when the dot runs on SIMT. Measure both widths on the target matrices.

## Validated and rejected techniques

On [1214 hVQ decode on N1X](../../benchmarks/ds41-hvq-n1x-bench-2026-12-18/decode.md),
paired E4M3 conversion retained FP32 scaling and accumulation across
40 cases. Fixed pipeline tiles reduced Q4_K latency in 21/24 cases in
both passes. Use the general gate/up pipeline for five to seven rows.
Together the two changes raised the automatic HTTP median by 3.3%.
Keep 32 warps in the persistent VQ verifier. Neither smaller block
size won any of the 51 cases in both passes.

On [Windows N1X 1214 hVQ](../../benchmarks/ds41-hvq-n1x-bench-2026-12-18/q4k.md),
specializing the Q4_K stage layout and unpacking scale pairs together
cut two-row Query A time by 20.77% across four runs. One-row Output A
was close to the weight-read budget and changed sign across repeats.
At four rows both output projections regressed at the median. Keep
those on the general kernel. The opt-in path saved 1.11–1.48% of
automatic 8K decode time, with mixed 2K results.

For 128-weight STC2 blocks, `trellis_bit` derives sign and state masks
for eight steps at compile time. `fixed_parity` checked 6,150 blocks
against scalar decoding. Four-row routing took 2.13 ms versus 2.18 ms
in one N1X screen. End-to-end gains from this change alone are unresolved.
[1214 measurements](../../../native/windows/stc/README.md#n1x-cuda-changes-for-both-1214-profiles)

For [N1X 1017 verification](../../evidence/experiments/n1x-1017-ssd.md#blackwell-expert-tiles),
interleaving six expert ranks with four rows per warp reduced eligible IQ
kernel time by 7.7%. The 0.30 s estimated saving failed to repeat across
full sessions. Keep two rows per warp. Check both register pressure and
elapsed decode time when changing the tile.

On NemoChonk the 5,632-column GDP key projection used 90 of 108 FP16
TFLOP/s. E4M3 per input row reduced total Q4_K preparation and projection
time by 26% and lifted 4K–16K prefill by 9.9–11.4%. The largest story
KL exceeded the chunk control. Over 285 teacher positions the absolute
NLL change averaged 0.132 versus 0.148 for that control. See `nemo_lin`,
the 15,360-row case in `tests/test_glm_vq_q4f8.cu` and the
[GB10 record](../../evidence/campaigns/2026-12/nemochonk-optimization.md#q4_k-body-projections).
Its squared-ReLU down products later took E4M3 too: 2.4–4.0% from 2,048
rows, frontier KL 8.9e-7 against 2.7e-6 for 96-row chunks
([record](../../evidence/campaigns/2026-12/nemochonk-optimization.md#squared-relu-inputs)).
Below 128 rows keep MMQ: E4M3 lost 4.6% at 96 rows and 21.8% at 8.

Let the producer of a Q4_K input write its E4M3 bytes, sub-block sums and
row scale, and fold an elementwise activation into the preparation that
remains. On NemoChonk the stream reads, routed norm and GDP output norm
now write 204 of the 216 inputs prepared per 4,096-row chunk. With the
folded squared ReLU, prefill gained 5.2–6.2% from 2,048 rows with
identical logits. Where the reader rounds a product's rows to BF16
first, write BF16: 0.8–1.5% from 512 rows. The CUDA tests compare each
with the two-pass bytes. See `norm_out`, `gdp_out8`, `nemo_rows16` and
the [record](../../evidence/campaigns/2026-12/nemochonk-optimization.md#producers-write-the-inputs).

For GLM's 8,192 × 4,096 × 4,096 projection, the packed FP16 path reduced time from 4.48 to 3.37 ms. The MMQ baseline spent 74% of its instructions on per-k32 scales. A fourth pipeline stage ran 3–5% slower than three. Prefetching raw rows two stages ahead cost 2% relative to one ahead.

## Numerical constraints and performance bound

Switching from Q8_1 activations to FP16 changes values. Check scale range, intermediate rounding and accumulation against the reference. On four long prompts (76 teacher-forced targets), KL vs BF16-restored Q4_K weights was 0.0024 for fused FP16 vs 0.0045 for MMQ. Wide kernels reached 82–84 TFLOPS of GB10's 107.8 TFLOPS F16 peak at 2.19 GHz.

## Implementation and evidence

[Q4_K producer and consumers](../../../cuda/glm_vq_q4p.cuh) · [Arithmetic fixture](../../../tests/test_glm_vq_q4p.cu) · [GLM measurements and rejected pipeline depths](../../models/glm53-vq.md) · [One-row direct VQ decode](../../evidence/experiments/glm53-vq-decode-2026-10-16.md)

R2 measures the Q4_K body, parallel router and paired projections together. [Xing shared prefill activations](../../evidence/campaigns/2026-12/xing41-optimization.md#shared-prefill-activations)

R4 plain decode reaches 20.22 tok/s at 64K with chunk 4096. [Xing shared decode activations](../../evidence/campaigns/2026-12/xing41-optimization.md#shared-decode-activations)

R8 reaches 751.92/20.30 at 64K with 254/256 matching top picks. [Xing fused prefill inputs](../../evidence/campaigns/2026-12/xing41-optimization.md#fused-prefill-inputs)

An E4M3 byte `0x0q` is `q/512` for every nibble, so a masked Q4_K word is an FP8 MMA operand at twice the FP16 rate; activations take one E4M3 scale per token. Copy warps hand registers to the MMA warps with `setmaxnreg`, so only arch-specific `sm_121a` builds run it. On Ling-3.2 prefill the 2K–32K frontier KL was 0.0104 (512-row chunk noise 0.0093) with SwiGLU-fed down projections kept FP16, 0.0138 without; 2K–64K prefill 887.5 → 992.3 tok/s. A scale per 64 values cost 13% kernel time without lowering the KL. [E4M3 Q4_K GEMM](../../../cuda/glm_vq_q4f8.cuh) · [Fixture](../../../tests/test_glm_vq_q4f8.cu) · [Ling-3.2 campaign](../../evidence/campaigns/2026-12/ling32-optimization.md#q4_k-on-e4m3-tensor-cores)

When a Q4_K copy warp reads one k64 block from many tokens, store both the E4M3 payload and its FP16 sub-block sums contiguously across tokens at each stage. On Ling-3.2 the same-size layout cut global load sectors by 20%, GEMM and pack time by 6.0%, and increased 2K–8K prefill by 2.0% with identical frontier logits. [GB10 measurements and fixture](../../evidence/campaigns/2026-12/ling32-followup.md#stage-contiguous-q4_k-activations)

For short Q4_K verify rows of 5 or 6 blocks, stage one complete row with a warp per block. A 16-block row can keep its kernel and halve the dynamic allocation. Ling-3.2's five-block shared-down gained 21.43 → 17.08 µs and its 4K two-draft decode median gained 1.49%, with identical F32 logits and cycles. [GB10 evidence and fixture](../../evidence/campaigns/2026-12/ling32-followup.md#right-sized-q4_k-verification-tiles)
