# HCA compressed-window attention

## Applicability and state

ERNIE's 37 HCA layers combine a raw sliding window with one compressed BF16 row per 128 positions. The retained ring includes room for the live append. Price the raw ring per bank and compressed history per context length. Preserve the attention sink and the separate head mixing and grouped output projection. [ERNIE family contract](../../models/ernie55-vq.md)

## Prefill and decode

Stage both raw and compressed rows in shared memory for reuse across heads. Run wide grouped projections as BF16 GEMMs with transiently decoded Q8 weights in existing scratch. At one row, use a grouped Q8 vector product. Long decode rows have enough compressed history for a split attention walk. The six-key-tile cutoff keeps short decode on the scalar path.

## Validated and rejected techniques

For 1214 STC2 on N1X, preserve every source row through layer 20.
From the earliest reusable position count back 128 DSpark tap rows
and 127 per later causal window. The [8K ledger](../../evidence/experiments/n1x-1214-battery.md#decoder-dependency-bound)
can skip 16 of 60 decoder tile visits. Recheck the compressed bank
and forced continuation because cache residency can change expert sum
order in the remaining tiles.

For N1X 1214 above 16,384 keys, layer 20 keeps 2,048 blocks of eight,
including the newest visible block even when partly filled. Later
indexers rescore those candidates. Tile queries to bound scores at
128 MiB. Synthetic selection passed at 262,144 keys and live STC2
retrieval and reuse passed at 16,977 prompt tokens.
[Long context checks](../../../native/windows/stc/README.md#long-context-checks)

On Windows 1214 STC, score readback grows with the number of visible
keys. `DS4_STC_SELECT=1` uses four radix passes and a stable scan to
return up to 512 ascending IDs per row. It preserves FP32 score bits
and lower-ID ties. Use only on wide tiles. The shared layer-20 block
selection still needs the scores on the host above 16,384 keys. Test
the partial newest block and padded rows when crossing that boundary.
On STC2 2.19 the 8K ledger read back 72 MiB instead of 630 MiB.
Compare summed ranking and selection time, then the whole prompt.
[N1X selector tests](../../../native/windows/stc/README.md#sparse-index-selection)

On N1X 1214, keep 64 × 512 FP32 heads between projections for both
rotations and attention. Reuse scratch after the inverse rotation.
`device_heads` removed four 128 KiB transfers per layer-row. On STC2,
8K attention time fell from 49.86 to 35.48 s with matching logit hashes.
Test `attention_path` at raw and compressed positions.
[1214 measurements](../../../native/windows/stc/README.md#n1x-cuda-changes-for-both-1214-profiles)

After expert batching, the grouped projection raised 2K cold prefill from 206.49–207.37 to 418.82–419.97 tok/s across two fresh processes per arm. In a later round (`92f8d2e0`), tiling both row sets cut the 512-query attention replay at 65,024 past tokens from 12.42 to 1.22 ms. Cold 8K prefill rose from 477.02 to 517.58 tok/s. At a 135,168-token frontier, split HCA decode raised throughput from 17.53 to 18.20. The retained policy restricts this dispatch to sufficiently long rows. Later rounds ran q_up for chunks of at least 1,024 rows as one BF16 GEMM over Q8 weights decoded into idle expert scratch, with one head-norm and RoPE pass storing BF16 queries (cold 8K +2.9%, then +3.0% when the tile read them as BF16). Decode fused both latent norms with the kv RoPE (+0.5%) and staged the grouped projection's 4,352-byte rows with 16-byte copies (228 → 250 GB/s, +1.1%; 16-byte input reads added 0.3% at three verify rows). A 16-warp decode key walk below the split cutoff gained nothing at 2K. [Prefill, decode and DSpark rounds](../../evidence/campaigns/2026-11/ernie55-optimization-2026-11-30-r3.md) · [Grouped projection and window replay](../../evidence/campaigns/2026-11/ernie55-optimization-2026-11-30.md) · [Split cutoff and frontier tests](../../evidence/campaigns/2026-11/ernie55-optimization-2026-11-30-r2.md)

Above eight rows ERNIE feeds the sigmoid-gated attention output directly
to the Q8_0 projection as MMQ D4 blocks. Keep the HCA input round and
the unrounded DSA head mix distinct. `ernie_gate_q8` saved an F32
store and load per element. The combined change raised 32K cold prefill
1.35% on GB10. `test_ernie55_group` compared every scale and code.
[Gate measurements](../../evidence/campaigns/2026-12/ernie55-long-context.md#gate-and-quantize-the-attention-output)

When the window fills whole tiles and the compressed prefix has no holes,
wrap the window start once and mask only the tail. ERNIE uses this for
BF16 prefill from position 32,768. On GB10, median append throughput
after 128K rose 0.60%. `test_ernie55_attention` compares the rounded
output across ring wraps and compressor boundaries. Leave sparse and
split tiles on their own indexing paths.
[HCA span measurements](../../evidence/campaigns/2026-12/ernie55-long-context.md#read-hca-as-two-spans)

## Numerical constraints and performance bound

The scalar prefill replay hit L2 on 99.3% of requests yet issued 686 million global-load sectors. Estimate traffic at the cache level supplying the kernel. The BF16 probability/value tile with FP32 normalization showed relative RMS 0.0021–0.0043 on synthetic rows. The later fused inverse-RoPE and head-mix kernel exceeded its reference mean absolute NLL change at 32K and 64K even though mean NLL improved. Carry that measured cost when considering it for another family.

## Implementation and evidence

[HCA kernel](../../../cuda/ernie55_hca.cuh) · [Attention tests](../../../tests/test_ernie55_attention.cu) · [Held-out quality harness](../../../crates/ds4-cli/examples/ernie55_quality.rs) · [Rust family layout](../../../crates/ds4-core/src/ernie55_vq/layout.rs)
