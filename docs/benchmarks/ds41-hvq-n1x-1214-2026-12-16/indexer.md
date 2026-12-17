# Short-context index selection on Windows N1X

The 1214 hVQ server can skip index query projection, scoring and top-k
selection when the full causal prefix fits. This experiment adapts
[MiaAI-Lab's visible-index idea](../../evidence/experiments/n1x-1214-mia.md#1-skip-redundant-index-scoring)
to our GGUF model. **Keep it opt-in** with `DS41_N1X_SHORT_INDEX=1`.
Unset or `0` uses the scored selector.

## When the shortcut applies

For a row at absolute position `p`, the visible groups are the first
`floor((p + 1) / ratio)` entries. With finite scores and no candidate
pruning, the existing selector returns all of them in position order.
The [CUDA kernel](../../../cuda/ds41_indexer.cuh) writes those indices,
pads the rest of the packed row with -1 and emits the layer 20 block
list. It keeps the original key cache available for later sparse turns.

The [dispatch](../../../ds4_ds41_forward.inc) checks source ratios and
candidate capacity. The batch end must fit 512 positions at ratio one
or 1,024 at ratio two. Captures check the largest possible batch end.
Replays use the device position to compute both visibility and row
stride. A batch over the limit follows the original path for that ratio.

**Accuracy limit.** A NaN or negative infinity inside the visible
prefix is excluded by the scored path. A kernel that skips scoring
cannot detect that hole. The comparisons below test ordinary finite
inputs. They do not establish unconditional equivalence or quality on
other models.

## 2026-12-17 trials

One ARM64 Windows N1X on AC, BF16 expert prefill, 2,048-token chunks,
four asynchronous Engram readers. Both settings used server SHA-256
`62b70e544f74a017ef90b3b3c7d3d85a035e3c67be9f1a35251e7f334946b342`.
Wall time sums requests after warmup. Verification is a component of
wall time. GPU clocks varied.

| [Short requests](index-bounds.csv) | Wall s | Verification s | Total first-token ms | Mean MHz |
|---|---:|---:|---:|---:|
| Scored A | 12.9716 | 8.967 | 2,159.6 | 2,236 |
| Visible A | 12.8765 | 8.876 | 2,153.2 | 2,198 |
| Visible B | 12.9290 | 8.937 | 2,132.2 | 2,259 |
| Scored B | 12.9662 | 8.969 | 2,138.3 | 2,245 |

The shortcut saved 95 and 37 ms per ten requests, averaging **0.51%**
less wall time. Each pass emitted 483 tokens with 134 graph replays
and four workspace restores. Prompt IDs, output IDs, text and full
first-token logit hashes matched across all four passes and the prior
[rollback trials](rollback-bounds.csv). The small gain needs replication.

[Cutoff checks](index-limits.csv) used 511, 512, 513, 1,023, 1,024 and
1,025 prompt tokens and a 24-token output budget. Both paths emitted
the same 144 tokens, matched first-token logits and passed all 39
rollback checks per arm. The traces show both ratios through 512,
only ratio two through 1,024 and neither at 1,025 during prefill.
Wall time rose from 10.722 to 11.033 s with rollback checks enabled.
Even the unchanged 1,025 case took 79 ms longer. This single pair is
a correctness check with noisy timings.

The [mixed run](index-mixed.csv) included five simulated tool turns
and 12 coding, arithmetic and explanation requests. Both arms passed
the tool assertions, returned the same 1,387 tokens, matched all 17
first-token logit hashes and prefetched the same eight blocks. The
first tool request started at 474 tokens and crossed 512 in decode.
The subsequent 17,141-token edit reused 517 tokens. The shortcut
stayed off during that edit and the remaining long tool turns.

| Mixed run | Tool s | Other s | Total s | Verification rounds | Mean MHz |
|---|---:|---:|---:|---:|---:|
| Scored | 19.290 | 33.460 | 52.750 | 512 | 2,155 |
| Visible | 19.265 | 32.990 | 52.255 | 511 | 2,217 |

The measured 0.94% saving includes a higher GPU clock and one fewer
verification round. A single comparison cannot isolate the selector's
contribution. The table excludes a control attempt that failed prefill
memory admission on retry and one without Engram trace data. Both
reported runs kept the same memory checks.

## Layer 20 block selection at 16K

The [single-Spark review](../../evidence/experiments/n1x-1214-one-spark.md)
prompted a test of the block list, independent of the 512-token
selection above. The new cases in the [CUDA test](../../../tests/test_ds41_indexer.cu)
cover end positions 8,192, 16,383, 16,384 and 16,385. Each uses
finite ties and two additional variants with an invalid older block
(NaN or negative infinity) and a masked newest block. The newest
visible block must stay pinned. The six-row cases run directly and
as replays of a graph captured for the largest shape. The 65-row
cases exercise prefill.

The old list failed at 16,385. The final row needs 2,049 possible
blocks, so the whole batch uses radix selection. The first row of
the 65-row batch sees 16,321 positions, only 2,041 blocks. Filling
all 2,048 slots admits masked blocks. In the six-row case an older
invalid block also re-entered the list. This disagreed with the
[reference mask](../../../tools/vq_calib/ds41_ref.py#L217).

The [selector](../../../cuda/ds41_indexer.cuh#L239) now skips the tie
fill when the threshold is zero. That key is reserved for excluded
scores. It still breaks real ties by ascending block number and
pins the newest block. Later scoring checks causal visibility again,
so a list mismatch alone does not prove a change in generated text.

The corrected build passed all 924 candidate rows. An unconditional
identity mapping is still unsafe for invalid older blocks. The scored
selector remains in use.

The [paired HTTP checks](candidate-check.csv) used the same 1214 hVQ
model before and after the correction. Each process generated 96
tokens and passed 27 rollback checks. All prompt IDs, generated IDs,
text and first-token FP32 logits matched. This is a regression test
for the boundary. It does not measure the speed of bypassing selection.

For each build, start a fresh server with the Windows BF16 launcher
settings, grouped verification, `--no-kv-reuse`, `--emit-trace`,
`--dspark-verify 3`, `DS41_ROLLBACK_CHECK=1` and a writable
`DS41_GEN_LOGITS` path. Use [solve(17)](../../../native/windows/hvq_graph_trials.py)
for a 16-token warmup. Append `" a" * (n - 29)` to that prompt for
each of 16,383, 16,384, 16,385 and 16,449 rendered tokens. Request
24 greedy tokens with reasoning off. The last length places 65 rows
in the first prefill chunk above the block limit.

## Parallel block and token selection

The [shared selector](../../../cuda/ds41_indexer.cuh) chooses candidate
blocks and final token positions with the same threshold and tie rule.
It skips the radix passes if every entry fits. It still filters invalid
scores and preserves the newest visible block. This keeps gaps that
an unconditional list of consecutive block numbers would discard.

Previously, thread zero scanned the block scores to finish ties, then
walked the per-thread counts. Each lane now counts higher scores and
threshold ties in its own span. A scan within each warp, followed by
a scan of warp totals, gives each lane its starting rank. This also
replaces the token selector's block-wide scan. Selection stays in
position order. Score arithmetic, expert routing and the top-512
limit are unchanged.

Candidate scratch falls from five to four bytes per block per row.
For 2,048 rows and 65,536 positions at eight positions per block,
that is 80 to 64 MiB. This is a capacity calculation. The server
usually processes fewer score rows at once. At 64 rows the same
example saves 0.5 MiB. The server's overall peak includes many
other allocations.

The CUDA object reports the following per-block shared memory and
per-thread register counts. Neither kernel used a stack in either
build.

| Kernel | Shared bytes before | Shared bytes after | Registers before / after |
|---|---:|---:|---:|
| Candidate list | 3,200 | 3,456 | 39 / 40 |
| Token selection | 11,392 | 3,456 | 58 / 58 |

The 7.75 KiB difference per token-selection block is on-chip memory
reused throughout prefill. This N1X has 48 SMs and supports 1,536
resident threads per SM. Each 1,024-thread selection block therefore
occupies one SM at most one block at a time. For a 64-row launch the
maximum simultaneous reduction is 48 × 7.75 KiB = **372 KiB**. It
does not grow with prompt length or increase KV capacity.

### Correctness and kernel timing

The [CUDA test](../../../tests/test_ds41_indexer.cu) compares all
512 slots, including padding, with a separate CPU partial sort.
The 40 rows cover 512 to 1,048,576 groups and include compact
remapping, ties, masked rows, NaNs and positive infinities. The
924 candidate rows above exercise the block list separately.

A separate CUDA comparison used the corrected pre-change kernels
and synthetic scores. All 13,723,895 output slots in 600 cases
matched, including untouched list padding. The [kernel table](selector-kernels.csv)
shows medians of eight samples per arm, from four off/on/on/off
rounds after warmup. Times are CUDA event microseconds per launch.
Timing used finite random scores with causal masks. Small kernels
can be limited by launch overhead.

| Operation | Cases faster | Median time saved |
|---|---:|---:|
| Block lists through 16K | 6/12 | −0.35% |
| Block lists above 16K | 10/10 | 89.97% |
| Token selection, dense | 19/22 | 6.78% |
| Token selection, compact | 10/10 | 21.32% |

The large gain applies only to candidate selection after the block
limit. One layer builds the list. The rest of the forward pass still
runs. An extra check for contiguous block numbers gave inconsistent
results at shorter lengths and was left out.

### Server results

The [paired sweep](selector-sweep.csv) used the original novel excerpt
and calibration at three lengths. All four fresh servers ran on AC
with BF16, automatic draft scheduling, grouped expert verification,
four Engram readers, 2,048-row prefill and no KV reuse. Each rendered
prompt length matched the [archived sweep](sweep.csv). The comparison
uses the corrected selector from the previous section as its control.

| Run | Build | 8,449 tokens, s | 32,749 tokens, s | 66,608 tokens, s | Total, s |
|---|---|---:|---:|---:|---:|
| 1 | Previous | 12.959 | 31.382 | 57.109 | 101.450 |
| 2 | Shared | 13.113 | 31.352 | 57.323 | 101.788 |
| 3 | Shared | 12.865 | 31.397 | 57.847 | 102.110 |
| 4 | Previous | 13.529 | 31.963 | 58.074 | 103.566 |

These wall times include 128 generated tokens per request and exclude
startup and calibration. The shared version took 0.33% longer in the
first pair and 1.41% less time in the reverse pair. Pooled time fell
0.55%, with just 0.01% saved at 64K. Clock speeds and draft acceptance
varied. Two pairs do not establish a repeatable server speedup.
Peak GPU use was 98,238 MiB before and 98,239 MiB after. Minimum
available host memory was 4.49 GiB across all four passes.

All prompt IDs, output IDs, text and first-token FP32 logit hashes
matched across runs. This checks three specific inputs. Keep the
shared implementation for its smaller scratch requirement and single
tie-breaking rule. The old and new executables are identified in the
CSV by SHA-256.

To repeat with two Windows ARM64 builds, use the
[comparison runner](../../../native/windows/hvq_compare.py) with
a fresh output directory. The second command checks the saved traces.

```powershell
python native/windows/hvq_compare.py target/selector-ab --base target/n1x/hv-cand.exe --trial target/n1x/hv-select.exe
python native/windows/hvq_compare.py target/selector-ab --report-only
```

## Reproduce the visible-index trial

Use the same server binary for both arms. The Python commands start
and stop isolated servers on port 8081. Use empty result directories.

```powershell
python native/windows/hvq_graph_trials.py index-bounds target/hvq-index/bounds --server target/n1x/hv-index.exe
python native/windows/hvq_graph_trials.py index-limits target/hvq-index/limits --server target/n1x/hv-index.exe
python native/windows/hvq_graph_trials.py index-mixed target/hvq-index/mixed-check --server target/n1x/hv-index.exe
```

Substitute your build path for the isolated executable. Append
`--report-only` to check saved traces. The first two trials pin
verification width three. The mixed session uses automatic widths.
`visible_direct` and `visible_capture` count trace records for layers
2 and 20. Replaying an existing graph emits no new capture record.

The [CUDA test](../../../tests/test_ds41_indexer.cu) compares dense
indices, padding and candidate lists against the scored selector and
feeds the emitted lists back through compact selection. The 140 cases
span ratios one and two, widths 1–6, 65 and 512, and include replays
with changed device positions. It also checks the original selector's
handling of invalid scores and rejects insufficient block coverage.
