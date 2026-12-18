# Cached follow-ups with 9–63 new tokens

A cached tool result can add only a few tokens to a long conversation.
On Windows N1X the previous server spent about 500 ms in prefill for
a 24-token retry after restoring 17,228 tokens in just over 1 ms.
A short conversation also showed a surprising step at the upper
threshold. Two 48-token appends averaged 460 ms to first token,
compared with 221 ms for 64. These exploratory observations prompted
a controlled comparison.

## What changed

The [attention dispatcher](../../../cuda/ds41_attn_mma.cuh) checks
for 64 heads of 512 dimensions. Standard main-path calls use tensor
cores for up to eight rows and again from 64 rows. In between, the
[scalar kernel](../../../cuda/ds41_attn.cuh) handles eight heads
per block and two per warp. That kernel is also the fallback when a
tensor-core path declines a request.

In each dot product lane `l` reads element `16*l + e` for each of
16 values of `e`. At a given `e`, all 32 lanes address just two
shared-memory banks. The new layout stores element `d` at
`d ^ (d >> 5)` within each 512-float row. This spreads both the
consecutive gather writes and strided dot-product reads across all
32 banks. The same mapping is used to read values for the weighted
sum. Making the existing head size constant and unrolling the two
heads also lets the compiler keep both sets of accumulators in
registers. The order of keys, dot products, eight-key softmax tiles
and BF16 rounding points is unchanged.

## Isolated CUDA checks

The [fixture](../../../tests/bench_ds41_scalar_attention.cu) compares
the scalar kernel from `ef6f3041` with the new one, using the same
window addressing, compressed FP4 keys, scale conversion and BF16
rounding helpers. It tests five query counts with four key sets.
The window-only case starts at position zero. Other cases use
position 17,002 with a 128-row ring. The 31-key case also clamps
the visible window. Index lists include negative and out-of-range
entries and partial tiles. Every output must be finite and match
byte for byte. The fixture seeds the output buffers differently.

All 20 cases passed. CUDA reported 40 registers and 336 local bytes
per thread for the reference and 128 registers and zero local bytes
for the candidate in this fixture. [Kernel times](attention-kernels.csv)
are medians of six CUDA event intervals per variant in three interleaved
A/B/B/A rounds. With 24 rows and 1,024 compressed slots, the kernel
fell from 9.166 to 1.769 ms. These synthetic kernel timings are
independent of server overhead. The compiler was active during this
fixture, and the four HTTP runs below started after the builds finished.

## HTTP comparison

Four fresh servers ran in baseline, candidate, candidate, baseline
order. Each used the same 1214 hVQ files, 2,048-row chunks, automatic
DSpark, BF16, four Engram readers per shard and launcher optimizations
including verified retries. Baseline SHA-256 starts with `b410c28bb05f`,
candidate with `989c6d442c95`. Both recorded first-token logits, with
per-token tracing off. Timing includes the instrumentation in both
arms. All 933 power samples reported AC. The minimum recorded free
RAM was 4.31 GiB and GPU usage peaked at 98,229 MiB.

The [request data](attention-band.csv) covers a five-turn simulated
coding session followed by an 8,131-token prompt and 18 follow-ups.
Each follow-up adds a user message with repeated x tokens. The
expected response is the digit 4. The conversation grows through
8,699 tokens. Each size occurs once in ascending order and again in
descending order. The 4-, 8- and 64-token controls normally take
tensor-core paths outside this change.

| New tokens | Prior TTFT, ms | New TTFT, ms | Change |
|---|---:|---:|---:|
| 4 | 106.7 | 107.7 | +1.0% |
| 8 | 155.7 | 155.1 | −0.4% |
| 9 | 273.0 | 183.9 | −32.6% |
| 14 | 316.9 | 192.5 | −39.3% |
| 24 | 379.9 | 215.0 | −43.4% |
| 32 | 502.5 | 362.3 | −27.9% |
| 48 | 598.1 | 284.1 | −52.5% |
| 63 | 768.4 | 321.3 | −58.2% |
| 64 | 242.5 | 248.1 | +2.3% |

Across the six sizes in the scalar path, mean time to first token
fell from **473.1 to 259.8 ms**. The reduction was 47.9% in the
first pair and 42.3% in reverse order. Mean client time fell from
624 to 411 ms. One 32-token candidate request took 674 ms to first
token. All three others took 254–262 ms. That outlier remains in
the table. The three control sizes averaged 168.3 and 170.3 ms
respectively. Mean GPU clocks over the affected requests were
2,234 MHz before and 2,108 MHz after.

| Cached coding turn | New tokens | Prior TTFT | New TTFT | Prior wall | New wall |
|---|---:|---:|---:|---:|---:|
| Retry an edit | 24 | 456 ms | 300 ms | 1.976 s | 1.832 s |
| Request a test | 14 | 357 ms | 226 ms | 1.181 s | 1.008 s |
| Report the run ID | 21 | 437 ms | 266 ms | 0.597 s | 0.426 s |

The three cached coding turns averaged **36.7% less time to first
token** and **13.0% less client time**. This is a prefill improvement.
Long cold prompts mainly use a different kernel, and startup and
steady decode were outside the comparison.

All 96 requests matched by case on prompt length, cached length,
finish reason, SHA-256 of the 129,280 first-token FP32 logits and
SHA-256 of returned token IDs. The 1,096 completion tokens included
validated tool calls and final answers. This checks these greedy
workloads on N1X. Other GPU architectures remain unmeasured.

## Reproduce

Use the same Windows ARM64 CUDA build options for both binaries.
Save a separate copy of the baseline server before rebuilding. The
baseline here already includes the [retry changes](retry.md). For
a comparison on the same tree, build the control with the two
attention headers from `ef6f3041` in a separate checkout. Keep all
other model settings and sources fixed.

Run the isolated test from an ARM64 Visual Studio developer shell
with the CUDA toolkit on PATH. The staging script reads the earlier
kernel from Git, so that revision must be available locally.

```powershell
python tests/stage_ds41_scalar_attention.py target/attn-test/scalar_attention.inc
nvcc -O3 -std=c++20 --use_fast_math -gencode=arch=compute_121a,code=sm_121a -Itarget/attn-test tests/bench_ds41_scalar_attention.cu -o target/attn-test/compare.exe
.\target\attn-test\compare.exe
```

For the [HTTP comparison](../../../native/windows/hvq_attention_band.py),
put both executables beside the runtime DLLs. Use an unused output
folder with the GPU and port 8081 free. Run the report on the same
machine and time zone as the measurements.

```powershell
python native/windows/hvq_attention_band.py target/hvq-short/band --base target/n1x/hv-turn.exe --new target/n1x/hv-unroll.exe
python native/windows/hvq_attention_band.py target/hvq-short/band --report-only
```
