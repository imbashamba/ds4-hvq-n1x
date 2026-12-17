# Scheduling busy experts first

The [single-Spark review](../../evidence/experiments/n1x-1214-one-spark.md)
suggested dispatching experts in descending token count. The
[staged experiment](../../../tests/stage_ds41_vq_order.py) changes
only the host list for the flat BF16 register kernel. Equal counts
keep expert ID order. Each expert still uses consecutive groups of up
to 32 tokens. The offsets, pair map, fixed pick reduction, L2 hints
and model files stay the same.

### Kernel checks

The [CUDA test](../../../tests/bench_ds41_vq_order.cu) used all 384
experts from layers 0 and 14 of the installed 1214 hVQ GGUF, with
synthetic counts for 12,288 routed pairs. The even case gives each
expert 32 pairs, so it is a control with identical lists. The skewed
case sends half the pairs to 64 experts and leaves 32 idle. The random
case draws an expert independently for each pair. These are controlled
loads. Actual routing depends on the prompt and layer.

All six cases checked the actual uploaded work list. Gate, up, SwiGLU
and down results matched across 534,773,760 bytes per case. The packed
down outputs matched too. [Elapsed times](order-kernels.csv) include
building and uploading the list, gathering, all three projections and
GPU synchronization. They exclude the common weighted reduction.
Each cell uses the median of 12 samples per order, interleaved in six
A/B/B/A rounds. Sorting alone took 0.52–1.65 µs on the CPU.

| Weight | Routing | Expert ID, ms | Busy first, ms | Change |
|---|---|---:|---:|---:|
| 13-bit | Even | 24.526 | 24.134 | −1.60% |
| 13-bit | Skewed | 26.816 | 26.386 | −1.60% |
| 13-bit | Random | 29.251 | 30.255 | +3.44% |
| 12-bit | Even | 21.842 | 21.843 | 0.00% |
| 12-bit | Skewed | 23.653 | 23.185 | −1.98% |
| 12-bit | Random | 25.948 | 27.151 | +4.64% |

The 13-bit control moved as much as the skewed case. The random
slowdowns exceed the cost of sorting alone. The register kernel assigns
row tiles to blocks in fixed strides. Reordering groups can therefore
change how many partial tiles each block handles. We did not measure
the per-block load directly.

### Server comparison

Four fresh processes ran the same uncached 8K and 24K requests in
A/B/B/A order after calibration. All [eight requests](order-sweep.csv)
matched on prompt, generated tokens, output text and first-token FP32
logit hashes. Each emitted 128 tokens. All 40 layers used packed
scratch. Layers 1 and 2 took the tile fallback in **both** builds,
leaving 38 layers eligible for reordering. Earlier short-warmup runs
used the tile fallback only at layer 2. The reason for the difference
has yet to be isolated.

| Run | 8,449 tokens, TTFT | 24,651 tokens, TTFT | Mean GPU MHz, 8K / 24K | Both requests, wall |
|---|---:|---:|---:|---:|
| A1, expert ID | 7.558 s | 19.631 s | 2,001 / 1,979 | 37.097 s |
| B1, busy first | 7.583 s | 19.160 s | 1,998 / 2,016 | 37.145 s |
| B2, busy first | 7.519 s | 20.580 s | 1,995 / 1,898 | 38.470 s |
| A2, expert ID | 7.825 s | 19.541 s | 1,911 / 1,954 | 37.109 s |

**Keep expert ID order.** Mean time to first token fell 1.82% at 8K
and rose 1.45% at 24K. Combined first-token time increased 0.53%.
Wall time including decode increased 1.90%. The 24K result reversed
with run order and clocks varied. Two passes per build cannot isolate
a small scheduling effect from that variation. The trial adds no new
runtime option or serving code.

### Reproduction

Run the following from an ARM64 Visual Studio developer shell with
the CUDA toolkit and the hVQ model. Staging writes under
`target/hvq-order`. It leaves the serving sources untouched.

```powershell
python tests/stage_ds41_vq_order.py
nvcc -O3 -arch=sm_121a --use_fast_math -std=c++20 -Itarget/hvq-order/cuda -Icuda -Xcompiler="/O2,/MD,/Zc:preprocessor,/bigobj" -D_CRT_SECURE_NO_WARNINGS tests/bench_ds41_vq_order.cu -o target/hvq-order/order.exe
python tests/bench_ds41_vq_order.py kernels target/hvq-order/kernels.csv
```

For the server comparison, save the normal build as the baseline.
Build a second copy using the same flags and objects, substituting
`target/hvq-order/ds4_cuda.cu` for `ds4_cuda.cu` at the CUDA compilation
step of [build.ps1](../../../native/windows/build.ps1). Link with
the staged object and keep the resulting executable alongside the
base server and its DLLs. Use a fresh output directory.

```powershell
python tests/bench_ds41_vq_order.py serve target/hvq-order/serve --base target/n1x/ds4-server.exe --trial target/n1x/hv-order.exe
python tests/bench_ds41_vq_order.py serve target/hvq-order/serve --report-only
```
