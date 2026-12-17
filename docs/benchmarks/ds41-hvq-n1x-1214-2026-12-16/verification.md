# 1214 hVQ verification on Windows N1X

## Shared BF16 inputs for gate and up projections

Each persistent block already brings a layer's VQ codebook into shared
memory. The [staged kernel](../../../cuda/ds41_vq_persist.cuh) also
copies the BF16 inputs once per block, after the upstream dependency
wait and before the existing barrier. It reloads each destination index
after the two dot products to shorten register lifetimes. It keeps the
same expert grouping, per-lane arithmetic, reduction order and BF16
rounding. Both kernels use 32 warps. In the ARM64 server object,
`cuobjdump --dump-resource-usage` reported 64 registers per thread
and a zero-byte stack for both staged kernels. The general 13-bit
kernel used a 16-byte stack.

The specialization requires six experts per token, 5,120 input
columns and 2,304 intermediate rows. The first 14 layers have a
64 KiB codebook and can stage two or three tokens. The remaining
26 layers have a 32 KiB codebook and can stage two to six tokens.
Each token adds 10 KiB. Wider batches, other shapes and failed
shared-memory grants retain the general kernel. This first trial left
single-token decoding and the down projection unchanged.

## Isolated measurements

The [CUDA benchmark](../../../tests/bench_ds41_vq_verify.cu) runs the
production kernels directly on 1214 weights from layers 0 and 14. It
uses synthetic BF16 inputs and four disjoint groups of experts to
vary the weights read on consecutive launches. Tokens in a batch
share zero, three or six of the same experts. All 4,147,200 BF16
outputs matched bit for bit. This checks the gate/up activation before
the down projection.

The table shows the percentage reduction in median CUDA event time
per launch. Each [sample](vq-kernel.csv) averages 96 launches. After
one warmup round, six rounds in original, staged, staged, original
order gave 12 samples per kernel per case.

| Codebook | Tokens | 0 shared | 3 shared | 6 shared |
|---|---:|---:|---:|---:|
| 13-bit | 2 | 14.66% | 8.60% | 9.30% |
| 13-bit | 3 | 15.47% | 8.00% | 4.50% |
| 12-bit | 2 | 8.06% | 1.12% | 4.17% |
| 12-bit | 3 | 6.41% | 2.16% | 0.35% |
| 12-bit | 4 | 7.27% | 3.35% | 0.03% |
| 12-bit | 5 | 5.92% | 1.61% | 5.06% |
| 12-bit | 6 | 5.83% | 3.96% | 4.06% |

The median across these equally weighted cases was 5.06%. Small
differences near zero are inconclusive. The test ran at automatic
clocks while the server was compiling. Real routing, graph scheduling
and other operations affect the HTTP result.

## Automatic verification over HTTP

The Windows 1214 hVQ launcher enables staging. Set
`$env:DS41_N1X_VQ_STAGE='0'` before starting to opt out. A directly
launched binary requires `DS41_N1X_VQ_STAGE=1` to opt in.

The [server comparison](staging.csv) used the same Windows ARM64
release binary (`efc6d85b4e1c`) for four fresh processes in off, on,
on, off order. Both configurations used automatic DSpark scheduling,
BF16, four readers, Engram prefetch, guarded graph reuse, adaptive
suffix sizing and 2,048-row prefill. Both staged passes logged both
successful shared-memory grants. The runner checks the grants, token
traces and first-token logits before writing results.

Times are sums in seconds, excluding startup and one warmup per pass.
The rows overlap. The first row covers five simulated OpenCode turns,
four code prompts, four arithmetic prompts and four prose prompts.
Warm repeats are the six second requests for each topic and task.
Verification is the sum of reported DSpark verification times.

| Workload | Off A / B | On A / B | Mean time saved |
|---|---:|---:|---:|
| All 17 requests | 60.455 / 56.318 | 55.825 / 55.892 | 4.33% |
| Five tool turns | 23.260 / 21.517 | 20.857 / 21.245 | 5.97% |
| Other 12 prompts | 37.195 / 34.801 | 34.968 / 34.647 | 3.31% |
| Six warm repeats | 17.296 / 17.302 | 17.197 / 17.214 | 0.54% |
| Verification | 30.440 / 28.917 | 29.035 / 29.122 | 2.02% |
| Two- and three-row verification | 15.156 / 14.490 | 14.313 / 14.676 | 2.22% |

Wall time fell in both orders, by 7.66% and 0.76%. The first baseline
had a slower 17K edit and different GPU clocks. Excluding the edit
reduced the mean saving to 2.95%. Verification alone took 0.71% longer
in the reverse pair. Automatic verification widths varied between
passes. The small improvement on warm repeats is a better guide to
steady use than the first pair alone. With two pairs on one N1X,
the 4.33% figure is specific to this workload.

The 1,387 measured output tokens per pass, prompt IDs, cache counts
and first-token FP32 logits matched across the four runs. This tests
the recorded inputs, without scoring wider model accuracy. All 1,348 AC
samples indicated connected. Mean SM clocks were 2,156 and 2,165 MHz
off versus 2,220 and 2,148 MHz on. Free host RAM stayed above 4.5 GiB.
Peak reported GPU memory was 98,230 MiB off and 98,231 MiB on.

## Grouped verification on N1X

During speculative decoding, the server checks several draft tokens
in one pass. Multiple tokens may use the same expert. For up to 32
sorted token-expert pairs, one warp now builds the groups in parallel
and preserves their order. Larger batches keep the serial grouping
loop. The down projection copies only the hidden vectors needed by
each block. At most two groups of two vectors add 18 KiB of shared
memory. The GPU must have at least as many SMs as token-expert pairs
for this specialization. The original kernel handles larger batches
and failed shared memory requests.

The [kernel measurements](grouped-kernels.csv) use the same layers,
BF16 input distribution and timing protocol as the isolated trial
above. Gate/up already stages the input in both arms. The down
comparison includes both grouping and staging. Each percentage is
the median reduction in kernel time across the listed cases.

| Projection | Layer | Tokens | Cases faster | Time saved |
|---|---:|---:|---:|---:|
| Gate/up | 0 (13-bit) | 2–3 | 4/6 | 0.33% |
| Gate/up | 14 (12-bit) | 2–6 | 15/15 | 1.97% |
| Down | 0 (13-bit) | 2–6 | 15/15 | 4.99% |
| Down | 14 (12-bit) | 2–6 | 11/15 | 1.69% |

The group tables matched on 4,096 randomized cases with 1–64 pairs,
including negative selections. All 4,147,200 gate/up BF16 values and
14,745,600 down projection partials (BF16-rounded floats) matched bit
for bit. Down projection benefited most when tokens shared no experts.
Its median saving fell from 10.11% with no overlap to 2.50% with all
six experts shared. Both down kernels used 64 registers per thread.
The new kernel reduced the per-thread stack from eight bytes to zero.

The [HTTP comparison](grouped-requests.csv) uses four fresh processes
of the same Windows ARM64 server (`5de079a14411`). Each pass runs the
same six code and six prose requests with a 256-token limit, automatic
draft widths, BF16, four Engram readers and KV reuse disabled. Times
exclude startup and one warmup. Throughput divides tokens after the
first by elapsed time after the first token, summed over all requests.
The first off/on pair included a switch to battery. We discarded both
timings and repeated that pair after the pause. A cold request that
failed memory admission and another interrupted AC run are excluded.
Runs 3 and 4 preceded 1 and 2 in time.

| Run | Grouped | Wall s | Decode s | Verification s | Decode tok/s | Mean SM MHz |
|---|---|---:|---:|---:|---:|---:|
| 1 | Off | 91.885 | 79.459 | 67.814 | 38.51 | 2,208 |
| 2 | On | 87.986 | 75.352 | 63.612 | 40.61 | 2,216 |
| 3 | On | 86.714 | 75.020 | 63.373 | 40.79 | 2,227 |
| 4 | Off | 87.779 | 76.010 | 64.202 | 40.26 | 2,219 |

All 3,072 output tokens per pass, prompt IDs, text and first-token
FP32 logit hashes matched. These are greedy parity checks on 12
distinct prompts, not a general accuracy score. Both codebook sizes
received their shared memory grants. Minimum free RAM was 4.47 GiB.
Peak GPU memory was 98,231 MiB off and 98,230 MiB on.

Decode time fell on 19 of 24 comparisons, by 5.17% and 1.30% across
the two orders. Pooled throughput rose from 39.37 to 40.70 tok/s.
Wall time fell 2.76%. The larger gain includes a slower baseline
after the pause. GPU clocks, available RAM and draft choices varied.
The smaller pair is the more conservative estimate.

The Windows hVQ launcher enables grouped verification. Set
`$env:DS41_N1X_VQ_GROUPS='0'` before startup to disable both
changes. For direct launches use `DS41_N1X_VQ_STAGE=1` and
`DS41_N1X_VQ_GROUPS=1` together. Single-token kernels are unchanged.

The installed build passed the four short launcher checks and 71
rollback checks. The 8,291-token retrieval and its exact resend both
returned 72519. First-token times were 6,259.4 and 54.1 ms. The
resend reused all 8,291 prompt tokens.

## Stopping drafts after misses

The [offline replay](draft-replay.csv) asks what it would cost to stop
drafting for the rest of a request after one or two consecutive rounds
with proposals and no accepted tokens. A zero-width round resets the
streak. The table uses the two staged passes above, excluding warmup.

| Misses | Task | Requests affected | Single steps needed | Estimated time replaced, s | Break-even tok/s |
|---|---|---:|---:|---:|---:|
| 1 | Code | 8 of 8 | 613 | 15.011 | 40.84 |
| 1 | Arithmetic | 8 of 8 | 160 | 3.264 | 49.03 |
| 1 | Prose | 8 of 8 | 970 | 28.262 | 34.32 |
| 2 | Prose | 8 of 8 | 810 | 23.979 | 33.78 |

Neither rule affected the ten tool turns. Two misses also spared all
code and arithmetic requests. The two-miss rule would have needed
33.78 tok/s on prose. The [earlier direct runs](../../evidence/experiments/n1x-1214-session.md#verification-width)
reached 32.0 and 32.2 tok/s with different reader and prefill settings.
At 32 tok/s, the estimated cost rises by 1.33 seconds across the eight
prose prompts. Keep automatic scheduling. A fresh direct comparison
would be needed to establish actual speed and output parity.

For each request the replay counts from the first round after the
trigger through the last emitted position, including any stop token.
It sums measured verification times plus the request's mean draft,
snapshot, rollback and argmax costs per verified round. It cancels
single steps already taken at width zero and gives no credit for
skipping their draft. It assumes unchanged output length, ignores
graph warmup for a new path and cannot predict later token choices.
These repeated prompts cover very little distinct prose.

### Final token

One draft can be skipped without predicting acceptance. When the
accepted prefix and the already known next token fill the output
budget, the next draft has no consumer. The driver now checks that
budget before launching. All four 128-token [novel traces](pack-corpus.csv)
ended on that boundary. The [host test](../../../tests/test_ds41_generate_boundary.c)
counts launches and waits for both direct and asynchronous drafts.
The previous condition failed 12 of 44 cases. The new one passed
all 44, including context-clamped requests. Run
`python3 tests/ds41_generate_boundary_gate.py` in Linux or WSL.
The effect on wall time has not been isolated.

## Reproduction

Use an ARM64 Visual Studio developer shell, the [Windows prerequisites](README.md#reproduction),
Python with NumPy and psutil, and the single-file 1214 hVQ model.
Recompile `ds4_cuda.cu` when building the server. A relink with an
older CUDA object cannot test staging. The isolated benchmark does
not link the server or write the model. It reads the header and the
first 144 experts of each selected layer.

```powershell
pwsh -NoProfile -File native/windows/build.ps1
nvcc -O3 -arch=sm_121a --use_fast_math -std=c++20 -Icuda -Xptxas=-v -Xcompiler="/O2,/MD,/Zc:preprocessor,/bigobj" -D_CRT_SECURE_NO_WARNINGS tests/bench_ds41_vq_verify.cu -o target/n1x/bench_ds41_vq_verify.exe
python native/windows/hvq_verify.py target/vq-kernel.csv
python native/windows/hvq_graph_trials.py staging target/vq-live --server target/n1x/ds4-server.exe
```

Use fresh output paths. Append `--report-only` to the last command
to check saved traces and regenerate the server and draft replay CSVs.

With the same build, run the group table test, the two kernel
comparisons and the four automatic-width server passes.

```powershell
python native/windows/hvq_verify.py target/grouped-kernels.csv --groups
python native/windows/hvq_pricing.py target/grouped-live --groups
```
