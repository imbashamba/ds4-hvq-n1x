# First useful token on Windows N1X

These 1214 hVQ tests include model loading, deferred weights and the
first real request. Readiness ends when the HTTP model endpoint
responds. First useful token adds any warmup and the first 8K request
through its first token. The final timestamp includes both requests
and all 256 generated tokens.

Each comparison launched four fresh processes on AC in A/B/B/A order.
All used BF16 prefill, four Engram readers per shard, 2,048-row blocks,
grouped verification, automatic DSpark and no KV reuse. The
[runner](../../../native/windows/hvq_startup.py) uses the original
corpus calibration of 2,512 tokens per 8,192 bytes. It can therefore
send the 8,449-token request immediately, followed by 24,651 tokens.
Each request generates 128 tokens. OS caches remain intact.

## Short warmup

An 11-token prompt requesting the number four got an extra layer onto the register
kernel. The [four traces](startup-prime.csv) show layer 2 taking the
tile path after warmup, versus layers 1 and 2 on direct starts. The
alignment test includes a device pointer check. A tile fallback does
not by itself imply a misaligned file or different model layers.

| Mean of two runs | Direct | With warmup |
|---|---:|---:|
| Ready | 21.37 s | 21.38 s |
| Extra warmup | 0 s | 3.37 s |
| 8K request to first token | 10.98 s | 9.81 s |
| Launch to first useful token | 32.36 s | 34.56 s |
| 24K request to first token | 19.77 s | 19.63 s |
| Launch through both completions | 62.04 s | 64.91 s |

Leave automatic warmup out. The extra work outweighed the reduction
in first request latency on average. Launch to first useful token
ranged from 32.11 to 32.61 seconds directly and 32.48 to 36.64
seconds after warmup.

## Queued weight reads

A read-only probe on two 4 GiB spans of the local GGUF used 64 MiB
unbuffered reads in both orders. One outstanding read averaged
5.59 GiB/s, two averaged 6.92 GiB/s and four averaged 6.92 GiB/s.
These are disk reads without CUDA uploads. The existing loader already
overlaps GPU copies using four pinned buffers. It waits for each disk
read before issuing the next.

The [queued reader](../../../native/windows/ds41_weight_reads.hpp)
uses the existing [Windows event and read helper](../../../native/windows/ds41_expert_read.hpp).
It reopens the same file for unbuffered overlapped reads. For large
ranges the [CUDA loader](../../../ds4_cuda.cu) waits for the previous
upload on a slot before reading one chunk ahead into it. There are at
most two outstanding reads and no additional pinned buffers. Unavailable,
failed, short or out-of-range reads take the existing synchronous path.
Both pending reads drain before the handle closes, including on errors.


## Server results

The [queued-read comparison](startup-queued.csv) used the same
executable in all four runs. No warmup ran. Layers 1 and 2 used the
tile fallback throughout.

| Disk reads in flight | Ready | First useful 8K token | Both requests complete |
|---|---:|---:|---:|
| One, first | 21.47 s | 35.30 s | 65.23 s |
| Two, first | 19.11 s | 30.10 s | 60.27 s |
| Two, repeat | 19.63 s | 30.14 s | 60.38 s |
| One, repeat | 23.62 s | 35.90 s | 65.12 s |

Two reads saved 3.17 s to readiness (14.1%) and 5.48 s to the first
useful token on average. The final baseline startup was unusually
slow. The earlier direct starts on the previous executable averaged
21.37 s to readiness and 32.36 s to first token. Two trials per mode
support a startup gain but cannot isolate all first-request variation.
The subsequent 24K requests took 19.19 s to first token with one
read and 19.26 s with two. No sustained prefill gain is apparent.

All 16 measured requests across the two studies matched on prompt,
emitted token IDs, text and first-token FP32 logits for each size.
The queued runs had at least 5.71 GiB host memory available during
the 8K requests. The [native test](../../../native/windows/test_weight_reads.cpp)
compared all bytes of 31 chunks against ordinary file reads, including
an unaligned start across 4 GiB, a partial tail, repeated slot reuse,
insufficient capacity, a read past EOF, a short read, a size above
the Win32 limit and early shutdown with two operations outstanding.

The installed build passed the launcher's test and benchmark with all
71 rollback checks passing. The 35-token guide prompt generated 128
tokens at 25.4 decode tokens/s in this single smoke test.

## Reproduce

Use an ARM64 developer shell with CUDA. The Windows hVQ launcher
sets `DS4_N1X_DIRECT_WEIGHTS=2` by default. Use `1` to force single
unbuffered reads or `0` to disable direct reads through the launcher.
The benchmark harness explicitly selects its mode. Each run needs
a fresh output directory. Add `--report-only` to check existing traces.

```powershell
pwsh -NoProfile -File native/windows/build.ps1
cl.exe /nologo /EHsc /O2 /MD /std:c++20 /D_CRT_SECURE_NO_WARNINGS native/windows/test_weight_reads.cpp /Fotarget/n1x/test_weight_reads.obj /Fetarget/n1x/test_weight_reads.exe
target/n1x/test_weight_reads.exe "$HOME/models/Baekpica/DeepSeek-V4.1-Flash-1214-VQ-GGUF/DeepSeek-V4.1-Flash-vq8sh14-q4k-mtpnative.gguf"
python native/windows/hvq_startup.py primed target/first-prime
python native/windows/hvq_startup.py queued target/first-queued
```
