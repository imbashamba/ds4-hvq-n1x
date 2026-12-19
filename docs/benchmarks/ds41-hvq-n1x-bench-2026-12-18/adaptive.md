# Automatic DSpark on RTX Spark N1X

The Windows 1214 hVQ launcher starts sampled text at three proposals.
Two rounds with fewer than two accepted drafts move it to two. High
confidence and full acceptance can justify five. The [policy](../../../native/windows/n1x_schedule.h)
uses recent graph replay times to price wider batches. Only timing
estimates carry between requests. Fixed widths, greedy requests,
vision and requests with repetition penalties keep their existing paths.

## Sampled serving

| Policy | Mixed | Arithmetic | Tools | General | Total HTTP s | Mean SM MHz |
|---|---:|---:|---:|---:|---:|---:|
| Previous automatic | 28.75 | 26.60 | 52.65 | 27.55 | 120.11 | 2,319 |
| Adaptive default | **34.40** | **32.95** | **55.95** | **30.90** | **110.87** | 2,314 |

Rates are median decode tok/s across two passes of the same 44 seeded
requests at temperature 1. Arithmetic accounts for 24, tools 12 and
general completions eight per pass. Median decode rose **20.2%**.
Total HTTP time, including prefill, fell **7.7%**. The first control
was slower even on retrieval. In reverse order the median rose from
29.90 to 34.90 and elapsed time fell from 56.97 to 54.86 seconds.

All 176 checks and four 24,027-token retrievals passed. The two
128-token greedy continuations matched by token hash across processes.
Sampled outputs varied. The general checks test completion and nonempty
text, so these results do not establish equivalent accuracy.

| Task | Rounds at two | Three | Five |
|---|---:|---:|---:|
| Arithmetic | 47 | 279 | 27 |
| Tools | 0 | 25 | 203 |
| General | 254 | 62 | 20 |

The [request data](adaptive.csv) include observed widths for the new
policy. Blank width fields indicate the old policy did not log them.
SM MHz averages per-request means over the estimated decode window
using 250 ms GPU samples. The [earlier fixed-width trial](decode.md#full-serving-results)
used a separate build and dynamic clocks.

## Reproduce

Build the [Windows hosts](../../../native/windows/README.md). Run on AC
from the repository root with the installed hVQ files and no resident
model. The measured run requested 3,003 MHz on GPU 0 with
`nvidia-smi -i 0 --lock-gpu-clocks=3003,3003`. Effective clocks varied.
After testing, release a temporary lock with `nvidia-smi -i 0 --reset-gpu-clocks`.

```powershell
python docs/benchmarks/ds41-hvq-n1x-bench-2026-12-18/scheduler-serving.py target/adaptive-comparison
```

The [runner](scheduler-serving.py) uses fresh processes in previous,
adaptive, adaptive, previous order. It sets `DS41_N1X_ADAPTIVE` to
`0` or `1` with both decode optimizations on. The server SHA-256 was
`6439fba62f82627d9a50e900e5c89144649d30454bceb38b794630704183b231`.
An independent [dynamic-clock comparison](adaptive-dynamic.csv)
measured 29.55 to 34.80 tok/s with 114.26 to 111.30 HTTP seconds.
The improvement in both trials suggests the gain persists across
clock settings.
