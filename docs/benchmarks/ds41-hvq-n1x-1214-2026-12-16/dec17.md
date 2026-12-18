# RTX Spark N1X • 1214 hVQ • December 17, 2026

The December 17 server processed the five selected prompts faster than
the December 16 server. The largest prompt took **57.98 s** end to end,
down from **107.32 s**. Most of the difference came before generation.

![Prefill and decode rates on the same N1X at five nominal prompt sizes](n1x-rates.svg)

Each pair below shows [December 16](sweep.csv) → [December 17](dec17.csv).
Prefill and decode come from server timings. Wall time includes the HTTP
round trip. The hashes in the December 17 CSV cover response text.

| Input tokens | Prefill tok/s | Decode tok/s | First token s | Wall s |
|---:|---:|---:|---:|---:|
| 4,268 | 668.7 → 980.2 | 22.1 → 28.1 | 6.39 → 4.36 | 12.14 → 8.91 |
| 8,449 | 716.5 → 1,188.8 | 20.0 → 27.2 | 11.81 → 7.12 | 18.19 → 11.80 |
| 16,546 | 700.8 → 1,239.0 | 22.0 → 27.2 | 23.63 → 13.38 | 29.42 → 18.07 |
| 32,749 | 659.8 → 1,223.6 | 18.9 → 26.4 | 49.68 → 26.81 | 56.39 → 31.66 |
| 66,608 | 661.6 → 1,262.5 | 19.3 → 24.8 | 100.74 → 52.84 | 107.32 → 57.98 |

## What changed

- **December 16** used `da5ff387`, 1,024-row chunks and all 32 target sizes
  from 2K through 64K. The table selects five matching rows from that [sweep](README.md).
- **December 17** used the local build based on `ef6f3041` with the
  [updated attention kernel](attention-band.md) and [verified retries](retry.md).
  It used 2,048-row chunks, four asynchronous Engram readers per shard,
  BF16, prefetch and guarded graph reuse. Server SHA-256 was
  `989c6d442c9540fa796721eebf3a54b6c03b22d0fba309c8ea0248c3421d541d`.

Both runs used a single sequence, automatic DSpark, temperature zero,
reasoning off and [the same text](../../../speed-bench/promessi_sposi.txt).
Each request generated 128 tokens with zero prompt tokens reused.
Each size ran once per build. The request order, OS file cache and GPU
clocks can affect timings. These measurements cannot establish accuracy
or assign the gains to individual changes.

On December 17, the driver saw the model at `/v1/models` after 18.65 s.
It then issued a separate 2,512-token calibration request before the five
measurements. The minimum sampled free RAM was 4.02 GiB, GPU memory
peaked at 98,213 MiB and all power samples showed AC. The full run took
152.10 s including startup and calibration.

## Reproduce the five points

Follow the [Windows build guide](../../../native/windows/README.md).
Install Python and `psutil`, use the default [local files](../../../README.md#deepseek-v41-flash-1214-hvq),
stop any running server and keep port 8081 free. From the repository root
in PowerShell, choose a new output directory for each run. The
[driver](../../../native/windows/hvq_benchmark.py) starts and stops its own server.

```powershell
@'
import argparse
import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, "native/windows")
import hvq_benchmark as bench

args = argparse.Namespace(output=Path("target/hvq-docs/repeat"),
                          model_dir=bench.DEFAULT_DIR, port=8081,
                          action="sweep", chunk=2048, minutes=0)
settings = dict(
    DS4_CUDA_NO_VQ_ALIGN="1", DS4_DS41_VQ_FP8="0", DS4_WEIGHT_RESIDENCY="eager",
    DS4_N1X_DIRECT_WEIGHTS="2", DS41_N1X_ENGRAM="1", DS41_N1X_READERS="4",
    DS41_N1X_ASYNC="1", DS41_N1X_PACK_Q="1", DS41_N1X_VQ_STAGE="1",
    DS41_N1X_GRAPH_REUSE="1", DS41_N1X_PREFETCH="1", DS41_N1X_VQ_GROUPS="1",
    DS41_N1X_COPY_RETRY="1", DS41_N1X_SUFFIX="1", DS41_N1X_PACK_MMA="1",
    DS41_N1X_FLAT_MMA="1", DS41_N1X_VERIFY_TRIAL="recover",
)
work = partial(bench.sweep, sizes=[4096, 8192, 16384, 32768, 65536])
bench.run(args, workload=work, overrides=settings, track_power=True)
'@ | python -
```

Compare the five `sweep` records in `requests.jsonl` against [dec17.csv](dec17.csv).
Use `meta.json` to check the executable, settings and LF-normalized corpus.
The corpus SHA-256 was `f53e0d80cb2d4492d24ebd63c7000c397b16ae70f9bf09b3763e5d8323ec209f`.
