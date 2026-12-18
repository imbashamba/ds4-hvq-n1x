# How to isolate the 1214 hVQ performance gap

Start with the [observed gap](gap.md). The published GB10 rate of
43.7 tok/s is a reference for a different set of requests. Our first
target is a measurement in **milliseconds per emitted token for equal
work**. Keep the 24,027-token prefill separate. Use the sampled mix to
measure user impact after isolating a cause.

## 1. Establish a common baseline

- Run the client below against a freshly started local server on each
  host. Pin the same source tree and [model hashes](../../evidence/experiments/deepseek41-1214-spark-2026-12-15.md#artifact).
  Use the model ID `DeepSeek-V4.1-Flash-1214-hVQ`, one sequence,
  automatic DSpark, flat BF16, 2,048-row chunks, the same vision
  sidecar, no disk KV and the same 110,000 MB budget and 2 GB floor.
  Verify actual precision, chunk size, cache hits and backend from logs.
  Windows-only flags may have no Linux equivalent. List every remaining
  difference including driver and linked CUDA library versions.
- Use the [standalone corpus](README.md#reproduce-the-workload) for
  deterministic controls. Start with 2K and 8K, 128 greedy tokens.
  Capture prompt and output token hashes in a separate diagnostic pass.
  Compare common prefixes up to the first divergence. If outputs diverge,
  replay the same target IDs and draft batches before pricing a round.
  A fixed seed alone does not hold speculative work constant.
- Compare native Linux on GB10 with Windows on N1X. This measures a
  combined platform difference. A second Linux run on the same N1X
  would be needed to isolate OS effects. WSL retains a Windows host
  driver and can only test part of that difference.

### Portable serving client

Run this Python script from the repository root with `psutil` installed.
It uses the same client on both systems. Start the server separately on
loopback port 8081. Change the destination filename for each run.
Retain server stderr and GPU telemetry alongside the JSONL file.

```python
import csv, json, sys, time
from pathlib import Path
sys.path.insert(0, "native/windows")
import hvq_serving as fixture

report = Path("docs/benchmarks/ds41-hvq-n1x-bench-2026-12-18")
with (report / "serving.csv").open() as f:
    reference = [r for r in csv.DictReader(f) if r["run"] == "serving"]
seen = []
with Path("matched.jsonl").open("x", encoding="utf8") as out:
    def record(**row):
        row["end_unix"] = time.time()
        print(json.dumps(row), file=out, flush=True)
        if row["case"] == "warmup":
            return
        ref = reference[len(seen)]
        if (row["request_hash"] != ref["request_hash"] or row["cached"]
                or row["prompt"] != int(ref["prompt"])):
            raise ValueError(f"Input mismatch at seed {row['seed']}")
        seen.append(row)
    fixture.serving("http://127.0.0.1:8081", record)
if len(seen) != 45 or not all(r["passed"] for r in seen):
    raise ValueError("Incomplete or failed fixture")
```

## 2. Find which work costs more

The [N1X measurements](width.md) cover the standalone width sweep and
two fixed-width CUDA traces. Use the matching token hashes and graph
counts as controls when repeating this on GB10.

Use a fresh process per mode. Run **off, fixed three, fixed five,
automatic**, then reverse the order. Repeat the block three times
on AC with stable temperatures. Include two unchanged controls to
estimate run-to-run variation. Use the process as the repeat unit.
Report every paired difference, including regressions by task.

| Observation on identical token sequences | Next measurement and decision |
|---|---|
| Difference already present with DSpark off | Inspect one-token forward time first. Split CPU preparation, GPU execution and idle gaps. A draft-only change cannot explain this portion. |
| Difference appears only with DSpark | Count all steps, proposals, accepted IDs, single-token rounds and rollbacks. Compare time per round at the same width and route. If cost matches but work differs, investigate scheduler and acceptance. |
| Same work, slower GPU execution | Compare GPU timestamps for the same kernels, achieved DRAM bandwidth, clocks and memory faults. Separate custom VQ kernels from cuBLAS. Test a library change only if the affected calls account for a material portion of the gap. |
| Similar GPU execution, more idle time | Correlate GPU gaps with host submission, completion waits, graph capture, reads and CPU scheduling. Run a warm identical Engram trace and compare blocked demand time. Change one source of delay at a time. |
| Difference only in long prefill | Repeat flat BF16, aligned BF16, then aligned FP8 where supported. Report eligible layer counts, first-token delay, and accuracy checks separately. |

For fixed outputs, divide decode time by emitted tokens after the
first. Break that time down into non-overlapping intervals. Count GPU
busy time once across streams and assign gaps only when work is on
the critical path. Graph capture and host waits can overlap kernels.
Do not add them blindly. Split direct, capture and replay rounds.
Record dropped events and compare traced and untraced runs.

Windows has Nsight Systems 2026.5.2 (ARM64 target), Nsight Compute
2026.4.1 and CUPTI. The current shell failed the Nsight administrator
check for CPU sampling. Start with native timers and a short CUDA-only
trace with CPU sampling off. Verify the trace contains kernel timestamps
before tracing the full set. Use events on the actual compute stream
if profiler access or memory headroom prevents collection.

## 3. Test power independently

Sample GPU clocks, utilization, watts, cap flags and temperature at
250 ms. Synchronize the wall meter with request boundaries. Log
screen state, power mode, battery percentage and charging status.
Separate warmup, prefill and sustained decode. Report mean and peak
wall watts plus joules per generated token from integrated wall power.
For very short requests use repeated blocks longer than the meter's
sampling period. Compare cap duty and effective clocks for the same
work. Do not infer throughput from a peak reading or a TDP ratio.

## 4. Close the accounting

For each candidate, predict the saving in ms/token from its measured
critical-path time, then toggle it in both orders with tracing off.
Require the observed change to exceed same-mode variation and repeat
on held-out requests with the same output checks. Publish the measured
difference, the portion removed and the unexplained remainder. Keep
the sampled tool and arithmetic results separate. A change that wins a
median while slowing tools still needs a workload-specific decision.
