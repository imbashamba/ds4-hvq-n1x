# Virtual memory management and shared weights

## Applicability and state

The CUDA weight owner uploads immutable tensor spans. For cross-process sharing, its broker passes allocation file descriptors over a Unix socket. Workers validate the manifest and map the spans into their own address spaces. Account separately for aligned copies, allocation granularity and session-private state.

## Prefill and decode

Reusing one owner allows fresh workers to benchmark the same resident weights. Record owner startup, import and per-worker scratch separately from timed inference. Changing a repack can change both kernel eligibility and physical residency.

## Validated and rejected techniques

For the Windows N1X 1214 hVQ loader, direct reads into the pinned stage
keep one-pass weight traffic out of the Windows file cache. Fall back to
the original handle for unsupported or unaligned reads. With flat staging,
startup fell from 46.23 to 21.40 s. The first answer and guide matched.
See [N1X hVQ I/O](../../evidence/experiments/n1x-1214-hvq.md#windows-hvq-io).
Shrinking the four staging buffers from 64 to 16 MiB cost about 16 s
at startup. Doubling them to 128 MiB improved startup but increased
temporary pinned memory by up to 256 MiB. Check answer hashes and
decode before tuning [staging size](../../evidence/experiments/n1x-1214-hvq.md#option-measurements).

For the N1X DeepSeek 1017 [elastic expert cache](../../evidence/experiments/n1x-1017-ssd.md#adaptive-expert-cache), keep graph addresses stable by reserving the largest bank and mapping whole slots with a spare at each level. The monitor must acquire the owning CUDA context and wait for in-flight work. A live release recovered 3,332 MiB while preserving prompt reuse, answers and draft counts.

The v0.1.0 ledger qualified K2's in-process VMM one-bank HTTP lane at a configured 32K. The external owner rejected that artifact at catalog inspection. For Qwen, extending the aligned Q8 repack from 160 to 278 tensors added 2.68 GiB of residency. A zero-growth assumption would underquote the serving plan.

## Numerical constraints and performance bound

Verify tensor identity, scope, offsets, live owner and successful cleanup. Mapping the same bytes changes their ownership, while repacking or selecting a different kernel needs its own result comparison. Size the physical allocations and runtime growth against GB10's single shared memory budget. Virtual address reservations alone cannot predict fit or tokens/s.

## Implementation and evidence

[CUDA owner](../../../tools/ds4_weight_server.cu) · [Manifest policy test](../../../tests/test_weight_manifest_policy.py) · [Broker lifecycle harness](../../../tests/ds4_weight_server_harness_smoke.py) · [Owner/worker contract](../../../misc/proof-harness/README.md) · [v0.1.0 gates](../../releases/v0.1.0.md)
