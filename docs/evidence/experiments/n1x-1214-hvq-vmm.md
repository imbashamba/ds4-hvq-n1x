# N1X expert residency for DeepSeek V4.1 Flash 1214 hVQ

## Live N1X test

**The 3.5 GiB reserve kept the sampled adapter footprint below 108 GiB
with a 4.1% increase in total request time.** The resident and adaptive
runs averaged 29.05 and 28.97 tok/s on decode. That difference is too
small to distinguish from run variation in a single pass.

| Mode | GPU peak GiB | Windows available min GiB | Ready s | First prefill s | Warm prefill tok/s | Decode tok/s | Ten requests s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Resident | 109.73 | 4.77 | 20.36 | 9.2 | 937 | 29.05 | 94.41 |
| Graph splits only | 109.74 | 4.86 | 19.64 | 9.3 | 934 | 28.40 | 96.00 |
| Fixed 2 GiB | 108.11† | 6.27 | 20.50 | 10.4 | 916 | 28.11 | 97.98 |
| Adaptive 3.5 GiB reserve | 107.44 | 6.91 | 19.63 | 11.9 | 930 | 28.97 | 98.27 |

One sequential pass per mode on the Windows ARM64 RTX Spark N1X, Balanced
power mode. The driver accepted `nvidia-smi -i 0 -lgc 1800,1800`. Median
observed SM frequency was 1,787 MHz. The setting does not prevent dips.
Order was fixed, adaptive, resident, then graph splits. All used the same
GGUF, width three, seed 42 and prefill cap of 2,048. The six sampled answer
hashes, four tool/worker checks and 20,034 cached prompt tokens matched
across all four runs. These checks cover only the exercised paths.

GPU peak sums dedicated and shared Windows adapter usage at each one-second
sample, including other processes. † Fixed-mode sampling began during the
first generation. Windows available memory was sampled every 250 ms.
Request time starts at readiness. Warm prefill combines the 4,969-token
guide and 8,508-token Rust review. Decode divides 1,536 generated tokens
by the sum of each generation's token count times its reported ms/token.
Tool checks are included in overall time only.

The adaptive run used a 3,072 MiB reclaim budget and a 3,584 MiB reserve.
DXGI reported 113,904 MiB, giving a 110,320 MiB (107.73 GiB) target.
All 98 samples after readiness were below it. The engine started at
3,072 MiB offloaded and settled at 2,318 MiB during the second request.
The minimum available Windows RAM improved by 2.14 GiB. The first two
prefills took 11.9 and 5.7 seconds versus 9.2 and 4.5 seconds resident.
Adaptive reloads totaled 7,536 MiB during prefill and 2,112 MiB during
decode. Pager service time was 3.56 and 1.60 seconds respectively.
Those times include remapping and synchronization inside the pager
and cannot be added to measured wall time.

The live run mainly exercised growth. A separate CUDA check simulated
a drop in the GPU budget. Reclaimed memory went from 2,048 to 1,922
and back to 2,050 MiB, including whole-span rounding. All 32 sampled
reloads matched the GGUF byte for byte. A single visit selecting all
384 experts kept every selected span mapped. This check does not
measure response to real desktop contention.

### What the engine controls

The table describes the pager binary when launched directly. The
[Windows launcher](../../../native/windows/README.md#hvq-weight-paging)
enables paging by default for flat hVQ and sets the reserves and parking limit.

| Setting | Meaning |
|---|---|
| `DS41_N1X_RECLAIM_MIB` | Unset disables paging. Zero keeps weights resident and measures graph splits by default. Positive values set initial offload, rounded up to whole spans per layer. |
| `DS41_N1X_RECLAIM_LIMIT_MIB` | Maximum pressure-driven offload. Defaults to the initial value. Must be at least that large and at most 1,024 MiB × (layers − 1). |
| `DS41_N1X_RESERVE_MIB` | Default headroom for both budgets. Zero by default. With both budgets disabled, offload stays fixed. |
| `DS41_N1X_GPU_RESERVE_MIB` | Overrides GPU headroom, 0–16,384 MiB. Zero disables this check. |
| `DS41_N1X_RAM_RESERVE_MIB` | Overrides host headroom, 0–32,768 MiB. Zero disables this check. |
| `DS4_N1X_BUDGET_NOTIFY` | Set to `0` to use polling alone. By default, try CUDA over-budget notifications to request an earlier sample. |
| `DS41_N1X_PARKING_MIB` | Parking ceiling for four chats with adaptive paging. Defaults to 768 MiB in the direct binary. The launcher sets 1,280 MiB independently of the weight offload limit. |
| `DS41_N1X_PAGER_OVERLAP` | Set to `1` to submit a GGUF read while remapping its destination. Default `0` serializes those operations. |
| `DS41_N1X_PAGER_LAYERS` | Eligible layers starting at layer 24. Default 4, range 2–15. |
| `DS41_N1X_VMM_LAYERS` | Number of layers with per-expert VMM allocations. Defaults to the paged layer count, zero when resident. Extra layers stay fully backed. |
| `DS41_N1X_SPLIT_LAYERS` | Number of graph splits, defaulting to the configured pager layer count. Must cover all configured pager and VMM layers, maximum 15. |

Adaptive operation requires positive initial offload and at least one
positive reserve. Every 500 ms a background thread samples dedicated
plus shared use across the adapter against DXGI capacity, and the
smaller of available physical RAM and remaining Windows commit. It
uses the tighter enabled constraint. A CUDA callback can wake the
sampler. Only the inference owner changes mappings, after router
synchronization or during idle waits.

Under pressure the owner releases unselected spans to cover the deficit
plus 128 MiB. After three seconds with over 512 MiB extra headroom it
can restore up to 128 MiB per half second on demand. A counter failure
or readings older than one second block growth. The reserve is a soft
target. Startup, long GPU operations, protected spans and the reclaim
limit can leave less space. Releasing a final whole span can overshoot
the limit by less than 6 MiB after initial per-layer rounding. This
experiment does not change KV capacity.

The pager keeps expert zero resident because persistent decode reads
its codebooks even when the router skips it. It caches all matrix headers
during initial staging. Shared pages and draft towers remain resident.
The live policy starts by releasing low-numbered experts after zero in
each eligible layer. Every router visit protects the entire selected set,
including verification rows. Each miss reloads original GGUF bytes at
the same virtual address, recycling a 4 or 6 MiB allocation when growth
is disabled. The server stops on a mapping or read error.

### Reproduce the live comparison

Use the single-sequence, flat 1214 hVQ model and a current normal native
build. Stop other servers first and use fresh output directories. The
test harness starts and stops one server per invocation. `--control`
disables the separate route tracer. `--fixed` pins verification width
three and a 2,048-row prefill cap. To test another workload, add
`--varied` to every arm.

```powershell
pwsh -NoProfile -File native/windows/build.ps1 -ExpertPager
$pager = 'target/n1x-pager/ds4-server.exe'
$run = 'native/windows/hvq_route_probe.py'
python $run target/live/base --server target/n1x/ds4-server.exe --fixed --control
python $run target/live/split --server $pager --fixed --control --reclaim-mib 0
python $run target/live/fixed --server $pager --fixed --control --reclaim-mib 2048
python $run target/live/auto --server $pager --fixed --control --reclaim-mib 3072 --reserve-mib 3584
```

Inspect `[pager]` in `server.log` for phase counts, payload MiB,
service time, current reclaim and pressure events. Compare the answer
hashes, tool values and token counts in `requests.jsonl`. Use Windows
GPU Adapter Memory counters for the combined footprint. On this machine
`nvidia-smi` mostly reflects the dedicated portion.

## Pressure and parked chats

A four-request check used independent GPU and host reserves. During
prefill the owner increased offload from 1,024 to 2,236 and then
3,072 MiB. After a four-second idle interval the parent and worker
resumed with 3,100 and 2,817 cached tokens, matching the resident
control. The tool name and all three answers matched.

```powershell
python $run target/live/chats --server $pager --fixed --control --pressure-smoke --pager-overlap --reclaim-mib 1024 --reclaim-limit-mib 3072 --gpu-reserve-mib 3584 --ram-reserve-mib 7168
```

A separate CUDA check deliberately set the host reserve above available
RAM. Idle offload rose from 2,048 to 3,072 MiB with CUDA notifications
registered and with polling alone. Simulated recovery and renewed
pressure ended at 3,074 MiB. All 32 reloads matched the GGUF and all
384 experts could be selected together. The [policy test](../../../tests/test_hvq_pager_pressure.cpp)
covers stale readings, recovery, protected selections and the limit.
A real driver over-budget event and prolonged desktop contention remain
untested.

## Long chat parking on the launcher

Two separate four-chat runs used the pager, automatic DSpark,
a 3,072 MiB initial offload and 3,584 MiB GPU and RAM reserves. Each
filled four slots in the order 64K, 128K, 64K, 128K, then resumed each
in that order. The server ran one request at a time. The first run
limited parking to 768 MiB and offload to 3,072 MiB. The second raised
the ceilings to 1,280 and 3,584 MiB. Both used a 1,800 MHz request.

| Four-chat result through the last resume | Original limit | Adaptive parking |
|---|---:|---:|
| Peak parked MiB | 745.8 | 1,174.9 |
| Peak weight offload MiB | 3,072 | 3,424 |
| Edit checkpoints dropped for budget | 3 | 0 |
| Turn checkpoints dropped for budget | 2 | 0 |
| 64K cached / prompt, both returns | 65,550 / 65,562 | 65,550 / 65,562 |
| 128K cached / prompt, both returns | 131,018 / 131,032 | 131,020 / 131,032 |

All four answers were correct after switching in both runs. The benefit
for short continuations was small. Both 128K chats retained the answer
tokens along with the original prompt, saving two tokens each. The
additional edit checkpoints matter when the last user question changes.
The adaptive run released 352 MiB of additional weights at idle. Combined
adapter use peaked at 107.89 GiB in one-second samples during the run,
including subsequent edits. Available RAM reached a low of 6.75 GiB.
Reserves remain soft, especially between samples.

An edit is a branch. The server keeps the original history when borrowing
a prefix. With four slots occupied, making a branch can replace another
history even if enough bytes remain. In the four-chat edit sequence one
of four edits hit. Two lost their histories to replacement and one had
only 126 fresh tokens after the saved boundary. The decoder needs 128.
The pager now prefers an earlier existing boundary when a shorter final
question would otherwise lose the window. Its restore checks are unchanged.

The final build was verified separately using two long chats after
a parent and worker tool call. Both agent returns hit (3,100/3,112
and 2,817/2,834 tokens). Editing the long chats replaced those two
older agent slots. All answers matched. Times below are seconds from
request submission to the first nonempty streamed answer.

| Request | 64K cached / prompt | First answer s | 128K cached / prompt | First answer s |
|---|---:|---:|---:|---:|
| First | 0 / 65,548 | 54.797 | 0 / 131,018 | 114.503 |
| Exact repeat | 65,548 / 65,548 | 0.131 | 131,018 / 131,018 | 0.227 |
| Resume after switch | 65,550 / 65,562 | 0.472 | 131,020 / 131,032 | 0.519 |
| Shorter first question | 63,488 / 65,546 | 2.880 | 129,024 / 131,016 | 5.082 |

These are individual observations. The earlier boundary addresses the
short suffix case. It does not change the four-slot replacement policy.
The final build was not retested with four edited branches.

For a short tool loop and two long chats, start a fresh server with
`.\ds4-n1x.ps1 start -Profile ds41f` and run
`python native/windows/hvq_context_cache.py --edits`. Restart before
the separate four-slot test with `--four-chats`. To compare the prior
limits, use `-ParkingLimitMiB 768 -ReclaimLimitMiB 3072` for the original run
and `-ParkingLimitMiB 1280 -ReclaimLimitMiB 3584` for the adaptive run. These synthetic requests exercise
the chat API and cache accounting. They do not qualify an extended
OpenCode workload or measure long-context reasoning quality.

## Live overlap comparison

**Overlapping reads cut mean pager time by 26% at a fixed 3 GiB
offload.** The mean of the two decode rates rose from 30.83 to
32.12 tok/s (+4.2%). The gains were 6.8% and 1.7% in the two pairs.
Requests finished 8.60 s and 2.46 s sooner. The pager itself saved
1.76 s on average. The first serial prefill took 11.4 s versus 8.2 s
in the reverse run, so the full wall-time difference cannot be
attributed to overlap alone.

| Mode | Pager prefill s | Pager decode s | Prefill tok/s | Decode tok/s | Ten requests s | Peak GPU GiB | Min free RAM GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Serial 1 | 4.47 | 2.13 | 663.93 | 30.18 | 94.97 | 106.73 | 7.33 |
| Overlap 1 | 3.31 | 1.59 | 780.26 | 32.23 | 86.37 | 106.75 | 7.36 |
| Overlap 2 | 3.40 | 1.60 | 790.09 | 32.01 | 86.68 | 106.71 | 7.22 |
| Serial 2 | 4.59 | 2.24 | 737.05 | 31.47 | 89.14 | 106.71 | 7.46 |

Four fresh servers used the same test binary with a fixed 3,072 MiB
offload, layers 24–27, verification width three and prefill cap 2,048.
A fixed budget keeps pressure changes from moving the target during
the comparison. The 1,800 MHz clock request was accepted for the series.
Median SM clocks were 1,781–1,787 MHz. The two modes ran in both orders.

The same ten requests ran in each process. Pager times sum all ten.
Prefill throughput covers the first four uncached text prompts and
includes first-use costs. Decode covers 1,536 generated tokens in the
first six requests. Request time excludes server startup. The six
sampled answer hashes, four tool and worker checks, and 20,034 cached
tokens matched the resident control. Counts of misses and bytes matched
per request and phase. Each run reloaded 10,388 MiB during prefill
(2,413 misses) and 3,848 MiB during decode (890 misses).

With the **3.5 GiB adaptive reserve** enabled, one additional pair
ran overlap first and serial second. Both stayed below the 107.73 GiB
target in one-second adapter samples and matched every resident check.

| Mode | Pager prefill s | Pager decode s | Prefill tok/s | Decode tok/s | Ten requests s | Peak GPU GiB | Min free RAM GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Overlap | 2.36 | 1.19 | 803.10 | 32.32 | 85.93 | 107.53 | 6.57 |
| Serial | 3.34 | 1.46 | 771.17 | 31.82 | 87.44 | 107.49 | 6.51 |

The adaptive pool settled at 2,236 MiB offloaded with overlap and
2,222 MiB with serial reads. For the 461 decode misses with overlap, pager
time averaged 2.58 ms per miss. Serial reads averaged 3.20 ms across
455 misses. The 1.6% decode
gain is a single observation. Neither run experienced a pressure-driven
shrink. Repeat with `--reserve-mib 3584` and fresh directories.

The [pager](../../../native/windows/hvq_pager.cpp) queues one read on
the Windows thread pool, using the existing model file and pinned
buffer. The inference thread remaps the victim while the read runs.
It waits for the complete payload before uploading or launching any
dependent graph. No second weight buffer is needed. The
[reader test](../../../tests/test_hvq_pager_read.cpp) covers repeated
use, shutdown, payload offsets, errors and incomplete reads in both
modes. A separate CUDA check compared 32 reloaded spans with the GGUF
and verified a full layer stayed mapped when all experts were needed.

To reproduce with the new `-ExpertPager` build, run these commands after
setting `$run` and `$pager` as above, under the same GPU clock setting.

```powershell
foreach ($name in 'serial1','overlap1','overlap2','serial2') {
    $extra = @()
    if ($name.StartsWith('overlap')) { $extra = @('--pager-overlap') }
    python $run "target/live/$name" --server $pager --fixed --control --reclaim-mib 3072 @extra
    if ($LASTEXITCODE) { throw "Benchmark failed for $name" }
}
```

## Expert reload cost

The [standalone CUDA probe](../../../native/windows/hvq_vmm_probe.cpp)
measured a 34% lower median reload time with overlap. The difference
from uploading the same bytes to a fixed slot was only 0.04 ms.
The [live test](#live-overlap-comparison) above measures the overlap
benefit with the original layout. It does not benchmark a native slot kernel.

| Reload path | Median ms | p95 ms | Estimated prefill service s | Estimated decode service s |
|---|---:|---:|---:|---:|
| Read, then remap | 1.90 | 2.86 | 3.45 | 0.96 |
| Submit read, remap, wait for completion | 1.25 | 1.87 | 2.35 | 0.66 |
| Fixed slot, same 4 or 6 MiB span | 1.29 | 1.90 | 2.39 | 0.67 |
| Fixed slot, complete 6,655,096-byte expert | 1.65 | 2.29 | 3.04 | 0.85 |

Each path reloaded the 383 eligible experts of layer 24 twice in each
of two shuffled orders. Within each size class the starting path rotated
and the second pass reversed the path order. The Windows unbuffered read,
mapping work and synchronized upload were timed together. Every measured
transfer passed a byte comparison outside the timed region. The driver
accepted a 1,800 MHz lock for both runs. These measurements used two VMM
addresses or one fixed allocation with the model server stopped.

The last two columns weight the mean times by the adaptive run's misses
in the 4 and 6 MiB classes, respectively. Prefill had 1,494 and 260,
decode had 408 and 80. Overlap would save about 1.10 s of prefill and
0.31 s of decode service at those counts. This estimate assumes unchanged
routing and miss counts. The serial probe projects 0.96 s for decode
where the live pager measured 1.60 s, so the probe alone cannot predict
end-to-end speed.

The fixed-slot tests omit the cost of resolving expert addresses. The
[current kernel](../../../cuda/ds41_vq_row.cuh) reads offsets relative
to a layer blob, including the shared codebook. A private page can split
a matrix. Reusing those pages as independent slots requires additional
address handling. Moving complete experts simplifies lookup but reads
more bytes. Any live comparison should preserve expert zero, validate
prefill and decode against identical inputs and count the memory used
by slot metadata and staging.

To repeat with the tested local GGUF, build `-RouteProbe` and set
`$model` to the file path. The offset is specific to this file. The
probe checks the layer header and expert stride before timing.

```powershell
foreach ($seed in 41,42) {
    & target/n1x-probe/hvq_vmm_probe.exe $model --compare-slots 67509636384 $seed |
        Set-Content -Encoding ascii "reload-$seed.csv"
}
```

## Four or eight layers

**Use six layers for the next 3 GiB offload experiments.** Six gave the
highest mean decode rate, the smallest spread and the shortest mean
request time. Its lead over four was 1.2% and their ranges overlap.
Eight won three of four adjacent comparisons against four but also had
the slowest single run. The initial four-layer advantage did not hold
across repeated launches. The production server remains unchanged.

The [24 individual launches](n1x-1214-hvq-layers.csv) used the same
isolated server and prompts on AC. Each main configuration ran four
times. Each control ran twice. The driver accepted a 1,800 MHz request
for both batches. Median SM clocks per run were 1,781–1,787 MHz and peak
temperatures were 58.7–63.0 °C. Every launch matched the resident reference
on six response hashes, four agent checks, 20,034 cached tokens and 531
text verification rounds.

### Fixed 3 GiB offload

| Layers | Mean decode tok/s | Sample SD | Range tok/s | Mean prefill tok/s | Mean ten requests s | Decode reads MiB | Peak GPU GiB | Min free RAM GiB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 31.55 | 0.78 | 30.82–32.24 | 721 | 90.69 | 3,848 | 106.85 | 7.02 |
| 5 | 31.45 | 0.36 | 31.16–31.97 | 723 | 90.66 | 2,806 | 106.96 | 7.23 |
| 6 | **31.94** | **0.33** | 31.70–32.43 | **749** | **88.61** | 1,970 | 107.11 | 6.90 |
| 8 | 31.46 | 1.31 | 29.60–32.60 | 719 | 90.44 | 1,408 | 106.90 | 7.25 |

Averages give each fresh server equal weight. Decode counts 1,536 tokens
in six text responses using the reported ms/token. Prefill covers the
first four uncached prompts including first use. Request time starts
at readiness. Read volume covers all ten requests. Peak GPU sums
dedicated and shared adapter use at each one-second sample. RAM is
sampled every 250 ms. Extremes span all launches in the row. These
samples cannot rule out shorter spikes.

The process read rate during loading changed mid-study. Between the
1 and 90 GiB read counters, median throughput fell from 5.54 GiB/s
in the first 13 launches to 2.94 GiB/s in the last 11. Median readiness
went from 19.17 to 36.26 s. This measures the entire loading path.
The cause of the change is unknown. Each main layer count ran twice
in each period. No launch was dropped.

| Layers | First period mean decode tok/s | Second period mean decode tok/s |
|---:|---:|---:|
| 4 | 32.22 | 30.87 |
| 5 | 31.57 | 31.34 |
| 6 | 32.11 | 31.77 |
| 8 | 31.10 | 31.82 |

### Separating the effects of graph splits and VMM

| Paged layers | VMM layers | Graph splits | Mean decode tok/s | Verify ms/round | Pager ms/round | Decode reads MiB |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 4 | 4 | 31.55 | 81.67 | 3.46 | 3,848 |
| 4 | 4 | 8 | 31.66 | 81.44 | 3.39 | 3,848 |
| 4 | 8 | 8 | 30.82 | 83.86 | 3.26 | 3,848 |
| 8 | 8 | 8 | 31.46 | 82.03 | 1.65 | 1,408 |
| 0 | 8 | 8 | 29.80 | 86.83 | 0 | 0 |
| 0 | 0 | 8 | 29.96 | 86.31 | 0 | 0 |

The first layers starting at 24 are eligible for replacement. Any
extra VMM layers keep all their original weights mapped. Extra split
points perform the same [router readback](../../../ds4_ds41_forward.inc)
and [graph synchronization](../../../ds4_ds41_graph.inc) with no
replacement. They also serialize shared-expert work when a side stream
would otherwise be used. Verification and pager times cover the same
six text responses and overlap.

Adding four splits alone showed little mean cost. With four layers
paging and eight splits, mapping the extra four layers through VMM
reduced decode by 0.42 and 1.25 tok/s in the two orders. With all
weights resident, the difference changed sign. Both resident controls
peaked above 109 GiB and used eight splits. They do not represent the
production graph.

The two eight-layer launches in the first period reloaded identical
bytes. The slower run spent **less** time in the pager (1.26 versus
1.55 ms/round) but more in verification (87.79 versus 78.86 ms/round).
Their busy SM clocks averaged 1,760 and 1,761 MHz. These observations
leave the variation in verification unexplained. Profile per-layer GPU
time and placement across fresh launches before attributing it to
router synchronization, SSD waits or the allocator.

### Reproduce the layer comparison

The coding prompts read files from the working tree. Use the prompt
sources at `a1d5af11` for the original text, including the settings guide.
Use the diagnostic build, `$run` and `$pager` defined above. Each
row in the CSV specifies a fresh run, in execution order. Start with an
empty output directory. The command records SM clocks, temperature and
available RAM. For combined GPU usage, additionally sample the Windows
GPU Adapter Memory counters for the CUDA device's LUID once a second.

```powershell
$cases = Import-Csv docs/evidence/experiments/n1x-1214-hvq-layers.csv
nvidia-smi -i 0 -lgc 1800,1800
if ($LASTEXITCODE) { throw "Clock request failed" }
try {
    foreach ($case in $cases) {
        $layers = [int]$case.paged
        $extra = @('--reclaim-mib', '3072', '--pager-overlap')
        if (!$layers) {
            $layers = [int]$case.splits
            $extra = @('--reclaim-mib', '0')
        }
        python $run "target/layout/$($case.run)" --server $pager --fixed --control --pager-layers $layers --vmm-layers $case.mapped --split-layers $case.splits @extra
        if ($LASTEXITCODE) { throw "Run failed for $($case.run)" }
    }
} finally {
    nvidia-smi -i 0 -rgc
}
```

## Offload curve for the live policy

The [fixed-budget replay](../../../native/windows/hvq_route_replay.py)
uses the live pager's initial release order, pinned expert zero,
first occurrence within each router visit and separate 4 and 6 MiB
LRU queues. It includes calibration requests. The table shows the
GGUF payload reloaded during decode across each complete trace.
The budgets specify **offloaded weights**, independent of free RAM.
A given reserve can lead to different offload as other applications
change their memory use.

| Target GiB | Layers | Released MiB | Coding MiB | Varied MiB |
|---:|---:|---:|---:|---:|
| 0 | 4 or 8 | 0 | 0 | 0 |
| 1 | 4 | 1,024 | 324 | 1,454 |
| 1 | 8 | 1,040 | 330 | 1,550 |
| 2 | 4 | 2,048 | 1,192 | 4,166 |
| 2 | 8 | 2,048 | 606 | 3,118 |
| 3 | 4 | 3,072 | 3,848 | 9,900 |
| 3 | 8 | 3,088 | 1,408 | 5,152 |
| 4 | 8 | 4,096 | 2,766 | 9,112 |
| 5 | 8 | 5,136 | 5,502 | 14,758 |
| 6 | 8 | 6,144 | 8,872 | 20,548 |
| 7 | 8 | 7,200 | 13,288 | 27,680 |

At 3 GiB the wider pool reduced rounds with reads from 359 to 207
of 540 on the coding trace and from 829 to 564 of 1,103 on the
varied trace. The measured coding miss counts and bytes matched
replay for both prefill and decode at four layers with 2 and 3 GiB,
and eight layers with 3 GiB. The remaining rows are projections.
Use `--pager-layers` on the saved trace as shown in the
[replay instructions](#reproduce-the-offline-replay). Add
`--reclaim-gib 1 2 3` to choose specific budgets.

## Offline route replay

The [replay results](n1x-1214-hvq-vmm.csv) below simulate policies across all 40 layers. The original live comparison used four layers to limit graph splits.

## Why adapt to recent use?

The installed flat hVQ GGUF contains 40 main layers with 384 experts each.
The router selects six experts per row. The busiest 1,536 accounted for
63.2% of decode selections in the coding and guide suite and 48.3% in the
varied suite. Only 397 of those 1,536 were common to both lists. These
counts exclude calibration and include speculative verification rows.
Ties use ascending layer and expert ID.

At a 2 GiB target, a fixed set chosen by calibration required 43,754 MiB
of decode reads on the varied suite. Admitting new experts and recycling
equal-sized slots reduced that to 2,594 MiB. Exponential decay reduced it
slightly further to 2,570 MiB. With a 5 GiB target, decay increased reads
from 7,936 to 8,036 MiB. Half-lives of 8, 32 and 128 forward batches gave
316, 313 and 315 rounds with misses at 2 GiB, compared with 314 for LRU.
The extra scoring work has no consistent payoff here.

## Results by workload

Each cell counts decode forwards that would need at least one SSD read,
divided by all decode forwards. The final column counts read volume per
generated token. The cache persists in request order within a suite.
The two tool loops each made eight calls and generated a final report.

| Workload | 2 GiB | 5 GiB | MiB/token at 2 GiB |
|---|---:|---:|---:|
| Guide | 15/107 | 49/107 | 0.27 |
| Rust review | 25/121 | 49/121 | 0.42 |
| Cached guide follow-up | 8/82 | 19/82 | 0.17 |
| Cached Rust follow-up | 7/113 | 19/113 | 0.19 |
| JSON | 66/125 | 98/125 | 1.14 |
| Math | 56/151 | 105/151 | 0.81 |
| Chinese and Spanish | 114/261 | 188/261 | 2.14 |
| 17,847-token ledger | 13/66 | 45/66 | 0.29 |
| Cached ledger follow-up | 21/80 | 64/80 | 0.73 |
| Tool lookups | 23/166 | 55/166 | 0.16 |
| Tool reports | 21/119 | 48/119 | 0.21 |

A prompt cache hit avoids repeated prefill. It does not ensure that the
next generated tokens follow the same expert routes. The ledger follow-up
reused all 17,847 prompt tokens and switched to writing a Python validator.
At 5 GiB, one multilingual round needed 32 reloads. These short, synthetic
workloads characterize individual traces, not typical language or task
performance. There was no scoring of generated prose or code.

## Memory and I/O tradeoff

The varied suite generated 3,379 tokens in 968 decode rounds. The guide,
code and parent/worker suite generated 1,177 tokens in 431 rounds.
The table uses separate LRU pools for 4 and 6 MiB spans.

| Target | Guide/code rounds with reads | Varied rounds with reads | Varied prefill MiB | Varied decode MiB | Varied rounds with 3+ reads |
|---:|---:|---:|---:|---:|---:|
| 0.5 GiB | 7 | 101 | 468 | 624 | 4 |
| 1 GiB | 24 | 178 | 1,030 | 1,280 | 14 |
| 2 GiB | 59 | 314 | 2,030 | 2,594 | 47 |
| 3 GiB | 94 | 434 | 3,458 | 4,264 | 96 |
| 4 GiB | 121 | 532 | 4,982 | 6,026 | 154 |
| 5 GiB | 142 | 603 | 6,224 | 7,936 | 217 |
| 8 GiB | 236 | 760 | 10,826 | 13,368 | 383 |

The N1X driver reported 2 MiB minimum and recommended granularity.
Assuming a page-aligned base per layer, each expert owns two or three
complete interior pages. Shared boundary pages, codebooks, slot tables
and the three draft towers stay resident. A target rounds up to whole
eligible spans. The model needs new mappings for this to work because
[CUDA VMM](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__VA.html)
requires unmapping a complete mapping. This projection omits mapping
metadata, alignment changes, private slots needed by concurrent work
and scratch buffers.

The [hardware probe](../../../native/windows/hvq_vmm_probe.cpp) sampled
192 random unbuffered GGUF reads per size after eight warmups. It
recycled a CUDA allocation between two virtual addresses, restored access,
uploaded from pinned memory, synchronized and spot-checked readback.

| Span | Median read | Median remap | Median upload | Median total | p95 total |
|---|---:|---:|---:|---:|---:|
| 4 MiB | 1.64 ms | 0.42 ms | 0.39 ms | 2.50 ms | 3.12 ms |
| 6 MiB | 2.24 ms | 0.45 ms | 0.39 ms | 3.12 ms | 3.59 ms |

The CSV multiplies miss counts by mean total times of 2.5524 and
3.1667 ms. Serial reload service on the varied suite would sum to
1.48 seconds of decode and 1.16 seconds of prefill at 2 GiB. At 5 GiB
that becomes 4.77 and 3.74 seconds. These estimates omit overlap,
competition with Engram reads, routing checks and graph interruption.
The probe used two addresses with the model server stopped. A live
implementation must validate the mapping count and cost under load.

## Experiment design

Two separate guide and Python requests calibrate each run. The replay
ranks experts by distinct layer visits, breaking ties by ID. Each
forward deduplicates experts within a layer, protects the whole selected
set during replacement, and charges for rejected speculative rows.
Only the main network is traced. A forward includes one or more rows.
Early prefill chunks visited layers 0–19, final chunks and decode ran all
40. Model weights and sampling inputs are unchanged by the route probe.

- `static` borrows missing spans for a single layer visit without admission.
- `lru` shares a single page budget. `slots` recycles equal-size handles.
- `decay` selects the smallest exponentially discounted visit count within
  each size class. Its default half-life is 32 forward batches.
- `late` protects layers 0–19 and takes the full target from layers 20–39.
  At 2 GiB it raised varied decode misses from 314 to 359 rounds.
- `hindsight` uses the entire test sequence to choose a static set
  for decode. This is a diagnostic with knowledge of future requests.

The trace adds mapped-host writes to CUDA graphs and drains after existing
synchronization. With fixed width three and 2,048-row cap the probe and
installed binaries matched on all ten requests, including six sampled
answer hashes and four tool/worker checks. With automatic scheduling,
verification widths differed and five of six sampled hashes differed
despite the fixed seed. Avoid inferring output equivalence or timing
from the diagnostic build under automatic scheduling.

## Reproduce the offline replay

Use a current normal native build and the existing local model. Stop the
server first. Use fresh run directories. The probe reuses the installed
native objects except for `ds4.c`. It writes the diagnostic programs
under `target/n1x-probe`. The Python scripts require NumPy and psutil.

```powershell
pwsh -NoProfile -File native/windows/build.ps1 -RouteProbe
$probe = 'target/n1x-probe/ds4-server.exe'
python native/windows/hvq_route_probe.py target/routes/code --server $probe
python native/windows/hvq_route_probe.py target/routes/varied --server $probe --varied
python native/windows/hvq_route_replay.py target/routes/varied --reclaim-gib 0.5 1 2 3 4 5 8 --per-case --json target/routes/results.json --counts-csv target/routes/counts.csv
python native/windows/hvq_route_probe.py target/routes/fixed --server $probe --fixed
python native/windows/hvq_route_replay.py target/routes/fixed --pager-layers 4
python native/windows/hvq_route_replay.py target/routes/fixed --pager-layers 8
python native/windows/hvq_route_probe.py target/routes/control --server target/n1x/ds4-server.exe --fixed --control
$model = (Get-Content target/routes/code/meta.json -Raw | ConvertFrom-Json).command[3]
& target/n1x-probe/hvq_vmm_probe.exe $model | Set-Content -Encoding ascii target/routes/reloads.csv
python tests/test_hvq_route_replay.py
```

The GiB setting here belongs to the offline replay. Keep raw route files local. They contain
expert IDs and batch shapes that can reveal workload patterns.

## Related designs

[SnowLLM](https://snowllm.dev/docs/disk-offload) allocates more slots to
the early layers and protects active experts during replacement. Its
published 1214 support uses IQ weights. [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-moe-cache.cpp)
uses decaying frequency and recency. [DynaMoE](https://huggingface.co/unigilby/DeepSeek-V4.1-Flash-1214-SiOQ-DynaMoE-2.1bpw-sm12x)
promotes hot experts to a higher-precision pool on two Sparks. Its
resident lower-precision base changes the memory tradeoff. [Basalt](https://github.com/jesdga95/basalt/blob/main/docs/running.md)
reports expert placement and recent use separately from prompt caching.
The replay tests related policies independently on the existing hVQ file.
