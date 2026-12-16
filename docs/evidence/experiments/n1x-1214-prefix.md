# Sharing expert reads across the 1214 prefill boundary

2026-12-15, Windows ARM64 RTX Spark N1X, CUDA 13.5.79, driver 621.47.
Base `1e5ede21` with local changes. OhRats STC2 2.19, 48 GiB shared LRU,
262,144 positions, embedded DSpark depth three. No change to weights,
CUDA kernels or precision.

## Workload

Use the [9,177-token Rust request](n1x-1017-vs-1214.md#workload)
on a fresh `ds41f` server for each row. Request 128 tokens, resend
the same prompt for 16, then replace the topic with the reasoning
effort parser topic for 16. All requests use greedy sampling, seed
42 and reasoning off. Exclude load. Leave the OS file cache intact.
Measure client wall time, server prefill and decode, prefill misses
and read time. Sample SM MHz, temperature and GPU memory once per
second. Clock medians exclude utilization of 20% or less.

Layers 0–19 process all 9,177 tokens. Only the last 3,033 need the full
decoder. In the stock run, the first 6,144 rows missed 20,900 experts.
Revisiting the same layers on the tail cost another 5,940 misses.
The same expert can be evicted between tiles even when each layer
fits on its own.

## Separate prefix

First group up to six prefix tiles per layer. Run the normal tail
separately. In the [earlier trial](../../../native/windows/stc/README.md#compressed-prefix-trial)
a fourth tile left a single tile with poor reuse. The new split avoids
single-tile remainders. Use `DS4_STC_PREFIX_SWEEP=1` for this diagnostic.

| Automatic clocks | Prefill s | Misses | Read s | Decode s | Busy MHz prefill / decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| Separate | 120.67 | 19,157 | 28.11 | 27.113 | 1,976 / 1,995 |
| Stock | 128.78 | 32,514 | 47.05 | 30.466 | 1,950 / 1,807 |
| Stock | 127.24 | 32,514 | 46.90 | 31.915 | 2,024 / 1,813 |
| Separate | 119.83 | 19,157 | 28.07 | 38.716 | 2,008 / 1,722 |

Separate prefix reduced prefill time in both orders. Clocks fell below
800 MHz on the final follow-ups. Exclude this set from decode claims.
The first 20 layers still needed 6,499 loads for the tail. On a different
8,192-token code prompt, full prefill misses rose from 17,242 to 18,573.

## Joined prefix and tail

Use `DS4_STC_PREFIX_SWEEP=0` for stock and `2` for joined. The joined
pass moves the tail through layers 0–19 with the prefix. Layer 20
publishes the skipped prefix in order, before processing the tail.
Each tile keeps its own selection. Only the tail produces DSpark taps.
At most six extra 1,024-row tiles add 480 MiB of host hidden states,
plus selections, mix and history. Device scratch stays one tile.

Balanced mode. Request 1,800 MHz on GPU 0 during each timed set and
reset afterward. An earlier attempt stayed near 663 MHz under load
despite driver acknowledgement. Stop and exclude that attempt.

| Schedule | Prefill s | Tok/s | Misses | Read s | Decode s | Tok/s | First wall s | Resend s | Edit s | Busy MHz prefill / decode |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Joined | 138.28 | 66.37 | 12,866 | 20.19 | 31.165 | 4.08 | 169.472 | 3.325 | 4.273 | 1,722 / 1,755 |
| Stock | 141.20 | 64.99 | 32,514 | 47.15 | 31.201 | 4.07 | 172.432 | 3.287 | 4.594 | 1,794 / 1,794 |
| Stock | 148.04 | 61.99 | 32,514 | 47.51 | 30.573 | 4.15 | 178.654 | 3.276 | 4.421 | 1,794 / 1,794 |
| Joined | 128.96 | 71.16 | 12,866 | 19.37 | 30.400 | 4.18 | 159.384 | 3.213 | 4.443 | 1,794 / 1,794 |

Decode counts 127 intervals. Joining reduced mean prefill 7.6%
(144.62 to 133.62 s) and total time across three requests 6.2%
(183.33 to 172.05 s). It cut 19,648 expert loads, about 177 GiB of
requested payload. Direct read time fell 58.2%. Reads overlap compute.
Mean decode changed by 0.10 s, within the observed variation.

Prefill saved 2.92 and 19.08 s. The first joined run had a lower
busy clock, down to 1,306 MHz. The two controls differed by 6.84 s
despite similar clocks and reads. The remaining variation is unresolved.
Peak sampled GPU use was 88,358 MiB stock and 88,344 MiB joined.
Available host memory stayed above 14 GiB in these four runs.

All four runs produced the same text per request, reused 9,176 and
9,168 tokens, and accepted 74/158, 10/15 and 8/18 proposals. The
LRU order can change the FP32 sum of routed outputs. Check the
logits separately before adopting the schedule.

## Numerical check

Run [`perf::prefix_scores`](../../../native/windows/stc/perf.rs)
with the [STC test environment](../../../native/windows/stc/README.md)
on an idle GPU. Set `STC_ROOT` to the checkpoint. Use the release test
build with `--exact --ignored --nocapture --test-threads=1`.

The fixture takes the first and last 4,096 tokens of a Rust code question
assembled from the working tree. The input changed slightly between
builds. Compare each schedule to its own single-tile reference. All
arms clear expert slots and publish 5,120 compressed rows before the
full tail. The width control splits only the prefix into 512-row tiles.
The 25 forced positions use the same continuation at verification width
four. Mapped pages can stay warm. These times do not qualify speed.

| Schedule | Frontier KL | Mean KL | Mean NLL change | Top-1 differences |
| --- | ---: | ---: | ---: | ---: |
| Separate | 4.09e-6 | 2.33e-6 | −0.00127 | 0/25 |
| Separate width control | 2.50e-4 | 4.43e-4 | −0.01416 | 0/25 |
| Joined | 5.84e-8 | 2.11e-7 | −0.00017 | 0/25 |
| Joined width control | 1.13e-5 | 1.02e-5 | −0.00034 | 0/25 |

The joined check lowered full prefill misses from 17,371 to 12,675.
The frontier KL, mean KL and absolute NLL change were below the
corresponding width control. All 25 top tokens matched.

## Dispatch

On STC2, [`Prefix::step`](../../../native/windows/stc/model.rs)
joins five or six remaining compressed tiles when the full tail fits
one sweep. Check eligibility at each step. Other shapes keep single
prefix tiles. Disabled tail sweeping, disabled prompt skipping, STC
1.5 and the layer replay test retain their existing paths.
[`joined_tiles`](../../../native/windows/stc/checks.rs) checks the
split boundary at aligned and offset starts. Live timing evidence
covers the 9,177-token prompt. Longer contexts and unrelated
multi-client traffic remain unmeasured.

## Installed release check

Two fresh runs of the 8,192-token parcel ledger on automatic clocks
retrieved `72519`, repeated it on follow-up and reused 8,191 rows on
resend (0.29 s prefill). Both reused 8,194 rows on continuation and
8,173 on the edited branch. The 128-token branch accepted 76/151
proposals in both runs, taking 29.71 and 27.31 s to decode.

Initial prefill took 121.18 and 95.62 s with 7,673 expert misses both
times. Direct reads took 11.85 and 11.36 s. At one sample per second,
GPU utilization fell below 10% in 29 prefill samples on the first run
and one on the repeat.
Only the repeat had profiling enabled. It recorded 47.97 s in experts,
38.12 s in attention and 0.93 s in Engram lookup. These counters can
overlap. The first run's delay remains unexplained. This check cannot
isolate the effect of OS caching or establish a speedup over the
[earlier 95.07 s ledger run](n1x-1214-battery.md).

## Wide sweep

Same base, N1X, weights and context as above. Run the release test
[`perf::wide_session`](../../../native/windows/stc/perf.rs) with
`STC_ROOT` set, one fresh process per row. Use the same source tree
for all arms. Set `DS4_STC_PREFIX_SWEEP` to 2 (default) or 3 (wide).
Only the final pair sets `DS4_STC_PROFILE=1`. Run from the repo root
on an idle device with the STC test environment set up.

```powershell
$env:DS4_STC_PREFIX_SWEEP = '3'
cargo test --release --locked --manifest-path native/windows/stc/Cargo.toml --target-dir target/stc-build perf::wide_session -- --exact --ignored --nocapture --test-threads=1
```

The template renders a tool response containing a tracking number
and five Rust files. Remove a span in the middle of the code to keep
16,819 prompt tokens. Retrieve the number, resend the same question,
then render a request for a guide to the supplied code. Use greedy
decoding, reasoning off and three draft tokens. Measure the engine
directly. Session time sums generation calls including detokenization,
excluding load and template rendering.

The split is 13,312 compressed rows and 3,507 full rows. Mode 2 passes
13 single prefix tiles, one full tile and the remaining 2,483 rows.
Mode 3 visits layers 0–19 once across all tiles, publishes the same
prefix at layer 20 and continues over the four tail tiles. The pass
requires STC2, prompt skipping, tail sweeping, at least five compressed
tiles and at most 17 total tiles remaining. Earlier tiles still run
individually until the remainder fits. The largest pass holds 1,360 MiB
of host hidden states plus mix, selections and window history. CUDA
scratch and expert capacity are unchanged.

Balanced power, 1,800 MHz requested per run, automatic clocks restored
after each. Keep OS pages between runs. Read seconds cover prefill
expert reads. Decode columns cover the follow-up's 127 intervals.

| Order | Prefill s | Tok/s | Read s | First wall s | Resend s | Follow-up s | Decode s | Tok/s | Session s | Busy MHz prefill / decode |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Wide | 256.01 | 65.70 | 20.68 | 257.037 | 0.791 | 34.398 | 31.100 | 4.08 | 292.226 | 1,787 / 1,794 |
| Default | 249.99 | 67.28 | 65.54 | 251.011 | 0.734 | 31.339 | 28.199 | 4.50 | 283.084 | 1,794 / 1,794 |
| Default | 258.51 | 65.06 | 65.70 | 259.512 | 0.729 | 30.764 | 27.668 | 4.59 | 291.005 | 1,794 / 1,794 |
| Wide | 220.97 | 76.11 | 20.67 | 221.982 | 0.755 | 30.581 | 27.523 | 4.61 | 253.318 | 1,794 / 1,794 |
| Wide, profiled | 217.87 | 77.20 | 20.62 | 218.877 | 0.731 | 30.876 | 27.799 | 4.57 | 250.484 | 1,794 / 1,794 |
| Default, profiled | 247.49 | 67.96 | 65.11 | 248.497 | 0.729 | 30.745 | 27.655 | 4.59 | 279.971 | 1,794 / 1,794 |

All three pairs reduced misses from 44,952 to 13,368 (70.3%), saving
284.64 GiB of requested expert payload per prefill. Device traffic can
differ from requested bytes. The two unprofiled pairs averaged 254.25
versus 238.49 s prefill and 287.04 versus 272.77 s per session. Mean
follow-up decode rose from 27.93 to 29.31 s, dominated by the first
wide run. No repeatable decode benefit. The minimum available host
memory was 13.36 GiB default and 11.78 GiB wide. Peak sampled GPU use
was 88,525 and 88,328 MiB respectively.

The first wide prefill had 30 one-second samples below 10% GPU use,
in two clusters. Subsequent runs had zero or one. The clusters are
consistent with cold mapped lookups at layers 1 and 14, but the first
run lacked per-stage counters. The cause remains unresolved. In the
profiled pair, expert processing fell from 153.75 to 128.80 s, attention
from 73.05 to 69.65 s and Engram lookup from 3.11 to 2.81 s. The
counters overlap. Reads alone saved 44.49 s, wall prefill saved 29.62 s.

### Wide numerical check

All six runs retrieved `72519` twice, reused 16,818 and 16,821 tokens,
and produced the same 128-token guide with 78/144 proposals accepted.
Run `perf::wide_scores` as above to score that guide on the matching
16,839-token follow-up from an empty cache. This isolates the target
with the same four-row verification width as the 8K check. Split
only the 13,312-row compressed prefix into 512-row tiles for the noise
control. Keep the full tail and the forced tokens fixed.

| Schedule | Frontier KL | Mean KL | Mean NLL change | Top-1 differences |
| --- | ---: | ---: | ---: | ---: |
| Wide | 3.29e-6 | 3.08e-5 | −0.000383 | 0/128 |
| Width control | 4.36e-6 | 2.22e-4 | +0.001213 | 0/128 |

An earlier diagnostic forced the 25-token cache explanation from
`prefix_scores` after the tracking-number question. Mean NLL rose
0.00317 with no top-token changes. That continuation answered a
different question. The matched guide check supersedes it. Both KL
measures and the absolute NLL shift on the guide were below the width
control. This result covers one transcript. Keep mode 3 opt-in pending
more cold-page, low-memory and varied-prompt checks.
