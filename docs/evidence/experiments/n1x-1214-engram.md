# Overlap STC2 Engram lookup with prefill

2026-12-16 · `cb7daf6b` plus this change · Windows ARM64 RTX Spark N1X,
CUDA 13.5, driver 621.47 · OhRats DeepSeek V4.1 Flash 1214 STC2 2.19.

## What changed

An 8,192-token tool result spent 51.21 of 158.50 seconds gathering
mapped Engram rows on the model thread. Unlike expert routes, the
lookup addresses depend only on token IDs and three preceding IDs.
[Model::target](../../../native/windows/stc/model.rs) starts at layers
0 and 13. [EngramAhead](../../../native/windows/stc/engram.rs) gathers
for layers 1 and 14, respectively. Join in tile order, then project
and mix on the owner as before. The worker queue refills after each
tile. Four 1,024-row FP32 tiles of width 6,144 occupy at most 96 MiB
of host memory, including the tile in use. No new CUDA buffers.
If the host cannot spawn a worker, gather missing tiles inline.

Enable by default for STC2 passes of at least 1,024 new tokens. Keep
short appends, verification, decode and STC 1.5 synchronous. Set
`DS4_STC_ENGRAM_AHEAD=0` before launch to disable.

## Measurement

Run the ignored [perf::engram_session](../../../native/windows/stc/perf.rs)
release test once per process. Set `STC_ROOT` to the checkpoint parent,
`STC_MANIFEST_SEED` to the seed below, `DS4_STC_PROFILE=1`,
`DS4_STC_PREFIX_SWEEP=2`, `DS4_STC_FFN_BATCH=0` and
`DS4_STC_ENGRAM_AHEAD` to 0 (inline) or 1 (ahead). The test uses
48 GiB of slots, three draft tokens, greedy direct answers, a tool
response containing checksums and Rust code, a resend and a 128-token
guide. Exclude load. Keep OS caches. Request 1,800 MHz during each run,
restore automatic clocks afterward. Exclude interrupted runs.

### Previously unseen manifests

Different seeds exercise new n-grams without clearing OS pages. Code
and some n-grams can remain warm. The prompts differ, so use these
pairs for timing and the repeated seeds below for output comparisons.

| Order | Seed | Prefill s | Tok/s | Lookup wait s | Worker sum s | Low GPU samples | Misses | Read s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Inline | oak | 133.82 | 61.22 | 27.43 | 0 | 20/133 | 12,930 | 19.21 |
| Ahead | elm | 111.29 | 73.61 | <0.001 | 29.12 | 1/111 | 12,907 | 19.66 |
| Ahead | pine2 | 114.79 | 71.37 | 5.32 | 70.73 | 7/114 | 12,924 | 19.16 |
| Inline | birch | 141.59 | 57.86 | 32.44 | 0 | 32/141 | 12,925 | 19.13 |

Mean prefill fell from 137.71 to 113.04 s (17.9%). Both orders saved
time, 22.53 and 26.80 s. Worker seconds sum concurrent jobs including
page waits. Lookup wait measures exposed time on the model thread.
These timers do not isolate physical SSD reads. Expert read time was
similar. Low samples are seconds below 10% GPU use during prefill,
sampled at about 1 Hz. Busy median was 1,794 MHz in each phase except
elm decode (1,742 MHz). Elm dipped to 1,241 MHz during busy prefill.
The second pair stayed at 1,787–1,794 MHz in busy prefill. All four
runs kept at least 14.86 GiB free on the host. Peak sampled GPU use
was 88,393 MiB.

| Seed | First wall s | Resend s | Follow-up s | Guide decode s | DSpark accepted |
| --- | ---: | ---: | ---: | ---: | ---: |
| oak | 134.795 | 0.698 | 25.916 | 22.949 | 85/123 |
| elm | 112.295 | 0.726 | 32.378 | 29.304 | 77/150 |
| pine2 | 115.820 | 0.739 | 31.873 | 28.778 | 79/141 |
| birch | 142.572 | 0.721 | 27.469 | 24.466 | 84/126 |

The two ahead prompts had lower draft acceptance and slower guide
decode. Check identical prompts before attributing this to scheduling.

### Identical prompts

| Seed | Order | Prefill s | Lookup wait s | Guide decode s | DSpark accepted |
| --- | --- | ---: | ---: | ---: | ---: |
| fir | Inline | 158.50 | 51.21 | 23.714 | 85/123 |
| fir | Ahead | 104.58 | <0.001 | 22.903 | 85/123 |
| ash | Ahead | 106.50 | <0.001 | 26.598 | 81/137 |
| ash | Inline | 106.96 | 1.75 | 25.573 | 81/137 |

Second visits benefit from warm pages. The first fir run also had a
234 MHz busy sample. Do not use the fir difference as the expected
speedup. Decode changed direction with order. Both pairs matched every
logged logit hash (47 and 51), reply and cache count. All eight runs
retrieved `72519` twice and reused 8,191 and 8,194 tokens. The ignored
`perf::engram_tiles` test compares decoded rows exactly at layers 1
and 14, with starts 0 and 4,097, queue refill and a 71-token final tile.

## Release HTTP check

Run the release server on the same checkpoint, with 262,144 context,
48 GiB of slots, three proposals and profiling. Leave the scheduling
controls unset. Send the tool conversation from `tool_turns` with 400
SHA-256 manifest entries using seed `spruce`, no Rust source or splice.
Use greedy direct answers. Resend and ask for the same number again.

The 18,074-token request returned `72519` three times. Wall times were
239.10, 0.68 and 2.58 s. Reuse counts were 0, 18,073 and 18,076.
Prefill took 238.25 s (75.86 tok/s), with 10,453 expert misses and
16.10 s in direct reads. Busy median was 1,794 MHz, host headroom
reached 11.92 GiB and peak GPU use was 88,113 MiB.

The first nine individual tiles spent 52.78 of 135.94 s waiting for
Engram. The joined 8,858-token remainder spent 1.56 of 102.31 s.
Timing includes different layer work and cache states. This is a
functional check. A future test could prepare the next tile across
pass boundaries without increasing the four-tile budget.

## Across single-tile passes

The previous HTTP check exposed a second gap. One compression tile
gives a layer only one preceding layer's work to hide mapped reads.
In [generate](../../../native/windows/stc/generate.rs), start both
Engram layers for this tile and the next guaranteed compression tile.
[Prefix::engram_end](../../../native/windows/stc/model.rs) checks the
actual schedule. Each queue holds up to two tiles. Refill before the
next pass, drain before any wider or full pass, and discard on return.
Prompt IDs are known. GPU execution, FP32 order and cache state are
unchanged. The four-tile host bound and CUDA buffers are unchanged.

Repeat the test above with `STC_MANIFEST_ROWS` set to the prompt length.
Leave ahead enabled. Set `DS4_STC_ENGRAM_PIPELINE=0` for the earlier
one-layer lead and 1 for cross-pass scheduling. The 8,520-token shape
leaves a split tail, while 16,384 joins the remaining nine tiles after
seven individual passes. Fresh manifests in opposite orders avoid an
exact page-cache replay. Different manifests can change routing and
draft acceptance. Neither comparison is a same-input speed test.

| Rows | Seed | Across passes | Prefill s | Tok/s | Wait s | Worker sum s | Low GPU samples | Misses | Read s |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8,520 | olive | On | 134.63 | 63.28 | 1.81 | 26.46 | 3 | 24,979 | 36.40 |
| 8,520 | palm | Off | 150.31 | 56.68 | 18.12 | 24.24 | 19 | 25,048 | 36.53 |
| 16,384 | alder | Off | 221.61 | 73.93 | 30.88 | 63.48 | 31 | 16,379 | 24.69 |
| 16,384 | willow | On | 192.74 | 85.01 | 1.27 | 44.42 | 2 | 16,297 | 24.49 |

| Seed | First wall s | Resend s | Follow-up s | Guide decode s | DSpark | Host minimum GiB | GPU peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| olive | 135.601 | 0.690 | 31.220 | 28.271 | 76/153 | 15.59 | 88,133 |
| palm | 151.292 | 0.692 | 31.174 | 28.218 | 75/151 | 15.47 | 88,123 |
| alder | 222.610 | 0.704 | 30.233 | 27.229 | 81/135 | 12.88 | 88,117 |
| willow | 193.727 | 0.723 | 28.487 | 25.540 | 81/135 | 12.97 | 88,114 |

Prefill fell 10.4% and 13.0%. The 16K change saved 29.27 s in the
first seven tiles and cost 0.40 s in the remainder. Direct read
times changed by at most 0.20 s. Busy medians were 1,794 MHz in
prefill and decode. Across both controls, all 50 low-utilization
samples coincided with at least one Windows Memory Page Reads/sec
sample above 100 during the preceding 1.1 s. Both new runs together
had five such idle samples. System-wide counters sampled every
250 ms cannot attribute a page read to a process or file.

All four runs retrieved `72519` twice, reused prompt length minus one
on resend and length plus two on continuation. Guide decode did not
show a consistent gain. `perf::engram_pipeline` verifies exact row
values at both layers for nine passes after 4,097 cached tokens and
checks the empty queues before joining. `checks::engram_window`
checks the budget and schedule for all prefix modes. Enable the
pipeline for STC2 when ahead and prompt skipping are both active.

## Cleanup parity

Repeat the 8,520-token olive run after consolidating the queues from
`df911bd4`. The same release test, weights and schedule on N1X matched
all 56 logit hashes, three replies, reuse counts, expert misses and
draft acceptance. Prefill took 131.07 s and guide decode took 26.54 s.
Busy medians were 1,794 MHz. Mapped rows were warmer, with 2.26 s of
worker time versus 26.46 s originally. Use this as a correctness check.
