# N1X 1214 hVQ coding session

Windows ARM64, RTX Spark N1X, driver 621.47, CUDA 13.5, 2026-12-16.
Use the [1214 hVQ files and server](n1x-1214-hvq.md#asynchronous-engram-reads)
from `55d3b3e4`. One server, 2 GiB free RAM guard. The [benchmark](../../../native/windows/hvq_session.py)
drives the OpenCode read, edit and bash tool protocol through the
OpenAI-compatible endpoint. It measures HTTP turns, excluding CLI startup
and real filesystem or shell work. The model generates every tool call.
The client verifies the edit in memory, rejects it once, accepts a retry
and returns a fixed test result. No generated command runs.

```powershell
.\ds4-n1x.ps1 start -Profile ds41f-1214-hVQ
try {
    $s = .\ds4-n1x.ps1 status -Profile ds41f-1214-hVQ
    .\native\windows\hvq-check.ps1 -Action session -Endpoint http://127.0.0.1:8081 -ModelId $s.ModelId
} finally {
    .\ds4-n1x.ps1 stop -Profile ds41f-1214-hVQ
}
```

## Baseline

Default scheduling, synchronous decode, greedy, reasoning off. Fresh
server, OS caches retained. First run saw HTTP 500 on retry after a
valid first edit. A later reproduction logged a memory admission failure,
5,093 MiB available for a 2 × 2,675 MiB check. The second run reached readiness
in 20.87 s, used at least 3.11 GiB of free RAM as headroom, passed the
patch and command checks, and returned the expected run ID `85371`.

| Turn | Prompt | Cached | Output | First token ms | Wall s | Decode tok/s |
|---|---:|---:|---:|---:|---:|---:|
| Read | 474 | 0 | 42 | 3214 | 4.237 | 41.4 |
| Edit | 17141 | 517 | 86 | 15084 | 16.973 | 45.5 |
| Retry | 17252 | 17228 | 86 | 898 | 2.752 | 46.4 |
| Test | 17353 | 17339 | 39 | 636 | 1.893 | 30.6 |
| Summary | 17414 | 17393 | 2 | 795 | 1.245 | 2.3 |

## Engram readers

Windows ARM64 release over `55d3b3e4`, SHA-256
`8a9253f6b2f7767d09a3eb0739b298626d249d0ffb9a0d6f7b331e693b758281`.
Use the launch above with `DS41_N1X_IO_TRACE=1`. Run `-Action readers`
with `-Topic 'sliding window maximum'` for A and
`-Topic 'stable binary insertion sort'` for B. Each process serves a
warmup, 8,291-token retrieval and resend, then two passes of code,
arithmetic and prose (128, 27 and 128 tokens). Temperature zero,
automatic DSpark, direct weights, parallel prefill and OS caches retained.
Each row uses a fresh process. Set `DS41_N1X_ASYNC=0` for serial and
`1` otherwise. Set `DS41_N1X_READERS=4` for pool and cache, 1 elsewhere.
Only cache sets `DS41_N1X_CACHE_MIB=4` per shard.

| Order | Ready s | Retrieval s | Prefill tok/s | Resend s | Pass 1/2 s | L1/14 ms | Disk 1/2 MiB | Peak GPU MiB | Min free GiB | SM MHz |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Serial A | 20.89 | 12.68 | 682 | .65 | 15.62 / 9.85 | 3454 / 2279 | 159 / 254 | 98195 | 3.58 | 2262 |
| Single A | 21.39 | 7.63 | 1155 | .67 | 8.81 / 8.52 | 441 / 294 | 24 / .4 | 98190 | 3.66 | 2307 |
| Pool A | 20.89 | 6.66 | 1319 | .65 | 8.60 / 8.67 | 238 / 183 | 3.8 / 1 | 98205 | 3.68 | 2262 |
| Cache A | 21.38 | 6.84 | 1294 | .66 | 8.57 / 8.63 | 172 / 128 | 1.6 / .9 | 98202 | 3.67 | 2272 |
| Cache B | 21.89 | 6.83 | 1300 | .66 | 9.61 / 9.11 | 724 / 437 | 62.9 / 8.3 | 98197 | 3.67 | 2246 |
| Pool B | 21.36 | 6.69 | 1316 | .62 | 9.10 / 9.09 | 273 / 213 | .4 / 1.4 | 98201 | 3.90 | 2272 |
| Single B | 21.35 | 6.87 | 1282 | .63 | 9.26 / 9.20 | 276 / 188 | 5.4 / 2.4 | 98192 | 3.65 | 2239 |
| Serial B | 21.38 | 7.20 | 1216 | .62 | 9.17 / 9.39 | 156 / 144 | .016 / .047 | 98181 | 3.73 | 2255 |

L1/14 sums serial read time or time waiting on the worker for blocks
up to six positions over the whole run. Disk measures system-wide read
bytes during each pass. GPU samples every 500 ms, median SM clock above
75% utilization. Uncontrolled cache warmth especially affects serial A.
On repeat B, code ran at 37.5–38.6 tok/s, math at 36.9–38.1 and prose
at 30.9–32.3. No batch fallback. Both retrievals returned `72519`
and the resend reused the full prompt. All corresponding outputs matched
within each order. Math included the calculation ending in 41 despite
the integer-only instruction. The code and guide were truncated samples.

The [row cache](../../../crates/ds4-core/src/engram/windows.rs) served
36.1% of 34,848 lookups in A and 32.3% of 36,288 in B. Those hits skip
both the weight and scale read. The baseline has no application row cache.
Its Windows file cache hit rate is unknown. The two shards together use
at most 8 MiB of tags and data here, plus worker and batch storage.
The cap is 32 MiB per shard and eight workers per shard. Keep both
options off by default. The release tests matched independently computed
rows after a rejected draft in all three configurations. They also cover
collisions, duplicate IDs, changing layouts, short reads and teardown.

## Staged alignment

Set `DS41_N1X_STREAM_VQ=1` before launching the rebuilt Windows server.
The launcher then clears `DS4_CUDA_NO_VQ_ALIGN`. Keep the four 64 MiB
pinned staging buffers plus one page each for unbuffered reads. The
[staging walk](../../../cuda/ds41_vq_stream.h) splits host-to-device
copies at each payload boundary, zeroes alignment padding and replaces
the device slot table after the upload stream completes. It keeps the
original file unchanged and avoids a multi-GiB temporary layer image.
The device allocation includes the extra padding. Units that fail the
existing layout checks still use the flat pipeline.

On a separate diagnostic run with `DS41_N1X_VERIFY_VQ=1`, all 42 staged
blobs passed device table readback, every 32-byte payload header matched
the source and every bitstream started on a 128-byte boundary. There
were 39 × 1,152 target and 3 × 384 draft payloads, with 4,054,704 bytes
of total padding. The process became ready in 37.24 s, answered in 47.34 s
from process creation, and retained at least 3.57 GiB of physical RAM.
Header readback synchronizes frequently. Leave it off for timing.
The [host test](../../../tests/test_ds41_vq_stream.cpp) checks every
destination byte for 2,472 different chunk sizes, including splits on
boundaries, and tests copy failures and overlapping destinations.
`python3 tests/vq_source_release_gate.py` passed on an ext4 WSL checkout
with the nine existing Linux page-release cases.

## Precision comparison

Windows ARM64 release over `55d3b3e4`, SHA-256
`2aaa730d1d94824562de62b64bbc10b4e340a3caae41eaf1e51a8971859cec5f`.
Use the same 1214 model, `DS41_N1X_STREAM_VQ=1`, `DS41_N1X_VQ_TRACE=1`,
`DS41_N1X_SHARE_SCRATCH=1` and `-MtpMode off`. Use a unique absolute
`DS41_GEN_LOGITS` path per server. Run the checks on an idle localhost server.

```powershell
python native/windows/hvq_session.py --action precision --endpoint http://127.0.0.1:8081 --model DeepSeek-V4.1-Flash-1214-hVQ --dump $env:DS41_GEN_LOGITS
python native/windows/hvq_logits.py target/ref.550.f32 target/candidate.550.f32
python native/windows/hvq_logits.py target/ref.1100.f32 target/candidate.1100.f32
```

Vary `DS4_DS41_VQ_FP8` between 0 and 1 on 1,024-row chunks, and
set `DS41_N1X_CHUNK=512` for the BF16 control. The 2,048-row trial
was refused at 5,284 MiB available versus 5,332 required. The smaller
cap applies to admission, state and pinned feed together. Use
`DS41_N1X_CHUNK=1024` explicitly for the other two runs. Reverse the
server order and add `--reverse` for the second pass. The logits check
requires NumPy and compares only rows with the same preceding tokens.

All 40 layers reported DQVL v3 without gain overrides. The FP8 path
accepted the 8,192-word 13-bit books in layers 0–1 and 3–13, and
the 4,096-word 12-bit books in layers 14–39. It checks every populated
slot for one shared book and width per layer. Layer 2 failed the device
alignment check and used the BF16 tile kernel. Preserve that fallback.

Pairs below are 8,303 / 16,653 prompt tokens. Pass B sends the longer
prompt first. Each fresh process answers a short sum before the ledgers.
First answer includes startup. Times in seconds, decode and prefill in
tokens/s, SM clock in MHz. Timing includes the diagnostic logits transfer.

| Order | Ready / first answer | Wall | First token | Prefill | Decode | Resend | Peak GPU MiB | Min GiB | SM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 A | 21.87 / 24.53 | 8.10 / 13.97 | 7.34 / 13.16 | 1133 / 1268 | 24.0 / 22.6 | .89 / .90 | 98219 | 3.87 | 2288 |
| FP8 A | 21.84 / 24.29 | 6.50 / 11.97 | 5.75 / 11.19 | 1448 / 1491 | 24.1 / 23.8 | .92 / .91 | 98224 | 3.82 | 2151 |
| BF16 512 A | 21.88 / 24.34 | 8.22 / 15.55 | 7.53 / 14.83 | 1104 / 1125 | 26.3 / 25.7 | .80 / .82 | 98214 | 4.53 | 2031 |
| BF16 512 B | 22.63 / 25.09 | 8.30 / 15.58 | 7.54 / 14.82 | 1103 / 1125 | 23.8 / 24.5 | .82 / .86 | 98214 | 4.63 | 2262 |
| FP8 B | 27.14 / 29.49 | 6.66 / 12.22 | 5.90 / 11.40 | 1409 / 1463 | 24.2 / 22.6 | .92 / .96 | 98215 | 4.25 | 2249 |
| BF16 B | 21.84 / 24.14 | 7.72 / 14.26 | 6.96 / 13.46 | 1195 / 1239 | 24.0 / 22.6 | .90 / .97 | 98212 | 4.25 | 2275 |

All 24 ledger replies matched the ten pairs, all 12 resends reused
the complete prompt, and corresponding A/B dumps matched byte for byte.
All 40 positions, including two stops, had the same top token across
methods. Compare to BF16 1,024 on those shared prefixes. NLL uses the
reference greedy token and reports candidate minus reference.

| Candidate | Mean KL 8K / 16K | Max KL 8K / 16K | Mean NLL change 8K / 16K |
|---|---:|---:|---:|
| BF16 512 | 1.12e-6 / 3.29e-6 | 1.11e-5 / 2.40e-5 | -2.15e-6 / -6.78e-8 |
| FP8 1,024 | 1.25e-6 / 8.76e-6 | 8.97e-6 / 1.33e-4 | -3.38e-6 / +1.90e-5 |

FP8 improved both first-token times in both orders. At 16K its mean
KL was 2.7 times the local control and the largest change was 5.6 times
the control. This is a narrow copy task. Keep both alignment and FP8
opt-in, particularly for sampled code and tools.

## Edited ledger

Run `-Action prefix` on fresh servers with scratch sharing on, flat
weights, automatic verification and live reuse. Enable
`DS41_N1X_PREFIX=1` for one additional volatile text checkpoint.
It saves a chunk boundary with at least one chunk left, including
the compressor's pending rows. Exact and turn hits retain priority.
The partial checkpoint requires a matching key and at least one new
attention window. Changing an earlier token misses. Disabling KV reuse
also disables this path. This does not extend the disk format.

| Order | Chunk | Cached on edit | Edit first token ms | Edit s | Follow-up s | Peak GPU MiB | Min free GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Off A | 2048 | 0 | 6846 | 7.223 | 1.007 | 98207 | 3.61 |
| On A | 2048 | 6144 | 2312 | 2.688 | .952 | 98200 | 3.72 |
| On B | 1024 | 7168 | 1542 | 1.875 | .885 | 98203 | 4.50 |
| Off B | 1024 | 0 | 7494 | 7.797 | .772 | 98214 | 4.49 |

Both 8,284-token questions returned the correct number, first `72519`,
then `36942`. Every follow-up reused 8,287 of 8,299 tokens and returned
`36942`. Pair B uses a diagnostic build calling `v41_kvreuse_export`
for the prompt slot immediately after saving each 8,284-token prompt.
The second export replaces the first. The Windows server rejects the
Unix file identity required by the disk store. The diagnostic directly
exercises the native payload writer, independent of disk lookup.

The 26,389,584-byte exports differed only in 33,053 padding bytes.
Zeroing offsets 68–71 of every 72-byte index row in the four source
layers gave identical SHA-256
`da330cfb52a6e34601a4d7adb0a200da46272dd591f30418f707712aff059578`.
This compares counters, raw windows, packed keys and scales, draft state,
logits and signatures. The [CPU gate](../../../tests/test_ds41_kv_import.c)
also checks unfinished groups, window length, a mismatched token and
invalidation. After the pack kernel started initializing the padding,
a fresh off/on pair at 1,024 rows produced that same SHA-256 on both
raw exports, without masking any bytes. The edit reused 7,168 tokens,
answered in 1.87 s and the follow-up reused 8,287 tokens.
The [generation gate](../../../tests/ds41_generate_boundary_gate.py)
passed 37 cases with prefix reuse enabled. The
[lifetime gate](../../../tests/test_ds41_model_lifetime.py) also
verified that model close releases the partial checkpoint before
GPU teardown and clears the saved host key.

## Startup

Same release as the precision comparison. Use flat direct weights,
`DS41_N1X_CHUNK=1024`, scratch sharing, automatic DSpark and the
vision sidecar. Send only the first arithmetic request of the readers
fixture. The answer was `4` all four times. The Windows-only
`DS41_N1X_OVERLAP=1` worker reads the sidecar metadata and hashes its
contents while the native engine opens. Join before resolving the route.
An unavailable worker falls back to the serial read. Both paths load
the same model and compute the same image identity.

| Order | Weights done s | Route s | Ready s | First token after request s | First answer from launch s | Peak GPU MiB | Min GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Serial A | 19.640 | 20.685 | 20.891 | 2.221 | 23.257 | 98182 | 6.09 |
| Overlap A | 22.546 | 22.547 | 22.595 | 2.166 | 24.897 | 98210 | 6.00 |
| Overlap B | 19.842 | 19.842 | 20.356 | 2.170 | 22.796 | 98186 | 6.00 |
| Serial B | 19.637 | 20.731 | 20.854 | 2.141 | 23.126 | 98206 | 6.09 |

Readiness polls every 250 ms after each connection attempt. Engine
logs show 82 of 87 units funded at boot, 97.51 GiB populated, 97.59 GiB
device and 0.00 GiB pinned model weights. The separate four pinned
upload buffers total 256 MiB plus alignment. Deferred materialization
ran during the first request in every arm. The worker removed the
1.05–1.09 s gap before route selection, but in A the main transfer
finished 2.91 s later. Keep this opt-in.

## Verification width

Same binary as the precision comparison. Use flat weights, serial
Engram with `DS41_N1X_IO_TRACE=1`, shared scratch, 1,024-row chunks
and `--emit-trace`. Run `-Action tune` with the A and B topics from
the readers test. Each new process serves the five tools/session turns
then both mixed passes. Use automatic scheduling, `-DSparkVerify 3`,
`-DSparkVerify 5`, `-MtpMode off` or automatic with `--no-graph` (eager).
In the table the two edit columns refer to the first 17,141-token edit.
The last three rates are for the second code, arithmetic and prose pass.

| Order | Ready s | Five turns s | Edit first token ms | Edit tok/s prefill | Mixed 1 / 2 s | Decode tok/s | GPU MiB | Free GiB | SM MHz |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Auto A | 20.85 | 29.31 | 16780 | 1023 | 16.91 / 9.59 | 42.8 / 35.4 / 27.1 | 98217 | 4.28 | 2190 |
| Three A | 20.87 | 26.50 | 15304 | 1122 | 10.79 / 9.00 | 48.4 / 36.7 / 28.2 | 98225 | 4.36 | 2203 |
| Five A | 20.88 | 27.76 | 15196 | 1130 | 12.82 / 10.62 | 42.5 / 32.3 / 22.5 | 98218 | 4.32 | 2171 |
| Off A | 20.84 | 35.35 | 17605 | 975 | 14.85 / 10.01 | 31.9 / 30.3 / 32.0 | 98228 | 4.55 | 2330 |
| Eager A | 20.85 | 26.90 | 15290 | 1123 | 11.30 / 10.72 | 37.4 / 27.0 / 24.8 | 98220 | 4.80 | 2197 |
| Eager B | 20.86 | 26.27 | 15015 | 1143 | 13.54 / 11.74 | 29.3 / 28.3 / 24.0 | 98210 | 4.76 | 2236 |
| Off B | 20.85 | 30.92 | 15895 | 1080 | 14.15 / 9.94 | 32.0 / 30.7 / 32.2 | 98211 | 4.82 | 2301 |
| Five B | 20.86 | 26.87 | 15951 | 1076 | 15.82 / 11.69 | 32.3 / 32.1 / 22.0 | 98206 | 4.79 | 2164 |
| Three B | 20.85 | 26.77 | 15367 | 1117 | 10.21 / 9.86 | 37.4 / 37.4 / 27.7 | 98223 | 4.77 | 2158 |
| Auto B | 20.84 | 26.88 | 15604 | 1100 | 9.86 / 9.77 | 36.8 / 36.4 / 29.1 | 98210 | 4.73 | 2210 |

Each cell below gives accepted/offered and approximate verification
milliseconds per offered token. Sum the per-request mean verify time
times verified rounds. Exclude skipped rounds, draft cost and prefill.
Graph verify includes snapshot and readback while direct verify times
the forward pass. The wall times above include the whole request.

| Order | Tools | Code | Arithmetic | Guide |
|---|---:|---:|---:|---:|
| Auto A | 209/216 25.4 | 191/222 31.2 | 40/54 30.3 | 64/114 42.8 |
| Three A | 194/198 23.7 | 184/210 22.1 | 38/54 23.6 | 140/360 25.7 |
| Five A | 214/225 19.9 | 198/300 19.5 | 40/80 18.7 | 148/570 20.3 |
| Five B | 214/225 20.0 | 178/400 21.1 | 40/80 19.9 | 148/570 22.4 |
| Three B | 194/198 24.0 | 166/270 22.6 | 38/54 21.9 | 140/360 21.9 |
| Auto B | 210/218 21.5 | 166/258 24.1 | 40/54 23.0 | 112/183 34.4 |

The emitted IDs matched across all five modes within each order, across
the two mixed passes and for all ten tool sessions. The model retried
the correct edit, requested `pytest -q` and returned `85371`. The math
prompt tests short calculation with reasoning disabled. The code and
guide stop at the length cap. Three worked well for tools and code.
With drafting off, the repeat guide was faster in both orders. Five
verified each proposal cheaply but accepted only 26% on the guide.

### Confidence thresholds

For the next comparisons use the rebuilt binary with padding initialized
and per-round traces, SHA-256
`a09b132333481d07d488908ee17f7edbf584e266154abe822da3076c00641d77`.
The width-five A run gave mean accepted lengths of 0.88, 1.50,
2.67, 2.43 and 4.44 in five equal intervals of fourth-token
confidence, from low to high. Try widths 1, 3 and 5 with cutoffs
at 0.4 and 0.8. Enable with `DS41_N1X_VERIFY_BINS=1` for automatic
greedy decoding with the five-token draft. Fixed widths and sampling
keep their existing policies. A informed the thresholds. B changes
the code question while retaining the tool, math and guide tasks.

| Order | Ready s | Tool s | Edit first token ms | Prefill tok/s | Mixed 1 / 2 s | Repeat decode tok/s | GPU MiB | Free GiB | SM MHz |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Auto A | 20.90 | 27.33 | 15250 | 1126 | 8.90 / 9.56 | 36.8 / 36.0 / 30.5 | 98214 | 4.84 | 2210 |
| Thresholds A | 21.36 | 29.17 | 16823 | 1020 | 12.45 / 8.86 | 47.2 / 35.4 / 29.8 | 98210 | 4.69 | 2268 |
| Thresholds B | 20.88 | 25.73 | 15083 | 1138 | 11.99 / 9.54 | 37.5 / 35.6 / 29.9 | 98213 | 5.68 | 2184 |
| Auto B | 20.83 | 26.26 | 15040 | 1141 | 10.25 / 9.74 | 35.6 / 36.2 / 30.1 | 98205 | 5.67 | 2210 |

Thresholds accepted 214/223 tool proposals in both orders versus
210/218 for auto. For code the counts were 198/222 and 158/220
versus 190/244 and 155/223. Both accepted 40 math tokens, from
60 versus 54. All 824 emitted IDs per run matched within each pair.
Verify captures fell from 34 to 20 in both orders. The repeat mixed
passes improved, both first passes regressed and the tool results
split. Keep automatic scheduling as the default.

## Graph dispatch

For fixed widths, the host gap spans draft completion through return
from the verification graph launch. Mean milliseconds weighted by graph
rounds, including the initial capture in checks. Captures count all
eleven requests. Each request starts with new graph instances.

| Width / order | Gap | Engram prep | Checks | Launch | Verify captures / ms | Draft captures / ms |
|---|---:|---:|---:|---:|---:|---:|
| 3 A | 8.36 | 7.85 | .27 | .25 | 10 / 70 | 16 / 19 |
| 5 A | 12.12 | 11.47 | .31 | .34 | 10 / 67 | 18 / 20 |
| 5 B | 19.99 | 19.31 | .31 | .37 | 10 / 77 | 24 / 26 |
| 3 B | 3.53 | 3.06 | .24 | .22 | 10 / 67 | 20 / 21 |

Most of the host gap was spent preparing Engram rows. Automatic
verification used more shapes and took 33 / 32 captures costing
274 / 247 ms in A / B. Eager used zero captures. It finished the
tool turns faster than automatic replay but lost both repeated mixed
passes. Neither result supports changing the graph default.

In the two Auto runs from the thresholds test, collect `[graph-cost]`
by batch size minus one. Measure median replay times in microseconds
after removing initial captures. Checks include graph validity tests.
The final column uses `[dspark-cost]` over all verified rounds including
direct warmups, in milliseconds per offered token.

| Width | Launches | First captures | Engram µs | Checks µs | Launch µs | Verify ms A / B |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 37 | 5 | 600 | 0 | 24 | — |
| 1 | 216 | 20 | 1034 | 0 | 24 | 45.61 / 45.08 |
| 2 | 81 | 8 | 1576 | 0 | 27 | 29.10 / 30.42 |
| 3 | 38 | 8 | 1958 | 0 | 31 | 24.99 / 23.24 |
| 4 | 26 | 7 | 2567 | 0 | 33 | 22.56 / 23.19 |
| 5 | 113 | 20 | 2500 | 1 | 36 | 19.84 / 19.90 |

Run `-Action boundary` on four fresh servers in the following order.
The 16,308-token prompt forces the 192-token reply across 16,384.
All four emitted ID sequences matched. The UTF-8 reply SHA-256 was
`063e3fd9eae4bc737749d68e7258f5720d405edbbb319c50c3290d5bd59d42c5`.

| Mode | Wall s | First token ms | Prefill tok/s | Decode tok/s | GPU MiB | Free GiB | SM MHz |
|---|---:|---:|---:|---:|---:|---:|---:|
| Three graph | 24.98 | 16947 | 964 | 23.8 | 98196 | 4.72 | 2281 |
| Three eager | 23.28 | 16095 | 1015 | 26.6 | 98199 | 5.42 | 2321 |
| Auto eager | 22.73 | 16006 | 1020 | 28.5 | 98216 | 5.53 | 2353 |
| Auto graph | 21.70 | 15914 | 1026 | 33.2 | 98219 | 5.40 | 2321 |

Three had one new target graph, 69 replays and one bucket recapture
at 16,384 (7.22 ms checks). Auto had six new, 74 replays and five
bucket recaptures (27.64 ms checks). The two-row batch at 16,383
straddled the boundary, so the conservative last-row check triggered
again at 16,384. The other recaptures occurred at 16,386, 16,395 and
16,465. No scratch invalidations were observed. Keep the existing
position limits until all captured kernels are verified for a wider range.

## Scratch memory

Use the automatic arm above and vary `DS41_N1X_SHARE_SCRATCH`. Reuse
the Auto B run, then reverse order with fresh servers for topic A.
For wide prefill, the Engram WKV dequantization, projection input
and expert reduction use the main stream at disjoint times. With
sharing on, they use a single growable allocation. Small decode
operands, the second projection input, side streams and FP8 expert
output remain independent. The normal scratch generation still
invalidates stale graphs after a move.

Sum the largest logged `grow` size per scratch buffer at each phase,
counting aliases once. These are approximate retained capacities in
MiB, excluding weights, KV, graph allocations and transient growth.
The first emitted token separates prefill from decode.

| Phase | Separate | Shared | Saved |
|---|---:|---:|---:|
| Read prefill, 474 tokens | 515.5 | 390.4 | 125.1 |
| Read decode | 565.0 | 439.9 | 125.1 |
| Edit prefill, 17,141 tokens | 768.7 | 544.7 | 224.0 |
| Edit decode through final summary | 768.7 | 544.7 | 224.0 |

At the edit, three capacities of 300, 64 and 160 MiB fit in 300 MiB.
The scripted turns and emitted token IDs matched in both comparisons.

| Order | Ready s | Tool s | Edit first token ms | Edit prefill tok/s | Mixed 1 / 2 s | GPU MiB | Free GiB | SM MHz |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Shared B | 20.84 | 26.88 | 15604 | 1100 | 9.86 / 9.77 | 98210 | 4.73 | 2210 |
| Separate B | 20.86 | 26.68 | 15660 | 1096 | 9.80 / 9.71 | 98207 | 4.54 | 2216 |
| Separate A | 21.34 | 25.96 | 15164 | 1132 | 10.68 / 9.17 | 98196 | 4.59 | 2203 |
| Shared A | 20.85 | 27.79 | 16412 | 1046 | 9.03 / 8.88 | 98212 | 4.94 | 2190 |

Minimum free RAM rose by 0.19 and 0.35 GiB. Device-wide sampled
peaks did not fall. Both tool sessions were slower with sharing on.
Use the switch for headroom when needed.

## Release check

The installed release matched the thresholds test binary. With
`DS41_N1X_CHUNK=1024`, flat weights, automatic scheduling, serial reads
and all experimental switches off, `-Action tune` passed all eleven
requests. Readiness took 23.16 s. The first read took 15.77 s,
including 14.33 s to the first token. The next edit reached
17,141 tokens and took 20.94 s. The retry reused 17,228 tokens
and finished in 2.80 s. Minimum free RAM was 4.88 GiB.
Repeated code, math and prose ran at 42.2, 33.6 and 29.7 tokens/s.
This check followed another model's workload and had no paired
control. Treat it as a functional check.
