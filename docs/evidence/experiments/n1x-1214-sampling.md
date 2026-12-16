# Effort 90 sampling on N1X 1214

2026-12-15, Windows ARM64 RTX Spark N1X, Balanced mode, driver 621.47,
CUDA 13.5. Base `f68286bc` with local 1214 changes. The installed
`ds41f` release ran OhRats STC2 2.19 with 48 GiB of expert slots,
262,144 context, three DSpark proposals and the new batching, mHC and
decoder defaults. Copy drafting and adaptive depth were off.

## Paired requests

Run [sampling.py](../../../tests/stc_1214/sampling.py) against the
localhost server. The output file must be new. Run the summary offline.

```powershell
python tests/stc_1214/sampling.py target/pairs.jsonl
python tests/stc_1214/sampling.py target/pairs.jsonl --summary
python tests/stc_1214/sampling.py target/extended.jsonl --retry-truncated target/pairs.jsonl
python -B tests/stc_1214/test_sampling.py
```

Temperature 1, explicit reasoning effort 90, 384 completion tokens
including reasoning. The cap applies only to this test. Each task
starts with a one-token prime excluded from the scores. Seed 17 runs
top-p 0.95 then 1.0. Seed 42 runs 1.0 then 0.95. Every scored request
starts a fresh conversation with the same prompt for that task.
The weights and expert cache remain resident. Different generated text
can change the next request's cache hits and random draw count.

* Scheduling requires a bare integer. Build ends at minute 7, suites at
  16 and 19, packaging at 21 and deployment at 25.
* Parallel calls require two distinct IDs in a single assistant turn.
  Check function name, JSON schema, types, exact SKU and warehouse
  pairs in either order, and absence of prose. No calls execute.
* Rust reads the local inputs, tool and server modules and traces
  `Effort::parse` followed by `Effort::value`. The expected array is
  `[100,75,90,null,null,"none"]`. The string `"90"` and integer zero
  are rejected. No generated code executes.

## Measurements

Seconds measure request to complete JSON response. Busy SM MHz is the
median of roughly one-second GPU 0 samples above 20% utilization.
Expert misses include the uncached prompt suffix. Reasoning tokens
are included in the completion count.

| Task | Seed | Top-p | Success | Reasoning | Total | Seconds | Busy MHz | Misses | Read s |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| schedule | 17 | 0.95 | yes | 114 | 116 | 25.355 | 1875 | 3103 | 5.465 |
| schedule | 17 | 1.0 | yes | 90 | 92 | 17.870 | 1972 | 794 | 1.603 |
| schedule | 42 | 1.0 | yes | 102 | 104 | 22.921 | 1937 | 1206 | 2.454 |
| schedule | 42 | 0.95 | yes | 97 | 99 | 18.380 | 1924 | 914 | 1.830 |
| parallel | 17 | 0.95 | yes | 63 | 165 | 28.125 | 1752 | 4265 | 7.155 |
| parallel | 17 | 1.0 | yes | 17 | 119 | 14.920 | 2005 | 1033 | 2.000 |
| parallel | 42 | 1.0 | yes | 37 | 139 | 19.588 | 1930 | 1795 | 3.364 |
| parallel | 42 | 0.95 | yes | 34 | 136 | 19.524 | 1918 | 1958 | 3.612 |
| rust | 17 | 0.95 | no | 375 | 384 | 79.216 | 1898 | 9045 | 15.906 |
| rust | 17 | 1.0 | no | 384 | 384 | 73.770 | 1924 | 6658 | 12.487 |
| rust | 42 | 1.0 | no | 384 | 384 | 75.707 | 1930 | 7158 | 13.452 |
| rust | 42 | 0.95 | yes | 331 | 343 | 61.067 | 1956 | 6068 | 11.191 |

All 12 measured requests reused every prompt token except the last,
respectively 100/101, 334/335 and 9,230/9,231. The initial Rust prefill
took 152.60 s, including 41.76 s of direct reads, outside scored latency.

| Top-p | Completed | Valid tool pairs | Passed | Truncated | Total seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.95 | 5/6 | 2/2 | 5/6 | 1/6 | 231.667 |
| 1.0 | 4/6 | 2/2 | 4/6 | 2/6 | 224.776 |

All incomplete replies hit the cap on the Rust prompt. The first
0.95 request started the correct array after 375 reasoning tokens.
Both 1.0 requests used all 384 tokens for reasoning. Capped totals
mix different amounts of work and cannot rank time to a correct answer.
In the scheduling pair, the second setting ran faster with both seeds,
alongside fewer expert misses. Token counts and busy clocks also varied.

## Separate completion check

Retry only the truncated requests at 1,024 tokens on the same server.
Keep each original seed and prompt. Exclude these times from the
384-token comparison.

| Task | Seed | Top-p | Success | Reasoning | Total | Seconds | Busy MHz | Misses | Read s |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| rust | 17 | 0.95 | yes | 375 | 387 | 70.295 | 1930 | 7456 | 14.004 |
| rust | 17 | 1.0 | yes | 427 | 439 | 78.159 | 1956 | 7600 | 14.598 |
| rust | 42 | 1.0 | yes | 502 | 514 | 109.046 | 1940 | 10359 | 19.955 |

All three retries returned the expected JSON array. Across these two
seeds both top-p settings solved all six cases when allowed to finish.
The Rust task used 343 and 387 tokens at 0.95 versus 439 and 514 at
1.0. This is a small fixture, with no evidence of a general quality gain
from switching. Retain temperature 1 and top-p 0.95. Keep the per-request
override and allow room for reasoning.

## Experimental LoopCD

The normal binary has no replay switch. Run the ignored
[loop_sampling test](../../../native/windows/stc/replay.rs) separately
with no resident model. Use the same STC build environment as the
[1214 probes](../../../native/windows/stc/README.md) including `STC_ROOT`.
The [fixture client](../../../tests/stc_1214/loop_sampling.py) uses the
same messages, seeds, tools, prompts and grader. Use UTF-8 for the log.

```powershell
python tests/stc_1214/loop_sampling.py target/loop-input.json
$env:STC_LOOP_INPUT = (Resolve-Path target/loop-input.json).Path
cargo test --release --locked --manifest-path native/windows/stc/Cargo.toml --target-dir target/stc-build loop_sampling -- --exact --ignored --nocapture --test-threads=1 > target/loop.out
python tests/stc_1214/loop_sampling.py target/loop-results.jsonl --score target/loop.out
```

Run the fixed STC2 2.19 model with guidance 0.15 on a second visit
through layers 15 to 18. The counter increments once per extra block
visit, including verification calls. Separate replay windows rewind
on rejected drafts. Each scored request gets 1,024 tokens. Keep the
rendered input, effort, target sampler, DSpark depth and tool parser.
The diagnostic uses single-tile prefill and calls the model directly.
The stock arm uses HTTP and the installed release. Times describe
the observed runs and do not isolate the cost of replay.

| Task | Seed | Top-p | Success | Reasoning | Total | Seconds | Replays | Busy MHz | Misses | Read s |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| schedule | 17 | 0.95 | yes | 103 | 105 | 20.071 | 36 | 2060 | 2913 | 4.860 |
| schedule | 17 | 1.0 | yes | 101 | 103 | 18.324 | 41 | 1943 | 348 | 0.728 |
| schedule | 42 | 1.0 | yes | 106 | 108 | 18.066 | 39 | 1930 | 652 | 1.386 |
| schedule | 42 | 0.95 | yes | 120 | 122 | 19.596 | 44 | 2014 | 796 | 1.416 |
| parallel | 17 | 0.95 | yes | 16 | 118 | 19.682 | 33 | 2099 | 3345 | 5.401 |
| parallel | 17 | 1.0 | yes | 16 | 118 | 14.095 | 33 | 1927 | 0 | 0.000 |
| parallel | 42 | 1.0 | yes | 41 | 143 | 23.299 | 42 | 2002 | 2319 | 4.184 |
| parallel | 42 | 0.95 | yes | 41 | 143 | 22.496 | 42 | 2106 | 2417 | 4.322 |
| rust | 17 | 0.95 | yes | 453 | 465 | 105.602 | 174 | 2008 | 10713 | 19.167 |
| rust | 17 | 1.0 | yes | 396 | 408 | 91.829 | 159 | 2008 | 7997 | 14.670 |
| rust | 42 | 1.0 | yes | 639 | 651 | 149.253 | 251 | 2021 | 13464 | 24.744 |
| rust | 42 | 0.95 | yes | 357 | 369 | 67.718 | 123 | 2041 | 6640 | 11.944 |

Both settings scored 6/6 with both tool pairs valid. The Rust reasoning
counts reversed direction across seeds. At 0.95 versus 1.0, seed 17
used 453 versus 396 tokens and seed 42 used 357 versus 639. Across all
six cases the totals were 255.2 and 314.9 seconds. The last pair alone
accounts for more than the difference. Each scored request again reused
all but one prompt token.

The Rust prime reused 26 of 9,231 tokens in both arms.

| Path | Prefill s | Expert misses | Read s |
| --- | ---: | ---: | ---: |
| Stock | 152.60 | 29,003 | 41.76 |
| Guided replay | 195.62 | 57,796 | 83.37 |

This replay path took 28.2% longer to prefill. Stock already solved
every case with enough budget. Keep replay experimental at every effort.
The three tasks and two seeds cannot establish a general accuracy ranking.
