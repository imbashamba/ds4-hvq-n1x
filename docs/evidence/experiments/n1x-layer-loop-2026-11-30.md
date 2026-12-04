# Layer replay and LoopCD on Windows ARM64 N1X

The November 30 requalification compared untrained layer replay and a hidden-state LoopCD exit on DeepSeek-V4.1-Flash-1017 and Qwen3.8-Flash-Next. The measurement host was an RTX Spark N1X. The workspace was based on `611ed82a325adf61a9eace87c32ea3fd6c850740`, with llama.cpp pinned at `244640b7f26e2a7301b27a24edc4f7feaf97d52f`. The experiment used isolated DLLs built by replacing the affected runtime objects. The DLL hashes identify the measured builds. The workspace revision alone cannot establish provenance for the reused objects.

| Model | Artifact | Measured llama.dll SHA-256 |
|---|---|---|
| DeepSeek | Unsloth DeepSeek-V4.1-Flash-1017 UD-IQ2_XXS, six shards | `fb5ee459f218507c87808b5ca8930144d852af1293a7364c703526f307aa444a` |
| Qwen | Qwen3.8-Flash-Next W4A16 AutoRound hybrid, converted GGUF, 128,589,530,272 bytes | `7fe78270b40ad1bc0d22eaf7db063f2def7c972642155da98f02f902b3cc131f` |

## Workload

The six frozen items cover a Python trace, SQL aggregation with NULLs and DISTINCT, prerequisite scheduling, routing under a toll limit, a ledger with reversals, and exact-capacity selection. The held-out manifest hashes to `acef64307fed941272167210ec7a692482e1861fccb04bc4070fdfae95a09530`. An independent verifier checked the rendered prompts against their exact-answer keys. Both caps use a 120-second deadline. A correct answer returned after that deadline counts only toward completion accuracy. The 256- and 2,048-token caps were selected on a separate development set before the held-out runs.

Each arm used a fresh process on AC, one active slot, drafting off, a fixed request order and zero prompt-cache reuse for the quality requests. Retain the raw per-request rows, manifests, and failed attempts with this report. Wall-time sums include capped and incorrect requests. A paired median over joint successes answers a different question, since the set of successes can change between configurations.

At 2,048 tokens and 120 seconds, each Qwen replay configuration solved one item stock missed and missed one item stock solved. The same was true for plain two-visit DeepSeek. DeepSeek's two-visit LoopCD arm missed one item stock solved by the deadline, then answered it correctly after the deadline. Every stock-versus-replay comparison had at most two items with different deadline outcomes. The sample leaves the size of any quality effect uncertain.

### Completion beyond the serving deadline

The 120-second cutoff was applied when scoring. In the short, 2,048-token requalification, four DeepSeek requests stopped naturally after 120 seconds. All four answers were correct. Six other DeepSeek requests hit the output cap. Qwen hit the output cap twice on the short workload and four times on the harder long workload. These cap hits leave the uncapped outcome unknown.

The completion retry covers all affected tasks in each comparison, using the original stock and replay arms and a 4,096-token cap. The longest selected prompt is 190 tokens for short DeepSeek, 211 for short Qwen, and 9,846 for long Qwen. Each fits the larger allowance within its original context allocation. The retry reports natural stops, correctness by 120 seconds, and remaining cap hits separately. The workload and checked runtime hashes are staged under `scratch/n1x-loop-review/completion-retry`.

Stock DeepSeek reached the cap again on routing after 242.85 seconds. Its 2,048-token attempt took 128.04 seconds and also capped. Plain two-visit replay solved it in 1,097 generated tokens at both caps, taking 85.09 and 89.01 seconds. Two visits plus LoopCD returned the same correct answer in 1,620 generated tokens at both caps, taking 127.43 and 131.76 seconds. Both replay arms reproduced the completion advantage on this task, and plain replay met the 120-second deadline both times.

All five DeepSeek arms processed the same four prompts without prefix reuse. The tasks were selected for cap hits or late finishes in the original comparison. Total wall time includes capped requests.

| Configuration | Correct natural stops | Correct by 120 s | Cap hits | Total wall |
|---|---:|---:|---:|---:|
| Stock | 3/4 | 3/4 | 1 | 468.90 s |
| Two plain visits | 3/4 | 3/4 | 1 | 560.31 s |
| Two visits with LoopCD | 4/4 | 2/4 | 0 | 426.64 s |
| Three plain visits | 3/4 | 0/4 | 1 | 775.40 s |
| Three visits with LoopCD | 3/4 | 1/4 | 1 | 707.63 s |

At the higher cap, plain three-visit replay recovered scheduling in 2,402 tokens and 206.63 seconds. Three visits with LoopCD recovered routing in 2,456 tokens and 205.88 seconds and still capped on scheduling. Both plain replay depths capped on exact demand. Stock and both LoopCD configurations solved it within the deadline. No three-visit configuration improved the deadline or completion score over its two-visit counterpart on this subset.

The next retry gave every arm the same 1,024-token reasoning budget inside an output cap of 2,048. The three inputs were scheduling, routing, and exact demand. All 15 requests stopped naturally and reused zero prompt tokens.

| Configuration | Correct natural stops | Correct by 120 s | Total wall |
|---|---:|---:|---:|
| Stock | 3/3 | 3/3 | 204.08 s |
| Two plain visits | 3/3 | 3/3 | 260.33 s |
| Two visits with LoopCD | 3/3 | 3/3 | 234.97 s |
| Three plain visits | 2/3 | 2/3 | 286.26 s |
| Three visits with LoopCD | 3/3 | 2/3 | 297.83 s |

Stock hit both unbudgeted caps on routing and answered correctly with the reasoning budget in 1,027 generated tokens and 74.14 seconds. Plain two-visit replay recovered exact demand in 1,163 generated tokens and 83.61 seconds. Two visits with LoopCD moved both of its earlier late answers inside 120 seconds. Three plain visits answered scheduling incorrectly. Three visits with LoopCD solved all three, with routing finishing late at 126.45 seconds. Under the matched budget, stock was fastest on this selected subset and tied the highest completion accuracy. Raw matched rows are in `scratch/n1x-loop-review/deepseek-budget/summary.json`.

## Qwen Flash Next

The replay repeats physical layers 16–19 once, including three recurrent layers and one QSA layer. Tensor handles share physical weights and the logical visits use distinct attention, index, and recurrent history. The LoopCD exit at weight 0.15 extrapolates from the first and second block outputs, then matches per-token RMS across all four residual streams before the coda. It uses untrained replay. The dense 27B adapter was outside this experiment.

The first 8,192-token attempt failed because the longest rendered prompt was 8,404 tokens. The first 12,288-token attempt tripped a combined power/memory guard during startup. Both subsequent arms used the same prompts at 12,288 tokens with reason-specific host telemetry. They completed the original workload before the fresh six-item comparison below.

| Configuration | 256 tokens, correct by deadline | 2,048 tokens, correct by deadline | 2,048 tokens, total wall over six requests | Miss at 2,048 tokens |
|---|---:|---:|---:|---|
| Stock, 48 layers | 1/6 | 5/6 | 188.74 s | Python trace, wrong answer |
| Two visits, 52 layers | 1/6 | 5/6 | 224.57 s | Routing, capped |
| Two visits with LoopCD, 52 layers | 1/6 | 5/6 | 235.84 s | Scheduling, capped |

LoopCD kept the Python-trace win and recovered routing. It lost scheduling, which both other arms solved. On the four requests stock and plain replay both solved on time, replay was 2.68 s faster at the paired median. Including all six requests, replay took 35.82 s longer. Each arm had one fresh launch and one sample per task, so the quality results describe this workload.

The 4,096-token retry covered scheduling and routing. Stock solved both within 120 seconds and took 86.90 seconds total. Plain replay solved scheduling in 35.52 seconds versus stock's 49.84 seconds and still capped on routing. LoopCD solved routing in 45.99 seconds and still capped on scheduling. Both replay arms finished one of two correctly. The complete 32-request retry matrix across both families passed the prompt, runtime, and context checks in `scratch/n1x-loop-review/completion-retry/summary.json`.

| Fixed prompt | Stock prefill | Replay prefill | Replay + LoopCD prefill | Stock decode | Replay decode | Replay + LoopCD decode |
|---|---:|---:|---:|---:|---:|---:|
| 40 tokens | 170.54 | 151.18 | 151.52 | 23.86 | 22.30 | 22.42 |
| 4,096 tokens | 1,102.08 | 1,009.02 | 1,012.30 | 23.06 | 21.74 | 21.66 |

Rates are tok/s. Each median uses three samples from its arm's process with identical prompt IDs, an identical forced 64-token continuation, and zero reused prompt tokens. The three arms agreed within each configuration on the next token after cold prefill, incremental decoding, and cached continuation at the 40- and 4,096-token prefixes. Warm continuations reused the full tested prefix.

At identically forced histories of 48 and 4,104 tokens, the largest changes in shared reported top-five log probabilities from enabling LoopCD were 0.1128 and 0.0779. Repeats within each arm agreed. These are sparse probability probes and two RAM reuse cases. Disk state, speculation, other loop ranges, and trained adapters need their own evidence.

### Fresh-start throughput

Plain 16–19 replay and stock used the same two fresh-start orders as DeepSeek. The 36 requests reused zero prompt tokens and produced an identical forced 64-token continuation. The spans are launch medians. Full sample ranges and clock records are in `scratch/n1x-loop-review/repeatability/qwen-summary.json`.

| Prompt tokens | Stock prefill tok/s | Replay prefill tok/s | Paired prefill loss | Stock decode tok/s | Replay decode tok/s | Paired decode loss |
|---:|---:|---:|---:|---:|---:|---:|
| 40 | 151.80–154.45 | 133.54–137.75 | 9.3–13.5% | 23.89–24.15 | 22.30–22.46 | 6.7–7.0% |
| 4,096 | 1,096.64–1,106.22 | 1,011.79–1,018.41 | 7.1–8.5% | 23.17–23.27 | 21.57–21.60 | 6.8–7.3% |
| 8,192 | 1,108.46–1,112.79 | 1,023.82–1,026.59 | 7.4–8.0% | 22.80–22.86 | 21.21–21.42 | 6.3–7.0% |

Median busy SM clocks across launches were 2,437–2,463 MHz. The Qwen decode direction was consistent across lengths and orders. At 8,192 tokens, replay needs roughly 6–7% fewer output tokens just to offset the decode cost, before accounting for prefill.

### DFlash2 with replay

A separate single-slot width-two run timed the draft call and the synchronized target forward for verification. The isolated server DLL SHA-256 was `943d5f4f80728445427b4b2ddaa536eea9f716bd46c1b5d08240ba37151ae5fe`. All six requests per target ended naturally and scored correctly.

| Target | Verify calls | Draft wall | Verify forward wall | Mean verify forward | Total request wall |
|---|---:|---:|---:|---:|---:|
| Stock | 862 | 6.22 s | 45.75 s | 53.08 ms | 61.20 s |
| Replay | 801 | 5.92 s | 47.05 s | 58.74 ms | 62.79 s |

Replay verified fewer batches, with a higher mean synchronized forward time. Its small wall-time lead in the original pilot reversed in this run. The comparison uses one launch per target, with instrumentation enabled on both. Every measured verification batch had three rows. All recorded host admission and watchdog samples passed. Verification timing covers the target forward through synchronization. Acceptance and rollback are outside that timer. Raw records are under `scratch/n1x-loop-review/qwen-draft-replay/timing`.

The compatible DFlash2 sidecar requests target layer inputs 6, 16, 26, 36, and 46. Qwen's graph indexes captures by logical layer, so inserting the second visit to layers 16–19 moves the last three trained capture boundaries to logical layers 30, 40, and 50. The isolated candidate maps those boundaries back to the sidecar's five original feature slots. This restores the original block identities and feature order. The activations beyond the repeat still change.

The pilot uses `llama.dll` SHA-256 `0ff10bd441f1da10050e734b6083f117dfdf9b58ee9e2197b154d386b2e750f3`, a 12,288-token slot, and two frozen tasks, each at one greedy and two sampled settings. The four arms completed 24 requests with zero truncation and zero cache reuse. Server log and response acceptance counts agreed. Rates aggregate decoded tokens and decode time within each temperature.

| Target | Draft width | Correct within 120 s | Total wall | Greedy decode tok/s | Sampled decode tok/s | Greedy accepted | Sampled accepted |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stock | 0 | 6/6 | 94.58 s | 24.89 | 25.01 | — | — |
| Stock | 2 | 6/6 | 60.70 s | 41.96 | 39.84 | 414/534 | 848/1,190 |
| Plain replay | 0 | 6/6 | 98.53 s | 23.15 | 23.26 | — | — |
| Plain replay | 2 | 6/6 | 59.56 s | 41.26 | 39.21 | 432/528 | 795/1,074 |

DFlash2 saved 35.83% of stock wall time and 39.55% of replay wall time. Replay accepted a higher fraction of drafts at both temperatures and delivered slightly fewer decode tokens per second. Its 1.13 s total wall advantage with drafting was measured on just two tasks with one launch per arm. The greedy final answer text matched in all four paired requests. The reasoning text changed in all four, including on the stock target. Before qualifying the combination, compare the first differing token at a matched prefix against the non-speculative target and review carried state. The pilot measured aggregate decode and accepted lengths. The separate instrumented run above measures target verification time.

The matched-prefix retry used the 209- and 1,246-token prompts from the pilot, rendered offline from the embedded chat template after `/apply-template` returned HTTP 404. Each target had one greedy run and two sampled runs per task with drafting on and off. Width two differed from serial in all 12 paired generations. The largest shifts below compare shared top-eight log probabilities at the first greedy divergence. The serial cold comparison uses the same prefix.

| Target and task | First difference, zero-based output index | Serial vs width two | Serial incremental vs cold |
|---|---:|---:|---:|
| Stock SQL | 416 | 0.196 | 0.330 |
| Stock ledger | 116 | 0.160 | 0.167 |
| Replay SQL | 3 | 0.325 | 0.184 |
| Replay ledger | 4 | 0.353 | 0.381 |

The replay target diverged earlier on both greedy tasks. The SQL shift exceeded its serial cold comparison. The ledger shift was smaller than its serial cold comparison. These sparse, one-launch comparisons show output divergence and leave its cause unresolved. In all 12 width-two warm checks, the next token matched cold replay. The requests reused only 205 of 209 or 1,242 of 1,246 original prompt tokens. A separate continuation probe appends the entire generated sequence to test whether accepted rows are reused. Raw comparisons are in `scratch/n1x-loop-review/qwen-draft-replay/verified-prefix-summary.json`.

The extending-request probe reused 15–17 generated tokens in all 24 cases. With drafting enabled, the retained prefix necessarily contained at least 8–9 accepted draft tokens for stock and 7–9 for replay. All 24 warm next tokens matched their cold controls. The largest shared top-eight log-probability shifts were 0.65 and 0.66 for stock without and with drafting, and 0.83 and 0.76 for replay. These checks cover short generated continuations and one next-token prediction per case. Raw comparisons are in `scratch/n1x-loop-review/qwen-draft-replay/committed-summary.json`.

The first replay draft-off server loaded, then the client hit a connection timeout before the first request appeared in the server log. That attempt produced zero rows and was archived under `scratch/n1x-loop-review/qwen-draft-replay/failed-replay-0-connect`. The replay draft-off retry and subsequent stock draft-on run used unused loopback ports. The completed comparison is in `scratch/n1x-loop-review/qwen-draft-replay/stock-replay-summary.json`.

## DeepSeek V4.1 Flash 1017

The replay repeats physical layers 15–18, with a separate logical visit for each repeat. Two and three total visits produce 44 and 48 logical layers. The hidden-state exit uses weight 0.15 on the full hyper-connection stream immediately after the final visit, carrying the final visit's existing pre-mix onward. The same-runtime controls use weight zero. All five arms used one 8,192-token slot and a configured 64 GiB expert cache. [Earlier depth and expert-cache measurements](../../benchmarks/n1x-cache-policies.md#repeated-deepseek-layers-and-active-context)

On the generated 64-logit fixture, the candidate with weight zero matched the installed runtime at five frontiers on CPU and CUDA. At the first frontier, enabling LoopCD changed the logits. The maximum batch-versus-incremental difference was zero for both CPU configurations and 0.01106 for stock versus 0.01064 for LoopCD on CUDA. This fixture establishes implementation behavior at those shapes.

The easier first matrix tied on deadline accuracy across all five arms. It favored two visits plus LoopCD over stock by 1.28 s at the paired median across four correct reasoning answers. The harder requalification retained all five arms and ran the deeper and combined configurations first. It yielded a different serving choice.

| Configuration | 256 tokens, correct by deadline | 2,048 tokens, correct overall | 2,048 tokens, correct by deadline | 2,048 tokens, total wall over six requests |
|---|---:|---:|---:|---:|
| Stock, 40 layers | 1/6 | 5/6 | 5/6 | 385.14 s |
| Two visits, 44 layers | 1/6 | 5/6 | 5/6 | 475.20 s |
| Two visits with LoopCD, 44 layers | 1/6 | 6/6 | 4/6 | 466.87 s |
| Three visits, 48 layers | 1/6 | 4/6 | 3/6 | 679.58 s |
| Three visits with LoopCD, 48 layers | 1/6 | 4/6 | 3/6 | 633.89 s |

At 2,048 tokens, two plain visits solved routing in 85.09 s where stock capped. Stock solved exact-demand in 43.34 s where two plain visits capped. Adding LoopCD at two visits solved all six, with scheduling at 131.55 s and routing at 127.43 s. On the four requests stock and two-visit LoopCD both solved on time, LoopCD was 5.09 s slower at the paired median. At three visits, LoopCD recovered exact-demand but capped on routing and moved the correct Python trace across the deadline. The two three-visit arms tied on headline accuracy with different per-item outcomes.

Stock is the serving choice for this measured workload. It tied the best deadline score and used the least total time. Two visits with LoopCD is the candidate for accuracy at a relaxed deadline. The larger gain on the easier workload did not carry through to the harder set. Single-launch timings and six items limit the comparison to this configuration and workload. Establish performance repeatability and representative quality before promotion.

### Where attention reuse could remove work

The tested GGUF declares compressed-KV source layers 2, 8, 14, and 20, and index source layers 2, 8, 14, 20, 24, 28, 32, and 36. Layer 20 also produces candidate blocks for later selectors. The wiring agrees with `core_validate_v41.c` and `core_v41_attn.c` in the YoungAi reference pinned at `7fb26cc332d740416792204a29c7d13d2986caf5`.

The N1X replay loader gives each visit its own raw KV and uses the latest visit to each designated compressed-KV and top-k producer. Neither producer is inside 15–18. Both visits already consume layer 14's compressed KV and positions. Reusing those tensors again cannot remove index scoring or compression from that interval. The repeat of 11–14 runs one additional producer at layer 14. The repeat of 19–22 runs one at layer 20, including candidate selection. The profile will compare stock, 15–18, and the better of the two ranges that repeat a producer. If repeat indexing contributes enough time, test first-visit positions with second-visit queries and KV. Keep reuse of compressed KV a separate change. Sources are the first shard metadata, `src/llama-model.cpp` and `src/models/deepseek41.cpp` in the pinned llama.cpp tree.

### Selector reuse

An isolated DLL compares ordinary 19–22 replay with first-visit selector reuse at the same two visits. The prototype leaves raw and compressed KV writes in place and keys gathers by both KV storage and selection owner. It reads the first visit's positions and leaves its candidate blocks available to later selectors. A small GGUF ran batched and incremental CPU and CUDA paths with reuse enabled. The enabled CPU fixture changed logits as expected for a different selection policy. This fixture establishes execution. It does not establish full-model quality.

The ABBA screen used one 8,192-token slot, a 64 GiB expert cache, and three samples per length per fresh launch. Every request forced the same 64 output IDs with zero prompt reuse. The table gives launch medians in tok/s. Raw rows and manifests are in `scratch/n1x-loop-review/selector-reuse/{off-a,on-a,on-b,off-b}`. The run took about 10 minutes 42 seconds.

| Launch | 4,096 prefill | 4,096 decode | 7,168 prefill | 7,168 decode |
|---|---:|---:|---:|---:|
| Off A | 360.26 | 16.85 | 327.31 | 16.56 |
| On A | 366.54 | 17.50 | 330.53 | 17.45 |
| On B | 370.25 | 17.54 | 332.24 | 17.26 |
| Off B | 364.95 | 17.42 | 333.60 | 17.33 |

At 4,096 tokens, prefill improved by 1.5–1.7% in both launch orders. Decode changes varied and both phases reversed direction at 7,168 tokens. Cold samples moved substantially and the separate Qwen checkpoint download ran during the timing screen. Repeat on a quiet host, then measure paired teacher-forced NLL and continuation behavior before considering adoption. [Pinned attention reference](https://github.com/fodelf/YoungAi/blob/7fb26cc332d740416792204a29c7d13d2986caf5/src/core/core_v41_attn.c)

A separate matched probe reused the saved token IDs after the first harness hit an unavailable tokenization route. Both arms agreed on top-1 for all eight teacher-forced positions at each prefix. Reuse left NLL unchanged after 16 input tokens and lowered mean NLL by 0.152 nats after 4,006 input tokens. Long-prefix differences ranged from −1.294 to +0.122 nats. Within each arm, cold and cached incremental next tokens agreed at 40 and 4,096 input tokens, with full reuse of both prefixes. The probe uses one continuation per length. Raw results are in `scratch/n1x-loop-review/selector-reuse/{quality2-off,quality2-on}`.

On three fresh GPQA Diamond questions, ordinary 19–22 replay scored 2/3 and selector reuse scored 1/3. Both solved the same question within 120 seconds. The differing question stopped correctly at 1,029 output tokens with ordinary replay. Reuse reached the 1,536-token output cap with no scored answer. On the third question, ordinary replay capped and reuse stopped with a wrong answer. The paired run took 12 minutes 30 seconds. Both arms used a 1,024-token reasoning budget, the same DLL and input lengths, and zero prompt reuse. The cap leaves eventual quality unresolved. Raw outcomes and manifests are in `scratch/n1x-loop-review/gpqa/selector-01*`.

The matched retry of `rectlyG9pCAAuWhoB` raised the output cap to 3,072 and kept the reasoning cap at 1,024. Ordinary replay reproduced its correct answer at 1,029 output tokens in 110.51 seconds. Reuse again exhausted the output allowance without a scored answer, at 267.29 seconds. Both arms used 313 input tokens and zero reuse. The retry finished in 6 minutes 44 seconds. This verifies the completion difference up to the larger cap on this item. Raw results are in `scratch/n1x-loop-review/gpqa/selector-retry-01*`.

On four DeepSeek-tokenized RULER variable-tracking cases, both arms found all five target names and stopped naturally on every item. Served prompt lengths were 4,023, 4,025, 7,099, and 7,102 tokens, with zero reuse across requests. Total wall was 169.65 seconds for ordinary replay and 172.68 seconds for selector reuse. The matched run took 6 minutes 4 seconds. The coverage ceiling leaves quality differences at these lengths unresolved. Raw inputs, results, and manifests are in `scratch/n1x-loop-review/ruler/selector-01*`.

The ABBA timing repeat paused the simultaneous Qwen download and resumed it after all four launches. The 10-minute 26-second run repeated the three fixed-token samples per launch and length.

| Launch | 4,096 prefill | 4,096 decode | 7,168 prefill | 7,168 decode |
|---|---:|---:|---:|---:|
| Off A | 371.83 | 17.16 | 335.98 | 17.22 |
| On A | 371.76 | 17.14 | 334.38 | 16.97 |
| On B | 368.80 | 17.26 | 335.70 | 17.19 |
| Off B | 369.35 | 17.19 | 337.89 | 17.13 |

The earlier 4K prefill gain did not reproduce. Both 7K prefill pairs were slightly slower with reuse, and decode varied by launch order. With no reproducible speed gain and one additional GPQA miss under the registered budget, retain ordinary replay as the baseline and keep the selector experiment isolated. Raw timing is under `scratch/n1x-loop-review/selector-reuse/quiet-*`.

### Adaptive expert-count opportunity

A diagnostic DLL captured pre-normalization weights for the six selected experts in their original biased-selection order. The capture covered the four added layers of 19–22 replay on 40- and 4,096-token fixed inputs, with 64 forced output tokens each. Each logical layer supplied 4,264 rows. The callback changes scheduling, so its wall time is excluded from the performance comparison.

| Minimum retained top-four weight | Routed decisions eligible | Potential expert evaluations skipped on the added visits |
|---|---:|---:|
| 75% | 1,590 of 17,056 | 3.107% |
| 80% | 25 of 17,056 | 0.049% |
| 85% | 6 of 17,056 | 0.012% |
| 90% | 3 of 17,056 | 0.006% |
| 95% | 1 of 17,056 | 0.002% |

These fractions count two evaluations skipped per eligible decision. Real speed depends on the dispatch path. The 80–95% cutoffs select too little work on these probes to justify implementing variable dispatch first. Test the 75% cutoff with frontier-only loss interventions on varied natural continuations before considering a kernel change. The capture used six experts for every token. Raw weights are in `scratch/n1x-loop-review/selector-reuse/router-probe`. [Pinned routing reference](https://github.com/fodelf/YoungAi/blob/7fb26cc332d740416792204a29c7d13d2986caf5/src/core/core_v41_forward.c#L74)

A diagnostic follow-up captured two GPQA and three MATH-500 prompts plus up to 96 generated tokens each. Of 5,936 repeat-layer decisions, 3,391 qualified at 75%, 1,107 at 80%, 265 at 85%, 36 at 90%, and six at 95%. That is respectively 19.04%, 6.22%, 1.49%, 0.20%, and 0.03% of added-visit expert evaluations potentially skipped. Repeated-token fixtures substantially understated the opportunity on these prompts. The five responses reached the output cap and this data establishes routing occupancy only. Raw traces are in `scratch/n1x-loop-review/selector-reuse/router-natural`.

An 80% quality ablation zeros the last two routed weights when the first four meet the cutoff and applies the existing normalization and scaling. Its fixed-width kernels still execute six experts. With the ablation enabled across both the prefix and decode, mean teacher-forced NLL rose by 0.027 nats at 16 input tokens and 0.082 nats at 4,006. Top-1 matched the control on all 16 positions, and cold and cached continuation agreed within each arm at 40 and 4,096 tokens. The worst target loss increase was 0.935 nats. This probe measures quality on the selected continuations. It does not estimate a speed gain or isolate a frontier-only intervention. Raw data are in `scratch/n1x-loop-review/selector-reuse/{route-quality-off,route-quality-on}`.

The two disabled controls agreed exactly on the captured distributions and target losses. The combined DLL enabled both selector reuse and the 80% weight mask. All four arms matched top-1 on the eight targets per length, and the combined arm also passed both cold versus cached next-token checks. Mean target NLL changes versus ordinary 19–22 replay are below. Lower is better.

| Policy | 16 input tokens | 4,006 input tokens |
|---|---:|---:|
| Ordinary replay | 0 | 0 |
| Selector reuse | 0 | −0.152 |
| 80% expert mask | +0.027 | +0.082 |
| Selector reuse and 80% expert mask | +0.027 | +0.012 |

Combining the policies reduced the long-probe loss increase from expert masking alone. Selector reuse alone still had the lowest loss. This keeps the combination eligible for follow-up on independent prompts while giving selector reuse higher priority. The combined capture is in `scratch/n1x-loop-review/selector-reuse/quality-combined`.

### Layer-range development comparison

Each replay arm used one extra visit over four layers. All four arms used the same three frozen development tasks, 2,048-token cap, binaries, model shards, slot, context and expert-cache budget. Requests reused zero prompt tokens.

| Repeated layers | Correct within 120 s | Correct overall | Total wall |
|---|---:|---:|---:|
| Stock | 2/3 | 3/3 | 274.70 s |
| 11–14 | 3/3 | 3/3 | 285.79 s |
| 15–18 | 1/3 | 3/3 | 386.12 s |
| 19–22 | 1/3 | 2/3 | 373.26 s |

Layers 11–14 moved the routing answer from 129.65 s to 111.16 s. The other two answers remained on time and took longer than stock, adding up to 11.09 s more total across the three tasks. Layers 15–18 solved scheduling and routing after the deadline, and layers 19–22 capped on routing. This selects 11–14 for the fresh range-by-LoopCD comparison against the original interval. The ordering comes from one launch per configuration on development data.

### Held-out range and exit comparison

All five arms solved the four fresh tasks within the deadline, for 20 validated requests. The manifests, zero-reuse checks, and scores match the frozen comparison. The workload hashes to `f16287aa791e1e50a8470ec13b8447192e47b654496e240aea12e77ad9e628ce`.

| Configuration | Correct within 120 s | Total wall | Paired median wall change vs stock |
|---|---:|---:|---:|
| Stock | 4/4 | 203.23 s | — |
| Two plain visits, 15–18 | 4/4 | 215.74 s | +2.91 s |
| Two visits with LoopCD, 11–14 | 4/4 | 218.51 s | +3.54 s |
| Two visits with LoopCD, 15–18 | 4/4 | 232.31 s | +5.28 s |
| Two plain visits, 11–14 | 4/4 | 261.62 s | +13.54 s |

At 11–14, LoopCD saved 43.11 s over plain replay across the four requests. It sped up the invoice, maintenance, and stock revisions and slowed routing. At 15–18, LoopCD added 16.58 s over plain replay. At 11–14 it was 5.36 s faster than stock on maintenance, producing 682 tokens versus stock's 851, and slower than stock on the three other tasks. The range and exit interacted on latency in this sample. Stock had the lowest total wall time. Plain 15–18 was the fastest replay arm. Stock solved all four tasks, so the quality comparison reached a ceiling. The full paired results and per-task interaction are in `scratch/n1x-loop-review/range-held-out/range-summary.json`.

### Fixed-input controls for profiling

The control uses synthetic inputs with 40 or 8,192 fixed tokens, one forced output token after uncached prefill, and a 16-token forced continuation after reusing all but four prefix tokens. The wall times below include the requests' HTTP and first-token costs. Each row uses one fresh process. This workload isolates execution cost at the same inputs and can route experts differently from natural prompts.

| Configuration | 40-token cold | 40-token continuation | 8,192-token cold | 8,192-token continuation |
|---|---:|---:|---:|---:|
| Stock | 5.68 s | 1.96 s | 27.83 s | 1.23 s |
| Two visits, 15–18 | 6.20 s | 2.15 s | 29.43 s | 1.30 s |
| Two visits, 11–14 | 6.37 s | 2.24 s | 27.57 s | 1.29 s |

Layers 11–14 were 0.26 s faster than stock on the single unprofiled long cold request and slower on its continuation. In the profiled run, that cold request was 0.70 s slower. The direction changed across two launches, so the cold latency advantage is inconclusive. The queued fresh-process comparison includes 8,192 tokens specifically to retest this result. The CUDA collector captured 6,824 kernels on the small replay fixture, with zero dropped records and matching logits within `1e-5` absolute and relative tolerance.

| 8,192-token cold, traced | Wall | GPU busy | Flash attention kernel sum | Index score and mask kernel sum | CUDA copy volume |
|---|---:|---:|---:|---:|---:|
| Stock | 27.14 s | 17.51 s | 4.21 s | 0.242 s | 168.73 GB |
| Two visits, 15–18 | 29.33 s | 19.30 s | 4.62 s | 0.243 s | 180.80 GB |
| Two visits, 11–14 | 27.84 s | 19.10 s | 4.69 s | 0.270 s | 158.69 GB |

GPU busy is the union of timestamped kernel and transfer intervals. Kernel group sums can overlap. Copy bytes cover CUDA transfers of all observed kinds. Generic matmul symbols did not identify dense versus expert work, and the trace did not label individual visits. The named index kernels added 0.028 s in the 11–14 arm. That measures score and mask kernels only, leaving projection, compression, and shared selection work to a more focused capture. Generic matmul, attention, and variable transfer volume dominate this trace. The result supports investigating those costs before an index reuse A/B on this workload. Raw activity and paired HTTP rows are in `scratch/n1x-loop-review/repeat-profile`.

Most traced copy volume was device-to-device. Stock, 15–18, and 11–14 moved 124.15, 133.34, and 118.17 GB between device buffers. Host-to-device volume was 44.07, 46.89, and 39.96 GB. The first cache-counter retry finished the workload and exited cleanly without emitting the expected cache counters.

A second diagnostic recorded bytes at the expert-copy calls during matched 8,192-token cold prompts and a 16-token continuation. The continuation reused 8,188 prompt tokens. The diagnostic DLL SHA-256 is `903d8c36876671583439122a1f1ff2b55640d2956121988af12bdfc2913be796`. Totals below are decimal GB and describe enqueue calls. The CUPTI totals above came from separate launches.

| Configuration | Prefill cache to GPU stage | Prefill host to GPU stage | Prefill host to cache | Continuation host to cache |
|---|---:|---:|---:|---:|
| Stock | 121.36 | 12.33 | 0.17 | 1.44 |
| Replay 15–18 | 130.05 | 15.03 | 0.28 | 1.37 |
| Replay 11–14 | 114.28 | 10.06 | 0.22 | 1.45 |

Expert cache staging accounts for most measured device copy volume at prefill. Range 15–18 had more stage traffic than stock while 11–14 had less. Cache events carry the cache layer ID. The logger saw no separate IDs for the inserted layers, so it cannot price each visit or establish that a repeat reads no expert weights. Raw traces are under `scratch/n1x-loop-review/expert-copy-trace`. The repeat-only four-expert test checks whether reducing routed work pays off with the cache budget held fixed.

The fresh-start comparison used stock, 11–14 replay, 11–14 replay, then stock. Each process ran three cycles at 40, 4,096, and 8,192 identical prompt tokens with 64 identical forced output tokens and zero prompt reuse. The spans below cover the two launch medians for each condition. The paired losses use the adjacent stock and replay launches in each order.

| Prompt tokens | Stock prefill tok/s | Replay prefill tok/s | Paired prefill loss | Stock decode tok/s | Replay decode tok/s | Paired decode loss |
|---:|---:|---:|---:|---:|---:|---:|
| 40 | 43.58–47.90 | 38.89–40.03 | 10.8–16.4% | 20.17–20.19 | 18.25–18.46 | 8.5–9.5% |
| 4,096 | 416.58–418.58 | 389.00–392.18 | 6.3–6.6% | 19.10–19.17 | 17.34–17.39 | 8.9–9.6% |
| 8,192 | 389.86–394.37 | 373.90–376.83 | 3.3–5.2% | 19.04–19.20 | 17.39–17.42 | 8.7–9.3% |

At 40 tokens, stock decode was 12.28–12.38 tok/s on the first cycle and 20.17–20.37 later. Both orders showed the replay loss on the first and later cycles. Median sampled busy SM clocks across launches were 2,242–2,288 MHz. The 36 raw requests and clock samples are in `scratch/n1x-loop-review/repeatability/deepseek`, with calculated per-cycle rates in `deepseek-summary.json`.

### Routed experts on the extra visit

The candidate sets four routed experts on the added visit to layers 15–18, versus six on every visit in the matched control. It keeps the original shared expert and applies the checkpoint's normalization and scale to the selected scores. The fixed-input comparison used one isolated DLL, SHA-256 `de7fecb8246dddae7f767e7ae6c3fed8d89e73004b51a3787d73e79745d48f86`, and the same 64 GiB expert cache. On the generated fixture, policy off matched the prior build on CPU and CUDA. Reducing the count changed fixture logits and preserved the fixture's batch-to-incremental agreement.

The four fresh launches ran in six/four/four/six order. Each median uses three cold prompts and the same 64 forced output tokens. All 24 requests reported zero prefix reuse.

| Routed experts on added visit | 40-token prefill | 40-token decode | 4,096-token prefill | 4,096-token decode |
|---|---:|---:|---:|---:|
| Six, first launch | 36.95 | 18.34 | 353.35 | 17.35 |
| Four, first launch | 43.10 | 18.63 | 374.01 | 17.59 |
| Four, second launch | 42.96 | 18.62 | 376.66 | 17.67 |
| Six, second launch | 42.95 | 18.44 | 376.56 | 17.66 |

Rates are tok/s. The first 4,096-token pair favored four experts by 5.8% prefill and 1.4% decode. The reversed pair was within 0.1% on both phases. Rates for the six-expert control rose on its second launch and the within-launch ranges overlapped. The short decode medians favored four experts in both orders by about 1–2%, also with overlapping samples. The fixed-token evidence does not establish a stable long-prompt gain.

The held-out and loss comparisons used the same model, runtime, and prompt IDs. The paired loss probes scored eight continuation tokens at each prefix.

| Configuration | Correct natural stops | Correct by 120 s | Total wall | Mean NLL at 16 tokens | Mean NLL at 4,006 tokens |
|---|---:|---:|---:|---:|---:|
| Stock | 6/6 | 6/6 | 391.65 s | 4.142 | 5.718 |
| Replay with six experts | 5/6 | 5/6 | 499.47 s | 4.014 | 5.943 |
| Replay with four experts | 6/6 | 5/6 | 488.14 s | 4.072 | 6.314 |

Four experts recovered exact demand, which six experts capped on, but moved routing from 87.06 to 152.26 seconds. Four experts also raised loss on the longer probe. Stock answered all six within the deadline and had the lowest total wall time. These results favor keeping stock for this workload. Raw results are in `scratch/n1x-loop-review/repeat-experts/summary.json`.

## Evidence separated by context length

Four new evidence-joining tasks each have a compact version and a long version that inserts distractor records between the same evidence. The answer, sampler settings, 1,024-token output cap, 120-second deadline, and 12,288-token slot are fixed. The workload SHA-256 is `af482c88e23f43f0fecafa6b51a8b9185dac6407460d4287d359de0a1653cf55`. The original rows and manifests are in `scratch/n1x-loop-review/long-context-01`.

DeepSeek used 73–88 prompt tokens for the short versions and 9,284–9,317 for the long versions. The validator confirmed zero reused prompt tokens, matching prompt lengths per item, and the registered exact-answer scores. Every correct answer met the deadline.

| Configuration | Short correct | Long correct | Short total wall | Long total wall | Long total prefill |
|---|---:|---:|---:|---:|---:|
| Stock | 4/4 | 3/4 | 28.65 s | 232.04 s | 231.52 s |
| Two plain visits, layers 15–18 | 2/4 | 3/4 | 30.61 s | 260.93 s | 260.37 s |
| Two visits with LoopCD | 2/4 | 3/4 | 31.42 s | 261.86 s | 261.31 s |

All three arms missed the same capacity question at long context. On the short capacity question, both replay arms returned the correct calculation `19 × 3 = 57` and missed the registered integer-only format. Both gave the same incorrect short ledger answer. The long replay runs added 28.89–29.82 s across the four requests, almost all in prefill. Each row uses one launch.

All three Qwen arms solved 4/4 short and 4/4 long within the deadline. The long prompts used 11,569–11,601 tokens, leaving 687–719 slots for generation. That was below the requested cap of 1,024. Every long request stopped naturally with three output tokens, zero truncation, and zero prompt-cache reuse.

| Configuration | Short total wall | Long total wall | Long total prefill |
|---|---:|---:|---:|
| Stock | 2.99 s | 48.42 s | 47.62 s |
| Two plain visits, layers 16–19 | 3.21 s | 52.26 s | 51.45 s |
| Two visits with LoopCD | 3.01 s | 52.61 s | 51.80 s |

The long tasks expose replay's prefill cost. Stock reached the accuracy ceiling on these four questions, so harder evidence joins are needed to measure a potential Qwen accuracy gain at this length.

### Harder Qwen context requalification

The four range-comparison questions also have versions that interleave archived records with the same evidence. Qwen uses a 16,384-token slot, a 2,048-token output cap, and the same 120-second deadline. The stock arm used 256–327 short prompt tokens and 9,765–9,846 long prompt tokens. All prompts left room for the full output cap. The runtime reported zero truncation and zero cache reuse.

| Configuration | Short correct by deadline | Long correct by deadline | Short total wall | Long total wall | Long output tokens |
|---|---:|---:|---:|---:|---:|
| Stock | 4/4 | 3/4 | 88.68 s | 223.36 s | 4,321 |
| Two plain visits, 16–19 | 4/4 | 3/4 | 83.14 s | 258.99 s | 4,729 |
| Two visits with LoopCD, 16–19 | 4/4 | 2/4 | 77.73 s | 296.10 s | 5,568 |

All three arms hit the output cap on long stock revisions. Replay with LoopCD also capped on long routing, which stock answered in 34.34 s and plain replay in 45.59 s. Both replay arms were faster in total on short inputs. At long context plain replay added 35.63 s, and LoopCD added 72.74 s, versus stock. The arms used the same prompt token counts per item and left room for the full output allowance, with zero reuse and truncation. This advances plain replay to the DFlash2 comparison. The two capped long tasks are frozen for the retry with an explicit reasoning budget.

The matched retry reserved 1,024 reasoning tokens inside the same 2,048-token output cap. All six requests used the same 120-second deadline and prompt as their original counterparts. All finished naturally and reused zero prompt tokens.

| Configuration | Original correct by deadline | Budgeted correct by deadline | Budgeted total wall | Stock-revisions answer |
|---|---:|---:|---:|---:|
| Stock | 1/2 | 2/2 | 90.75 s | 19 |
| Two plain visits, 16–19 | 1/2 | 1/2 | 106.36 s | 12 |
| Two visits with LoopCD, 16–19 | 0/2 | 2/2 | 118.26 s | 19 |

Stock recovered stock revisions in 55.25 s. Replay with LoopCD recovered both capped tasks, taking 59.11 s for routing and 59.15 s for stock revisions. Plain replay finished stock revisions with an incorrect answer. Stock with the same budget tied the combined arm's accuracy and was 27.51 s faster across the two. This retry measures recovery on the capped subset. Raw observations and comparisons are in `scratch/n1x-loop-review/qwen-budget/summary.json`.

The same six requests were also rerun with a 4,096-token output cap and no reasoning budget. The larger allowance fit within each 16,384-token slot, and every request reused zero prompt tokens.

| Configuration | Correct natural stops | Correct by 120 s | Cap hits | Total wall |
|---|---:|---:|---:|---:|
| Stock | 2/2 | 1/2 | 0 | 218.61 s |
| Two plain visits, 16–19 | 1/2 | 1/2 | 1 | 248.95 s |
| Two visits with LoopCD, 16–19 | 0/2 | 0/2 | 2 | 394.73 s |

The larger cap let stock solve revisions in 3,956 tokens and 183.00 seconds. The reasoning budget had produced the same correct answer in 55.25 seconds. Plain replay still capped on revisions. LoopCD still capped on both tasks, after 197.03 and 197.70 seconds. It solved both within 120 seconds with the reasoning budget. The first attempt to start a replay arm overlapped server shutdown and was stopped by the resident-model check. The relaunch waited for teardown and kept the completed stock rows.

## Dense Qwen reference

The native ARM64 Rust workspace operators loaded the pinned adapter's 682 FP32 tensors via the shared safetensors reader. CPU comparisons against the pinned PyTorch entry and cross-pass mixer used real adapter weights for two and three visits, including the last core layer. Maximum absolute difference was `5.96e-8` across six operator outputs. This gate covers the adapter's FP32 workspace math. Full decoder logits still require base weight loading, LoRA wiring, visit-specific KDA and attention state, and the exit path. [Rust reference test](../../../crates/ds4-core/tests/qwen_recurrence_reference.rs)

Separate BF16 delta checks for conditioned core and unconditioned coda `in_proj_a` projections matched the reference exactly on three registered pass settings. A model-free check also validated the 64-layer stock and 96-layer three-visit schedules, with distinct cache slots. The isolated native bare-replay DLL compiled. The base converter dry run found the 64-layer Qwen3.5 text architecture and planned 866 tensors, about 54.6 GB. The converted control still needs a live load and frontier checks. These checks qualify individual adapter operations and the visit schedule. They do not qualify full-model logits.

The released v3.1 adapter is a separate trained control. Its configuration specifies a gated workspace on layers 24–39, rank-128 entry and mixer modules, rank-16 LoRA, and a trained maximum of four visits. The dense base is Qwen3.8-27B-FP8 at `c3a462cc3d38cf351f3b26cbd763469eeb74ef81`. The adapter revision is `121768407da1c98dc883dc5b2390cfaa06d234a3` and the reference plugin is pinned at `7c8cecca78e74cb7c4532446d1d1fbbae367efd9`. The local harness stages cold and incremental frontier captures and the same six held-out tasks for stock, bare replay, and trained two- and three-visit exits. The WSL vLLM installation selected CUDA and allocated a test tensor on the N1X GPU. The pinned weights and adapter are local. The stock reference initialized the GPU kernels but produced no answers. Its WSL cgroup spent over 90% of measured time under full memory pressure after vLLM planned a 32.6 GiB KV cache for a 4,096-token test. The supervised attempt was stopped after 554 seconds including the earlier setup retries. The next attempt stages an explicit 2 GiB KV budget and skips FlashInfer autotuning. No benchmark score or full-model logit comparison was obtained. The Rust LoopCD exit passed the reference checks at weight 0.15. The Rust loader prepared all 96 core LoRA projections for every supported visit count and all 72 coda projections. [Base artifact](https://huggingface.co/Qwen/Qwen3.8-27B-FP8/tree/c3a462cc3d38cf351f3b26cbd763469eeb74ef81) · [Adapter files](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B/tree/121768407da1c98dc883dc5b2390cfaa06d234a3/v3.1) · [Reference plugin](https://github.com/jasontitus/loopedqwen/tree/7c8cecca78e74cb7c4532446d1d1fbbae367efd9/vllm_looped_qwen38)

The native Windows ARM64 CUDA probe compared stock, two bare visits, and three bare visits. It used 43- and 2,593-token prefills, three teacher-forced decode steps, and a cold rebuild of each final frontier. The default loader tripped the host memory guard during upload. The direct-I/O retry passed the same guard. The first replay load surfaced one MTP tail block in the converted GGUF. The corrected replay counted 64 decoder layers and kept the MTP tail outside the forward path. Startup logs confirm 80 and 96 logical decoder layers for the two replay arms.

Both bare replay arms produced identical full-vocabulary logits to stock at each measured frontier. This is consistent with bare visits restarting from the same anchor and maintaining independent state. Cold vs incremental decode held the top token and measured KL of 0.00000275 at the short frontier and 0.00001025 at the long frontier in all three arms. The test took 115 seconds including retries. Raw vectors, logs, and the merged summary are in `scratch/n1x-loop-review/dense-reference/native/frontiers-{02,03}`.

The native backend workspace operators passed a two-row CPU and CUDA probe covering entry, cross-pass mixing, BF16 LoRA delta, and the LoopCD thinking mask. The Rust loader prepared GGML-ordered weights for two and three visits, with shared workspace matrices and logical-layer names for repeated core and shifted coda projections. The sidecars contain 422 and 648 tensors respectively. The native CUDA build linked the adapter loader and the trained workspace and LoRA graph paths.

The compact reference retry stayed above the Windows and guest memory floors. It scored stock 0/2 on GPQA, with one output cap, after 159.2 and 184.7 seconds. The aggregate budget expired during bare replay. None of the three replay arms produced a scored row. The complete attempt and retries took 19 minutes 31 seconds. This yields no matched quality comparison.

The full native trained probe completed all four two- and three-visit cases in 77.3 seconds, capturing 248,320 logits per frontier. Cold and incremental argmax agreed in each case. Their KL ranged from 0.00000168 to 0.00001240, near the stock control's range of 0.00000275 to 0.00001025. On the same cold frontiers, training shifted KL against stock by 0.1134–0.5699, while keeping the same top token. These results verify the adapter affects the native forward. Cross-runtime similarity still depends on the pinned FP8 reference comparison. Raw native captures are in `scratch/n1x-loop-review/dense-reference/native/trained-frontiers-01`.

The native three-visit LoopCD probe ran both fixed prefixes in 38.4 seconds. The prefill vectors before the specified thinking span were identical to plain trained replay. On the first active row, KL against plain trained replay was 0.000028 and 0.000415 on the short and long cases, respectively. Cold/incremental top tokens agreed on both. This gate exercises a predetermined span. Raw captures are in `scratch/n1x-loop-review/dense-reference/native/contrast-frontiers-01`.

The pinned FP8 reference captured stock and trained two- and three-visit logits on the same token frontiers in 187.7 seconds. All 18 top tokens agreed with native. Reference-to-native KL was 0.00033–0.00441 for stock, 0.00675–0.02784 for trained two visits, and 0.00559–0.02198 for trained three visits. The native artifact uses converted weights and a different backend. The trained arms exceed the observed stock drift, so top-token agreement alone does not qualify trained logit parity. Fixed captures and the comparison are in `scratch/n1x-loop-review/dense-reference/{frontiers-only,native/reference-versus-native.json}`.

The native Rust benchmark host drives a thin CUDA bridge. It opens the LoopCD mask at the prompt's thinking marker and closes it when generation emits the end marker or reaches the reasoning budget. That mask is supplied as a live graph input on each forward. A four-token trained LoopCD smoke run forced the closing marker after one reasoning token and emitted visible text. The native GPQA stock and bare controls emitted the same 1,024 tokens in 204.9 and 293.5 seconds respectively. Neither produced a scorable answer by the cap. The trained arms of that run were interrupted after finding the adapter layout error. Retained controls and the corrected trained arms use the same question and 768-token thinking budget.

The base GGUF converter tiles grouped gated-delta value heads. The first adapter upload kept upstream order, so the GDN input QKV tail and scalar A/B projections, and the GDN output projection input, were misaligned. Matching the base permutation reduced reference-to-native KL to 0.000126–0.002133 for two and three trained visits, below the stock path's measured maximum. All four trained native cases finished in 77.0 seconds. The comparison retained all 18 reference top-token matches, and the Rust test verifies the affected matrix axes against the pinned adapter. Forcing BF16 rounding at the recurrence boundaries improved six KL comparisons and worsened six. Mean KL changed from 0.000877 to 0.000856. The corrected layout control is retained for quality evaluation. Raw corrected vectors and the rounding probe are in `scratch/n1x-loop-review/dense-reference/native/{layout,seams}-frontiers-01`.

The corrected GPQA run uses native ARM64 `generate.exe` (SHA-256 `a243c69983ea168785a0269e3615e4ed85d69d7f9f2a5b46c8ce85e644788284`), `dense_probe.dll` (`70b1ae93319a39bff81a188f6e52ed20ec69d58c42dc0a4e869fccf2a9d76d6d`), and `llama.dll` (`15ac03b094087dd3bd164dde737ff5a21ef1d36c07c01d6476bc511f70359a33`). Its three-visit adapter sidecar is `4b0f81d959ada856ae8be60cb871d05c052427ac19eeb678b4723d77ceb17c15` (SHA-256). The retained controls and retry use the same Rust host, model, token IDs, reasoning budget, and output cap.

| GPQA arm | Request time | Result |
|---|---:|---|
| Stock | 204.90 s | Cap, no scorable answer |
| Bare three visits | 293.53 s | Same 1,024 tokens as stock |
| Trained three visits | 303.44 s | Cap, no scorable answer |
| Trained three visits with LoopCD | 303.02 s | Same 1,024 tokens as trained |

The corrected screen took 19 minutes 14 seconds including the retained controls. Neither pair distinguishes answer quality at this cap. Bare replay added 43% request time to the same output. The single matched trained pair differed in wall time by 0.42 seconds. Raw outputs are in `scratch/n1x-loop-review/dense-reference/native/{quality-01,quality-layout-01}`.

The live-mask follow-up used the corrected adapter and the same 43-token prefix and three-step continuation as the trained control. Logits before thinking were identical. The first active row changed by up to 0.0792 logits and KL was 0.00001074. Cold and incremental decode kept the same top token after the span. The live mask affected the distribution even though the GPQA greedy outputs matched. Raw vectors are in `scratch/n1x-loop-review/dense-reference/native/live-mask-01`.

## Standardized benchmark screens

Each screen uses matched prompts across stock, plain two-visit replay, and the same replay with LoopCD at weight 0.15. The table reports correct scored responses and, in parentheses, output-cap hits. A cap hit can produce a scorable answer. Missing rows are shown separately. The small draws screen configurations under a 20-minute limit.

| DeepSeek workload | Selected item IDs | Stock | Plain replay | LoopCD |
|---|---|---:|---:|---:|
| MATH-500 algebra, 1,024 output tokens | 1343, 2780, 2023 | 3/3 (0) | 3/3 (0) | 3/3 (0) |
| MATH-500 level five, 1,536 output tokens | 229, 427, 731 | 1/3 (2) | 1/3 (2) | 1/3 (2) |
| MATH-500 cap retry, 1,024 reasoning tokens | 229, 731 | 1/2 (1) | 1/2 (1) | 0/2 (2) |
| LiveBench Web of Lies v2, 1,536 output tokens | Seed 31801, sorted question IDs | 0/3 (3) | 0/3 (3) | 0/2 (2), one missing |
| GPQA Diamond, 1,024 reasoning and 1,536 output tokens | `recb2M22zaD3tL6Qc`, `recyrk6XBVwugG5u8` | 1/2 (0) | 0/2 (2) | 1/2 (0) |

The MATH-500 download was pinned at `6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be` and graded with Math-Verify 0.9.0. LiveBench used the pinned dataset and the upstream v2 scorer. GPQA used the pinned simple-evals prompt and extraction pattern. Its fresh LoopCD process matched the interrupted process's manifest and finished within the original benchmark limit. Per-request results and manifests are under `scratch/n1x-loop-review/{math500,livebench,gpqa}`. [MATH-500 dataset](https://huggingface.co/datasets/HuggingFaceH4/MATH-500/tree/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be) · [LiveBench dataset](https://huggingface.co/datasets/livebench/reasoning/tree/6fc6498a5dfba553f69f4413feabade1f1a2d384) · [LiveBench v2 scorer](https://github.com/LiveBench/LiveBench/blob/97747e5519c36b880ef415a474561e38f47b2131/v1/livebench/process_results/reasoning/web_of_lies_v2/utils.py) · [GPQA evaluator](https://github.com/openai/simple-evals/blob/652c89d0ca9df547706735883097e9537d40dc47/gpqa_eval.py)

### Flash Next LiveBench

The Flash Next and DeepSeek selector GPQA draws used the pinned upstream answer regex for final grading. Their generic runners recorded a raw correctness flag based on a bare final line, so that flag misses responses such as `Answer: C`. The graded rows, source checksums, and benchmark revision are in `gpqa-graded.json` under `scratch/n1x-loop-review/gpqa/{flash-next-01,selector-retry-01}`.

The Web of Lies v2 draw used seed 40139 and excluded the three DeepSeek items. Stock, layers 16–19 replay, and replay with LoopCD matched at 397 and 389 input tokens with zero cache reuse. The table preserves item order. Each item scored correct and ran to natural completion.

| Arm | Output tokens | Request wall |
|---|---:|---:|
| Stock | 1,212 / 1,034 | 51.67 s / 43.69 s |
| Plain replay | 1,034 / 1,034 | 46.90 s / 46.77 s |
| Replay with LoopCD | 1,328 / 1,034 | 59.69 s / 46.91 s |

The port-release retry retained both original stock rows and finished within the original 20-minute limit. The 178-token reduction on the first replay answer offset the higher time per output token on these two requests. LoopCD produced 294 more tokens than plain replay on that item with no scoring gain. Raw rows and manifests are under `scratch/n1x-loop-review/livebench/{qwen-01,qwen-recover-01}`.

The follow-up Flash Next GPQA Diamond screen drew five fresh questions with seed 50641. Stock and plain replay both scored 4/5 on the same four questions, with no cap hits and all correct responses under 120 seconds. Stock generated 4,954 tokens in 216.46 total request seconds. Replay generated 5,339 tokens in 249.81 seconds. Replay was slower on four of the five questions and saved 0.73 seconds on the one both missed. The screen took 10 minutes 30 seconds under the same 1,024-token reasoning budget and 1,536-token output cap. This draw did not reproduce the shorter-answer pattern seen on some LiveBench and RULER questions. Raw rows are in `scratch/n1x-loop-review/gpqa/flash-next-01`.

A second Flash Next GPQA batch froze six fresh questions with seed 730056 and reversed the arm order. Runtime hashes, the 1,024-token reasoning budget, and the 1,536-token output cap matched the first batch. The Windows AC guard stopped the first replay launch as the server became ready and stopped the retry during the first request. Both trips had more than 11 GiB of available host memory. Neither attempt produced a scored row. The frozen workload and guard logs are in `scratch/n1x-loop-review/gpqa/flash-next-02` and `flash-next-02-retry`.

The stock-first retry completed all six matched pairs on AC. After stock completed, replay launch briefly collided with the server releasing its port. Replay resumed with the stock rows retained and the same overall time budget. Stock scored 6/6 in 289.15 total request seconds. Replay scored 5/6 in 345.37 seconds and hit the 1,536-token cap without a scorable answer on the one discordant question. All correct answers arrived within 120 seconds. Active run time including startup and scoring was 13 minutes 8 seconds. Across both independent batches, stock scored 10/11 and replay 9/11, with zero fixes and one loss at the tested budget. Median paired request time increased by 7.85 seconds. Replay has not earned promotion to the launcher default on this evidence. Raw rows and pinned grading are in `scratch/n1x-loop-review/gpqa/flash-next-02-retry-02`.

A verifier-triggered Flash Next GPQA pilot drew five fresh questions with seed 730058. Stock answered all five correctly at a 1,536-token cap and 1,024-token thinking budget, so no retries ran. The pilot took 5 minutes 21 seconds. This batch cannot estimate corrections. The trigger uses the benchmark key offline and omits it from both retry prompts. The matched retry compares the same feedback at stock depth and with plain two-visit replay. Workload and results are in `scratch/n1x-loop-review/gpqa/flash-next-verifier-retry-01`.

The second verifier-triggered batch used seed 730060 for four fresh questions and retained one known miss as a separate calibration case. Stock first scored 2/4 on fresh items, with one wrong answer and one cap hit. Stock retry and two-visit replay retry each corrected the same fresh miss and selected the same wrong answer on the initially capped item. Both also corrected the calibration miss. Fresh retry request times totaled 87.93 seconds for stock and 97.69 seconds for replay, plus the same 108.82 seconds of initial work on the two triggered questions. The full batch took 12 minutes 18 seconds including startup. The matched retries show a gain from a second attempt on one fresh item and no additional gain from replay in this batch. The benchmark key supplied only the offline retry trigger. The workloads and paired rows are in `scratch/n1x-loop-review/gpqa/flash-next-verifier-retry-02`.

The DeepSeek plain-replay range follow-up drew two fresh GPQA items with seed 730061. It retained the development-selected 11-14 window and compared it with stock and the original 15-18 window. All arms used matched runtime and artifact manifests, identical prompts with no prefix reuse, a 1,024-token thinking budget, a 1,536-token output cap, and zero LoopCD weight. Stock scored 2/2 in 130.71 total request seconds. Both replay windows scored 1/2, in 199.59 seconds for 11-14 and 180.58 seconds for 15-18. The 11-14 replay capped on the second item, and the 15-18 replay stopped with an incorrect answer. The 9-minute 11-second screen did not reproduce the development advantage for 11-14. Two items leave the broader range comparison open. Results are in `scratch/n1x-loop-review/gpqa/deepseek-range-heldout-01`.

A separate Flash Next re-entry prototype kept the base frozen and added one bounded coefficient per residual stream at the boundary between visits. Each coefficient scales the delta from the first visit output back toward the original block input. All-zero coefficients use the bare replay path. The native ARM64 CUDA build passed, and zero coefficients reproduced the bare-replay token IDs and reported probabilities at three short frontiers. Nonzero coefficients changed the reported probabilities. The smoke took 4 minutes 12 seconds. This verifies the adapter can intervene at the selected boundary and does not qualify a trained weight set. The candidate DLL SHA-256 is `e19f9807aa98c483d0f26245cd3403e15b591c08a86f52f56441d7fec4bb7b4f`. Manifests and rows are in `scratch/n1x-loop-review/gpqa/flash-next-reentry-smoke-01`.

The re-entry fitting pilot used 36 generated training examples and 12 separate development examples, each with a verified multiple-choice answer. Two batches of matched loss perturbations fit the four residual coefficients while holding the base weights frozen. The loss was negative log probability of the correct letter under a one-letter grammar. Training loss went from 1.4960 to 1.4862 nats with 6/36 correct in both conditions. Development loss went from 1.3540 to 1.3109 with 3/12 versus 4/12 correct. The resulting adapter coefficients were [-0.02491596, -0.01314891, 0.01314891, 0.02491596]. The completed fit took 8 minutes 57 seconds. Two setup attempts failed before scoring due to a route mismatch and a grammar permitting a standalone space. The tiny synthetic direct-choice result does not establish a gain on full generated answers. Rows and fit metadata are in `scratch/n1x-loop-review/gpqa/flash-next-reentry-fit-03`.

The fitted Flash Next adapter then ran a frozen two-question GPQA draw, seed 730065, with the same 1,024-token thinking budget and 1,536-token output cap for all four arms. Stock, bare two-visit replay, fitted replay, and fitted replay with LoopCD each scored 1/2 and answered the same item correctly. All eight outputs stopped naturally. On the failed item, whose answer was B, the four arms respectively selected A, C, D, and C. Total request times were 105.18, 105.73, 119.90, and 112.97 seconds. Each arm used the same candidate binary and pinned workload. The batch took 12 minutes 39 seconds including startup and scoring. The synthetic development gain did not translate into a correction on these GPQA questions. Raw rows are in `scratch/n1x-loop-review/gpqa/flash-next-reentry-heldout-01`.

The same frozen adapter was tested on separate MATH-500 items `test/algebra/1275.json` and `test/precalculus/96.json` selected by seed 730069. With a 2,048-token output cap and 1,024-token thinking budget, stock, bare replay, fitted replay, and fitted replay plus LoopCD all finished naturally and scored 2/2 with Math-Verify. Total request times were 34.06, 36.03, 35.64, and 37.97 seconds respectively. The full comparison took 7 minutes 47 seconds including startup and scoring. Taken with the two fresh GPQA questions, the four arms tied 3/4 on the same items across both benchmarks. The fitted adapter has no demonstrated wrong-to-right improvement in these screens. Rows are in `scratch/n1x-loop-review/math500/flash-next-reentry-heldout-01`.

The DeepSeek range follow-up repeated the stock and two plain-replay controls on fresh MATH-500 algebra and number theory items (seed 730067), with a 2,048-token cap and 1,024-token thinking budget. Stock, 11-14 and 15-18 all scored 2/2 and finished naturally. Total request times were 35.17, 43.33 and 43.25 seconds respectively. Prompt lengths, binary identities and model shard manifests matched. The batch took 2 minutes 42 seconds. Across these math and GPQA pairs, stock scored 4/4 and both replay ranges 3/4, with no stock mistakes available to correct. This supports retaining stock on the tested workload while leaving range effects on harder tasks open. Rows are in `scratch/n1x-loop-review/math500/deepseek-range-heldout-01`.

The Flash Next retry verifier also screened fresh level-four or level-five MATH-500 items `test/intermediate_algebra/1994.json` and `test/counting_and_probability/870.json` (seed 730068). With 2,048 output tokens and a 1,024-token thinking budget, both stock answers finished naturally and passed Math-Verify in 42.57 and 51.09 request seconds. Neither triggered a retry. The batch took 2 minutes 54 seconds including startup and scoring. This verifies trigger behavior on correct boxed answers. The triggered accuracy comparison remains the two fresh GPQA failures, on which both retry arms corrected the same item. Results are in `scratch/n1x-loop-review/math500/flash-next-verifier-retry-01`.

A harder Flash Next verifier batch used three fresh level-five MATH-500 questions (seed 730070) with a 2,048-token output cap and 1,024-token thinking budget. All stock answers finished naturally and passed Math-Verify. Request times were 21.17, 50.14, and 54.00 seconds. No retry triggered. The batch took 3 minutes 29 seconds including startup and scoring. This is another first-attempt success check and adds no paired correction evidence. Results are in `scratch/n1x-loop-review/math500/flash-next-verifier-retry-02`.

### RULER variable tracking

The Flash Next screen used the pinned four-hop generator and scorer at two items per context length. Prompts were delivered as chat user messages with thinking disabled and without the generator's assistant prefill. Stock hit the initial 30-token cap on all items, and the first replay process failed to bind after stock. The matched retry waited for port release, used a 17,408-token slot and 256 output tokens, and retained the same prompts. The original attempt and retry together took about 12 minutes 19 seconds.

| Arm | Full coverage | Output-cap hits | Total output tokens | Total prefill | Total request wall |
|---|---:|---:|---:|---:|---:|
| Stock | 6/6 | 1 | 1,460 | 55.56 s | 119.48 s |
| Plain replay 16–19 | 6/6 | 2 | 1,036 | 60.48 s | 109.99 s |
| Replay with LoopCD | 6/6 | 2 | 1,036 | 60.75 s | 109.72 s |

All cap hits included all five target names. The server recorded the same rendered lengths across arms at 4,032, 8,132–8,136, and 16,307 tokens with zero reuse or truncation. The 4K pair accounts for the total wall-time advantage. Each replay answer used 47 tokens at that length versus 244 for each stock answer. At 16K both replay arms were slower on both items and added roughly 9–10% to prefill. LoopCD changed the visible response on one 8K item without changing its score. Raw inputs and results are in `scratch/n1x-loop-review/ruler`. [Pinned RULER source](https://github.com/NVIDIA/RULER/tree/db43f92ff634bbce1c33d1fb15858aec4bba509a)

A 4K reproduction used the two original prompts and identical runtime hashes. Stock and plain replay returned all five names on both items. Stock again used 244 output tokens per item and replay 47. Request times were 14.85 and 14.37 seconds for stock, and 6.90 and 6.53 seconds for replay. The repeat took 3 minutes 21 seconds. Two fresh prompts drawn with seed 730057 also scored full coverage for both arms, but stock generated 256 and 251 tokens versus 256 on both replay requests. Replay was slower on both fresh items (16.43 and 15.94 seconds versus 15.46 and 14.56). All capped responses already contained the five required names. The fresh screen took 3 minutes 40 seconds. The shorter outputs reproduce on the original prompts and did not carry over to the fresh pair. Results are in `scratch/n1x-loop-review/ruler/{reproduction-4k-01,fresh-4k-01}`.

### Conditional expert count

A matched native run kept the six-expert prefix identical in both arms and applied the 80% router-mass rule only at the scored token frontier in repeat layers 19–22. Argmax stayed the same in all six pairs. The held-out target's negative log likelihood increased by 0.6708, 0.1802, and 0.2098 nats at 512 tokens and by 0.0361, 0.2188, and 0.1292 nats at 4,096 tokens. The screen finished in 4 minutes 15 seconds. This isolates a quality cost for the tested rule. Deployment speed would require a separate run with expert dispatch skipped on eligible tokens. Matched rows are in `scratch/n1x-loop-review/selector-reuse/expert-frontier-summary.json`.

### VarLoop adaptive depth

The native CUDA screen stages two GPQA questions with 166 and 206 prompt tokens. Both prompts were checked byte for byte against the pinned tokenizer's official template with reasoning effort set to none. The verified 27.8 GB Q8_0 checkpoint uses 24 physical blocks, repeats layers 6–17, and declares three visits by default. Its SHA-256 is `8f9b322614b7c8f528fd8a848515474cd3e10a22e157771fa981b7c70dc751fb`. The comparison stages that default, fixed two and four visits, and an adaptive arm that starts at four and drops to two when the previous top-two logit margin reaches 1.0. The adaptive arm keeps every history it can still read contiguous. The fixed output span lets the harness report actual core visits separately from visits through the first EOS. Scoring uses text through that EOS.

The original CUDA run stopped at the Windows host memory guard after 21 seconds during its first load. The retry applied the existing mapped-weight working-set limit, kept the same watchdog, and completed all eight cases in 454 seconds. Each response hit the 128-token cap without a scorable answer.

| Arm | Total prefill | Total decode | Core visits summed over tokens |
|---|---:|---:|---:|
| Default three | 38.84 s | 36.82 s | 1,878 |
| Fixed two | 26.24 s | 25.71 s | 1,252 |
| Fixed four | 48.22 s | 44.48 s | 2,504 |
| Adaptive four to two | 47.72 s | 25.73 s | 1,996 |

The margin rule selected two visits on the first decode step of both prompts. Its decode timing tracked fixed two. Its extra prefill reduced the full compute advantage over default three to 2.9% on these capped rows, even though it executed 6.3% more core visits. The 768-token retry targeted the first question. Default three and fixed two both reached the correct answer and ran to the cap without EOS. Their wall times including startup were 212.90 and 161.56 seconds, respectively. Adaptive took 164.82 seconds and also dropped to two visits before the first decode step. It hit the cap without a scorable answer. Adaptive used 2,198 core visits versus 1,866 for fixed two. Fixed four reached the remaining wall-clock deadline without a row. The initial load, 128-token screen, larger-cap retry and interrupted launch totaled 19 minutes 42 seconds. The final CPU and CUDA fixture passed for both F32 and Q8_0 at one, three, and five visits. Raw timings and depth traces are in `scratch/n1x-loop-review/varloop-standard/screen-{02,03,04}`.

### Fresh VarLoop depth comparison

The 512-token development question produced no scorable answer at either depth. The held-out screen therefore used 768 output tokens on two fresh GPQA questions selected with seed 611023, alternating arm order. Both depths capped on the 548-token prompt. Fixed two took 267.27 seconds versus 358.96 for fixed three. On the 192-token prompt, fixed three answered correctly before EOS. Fixed two capped without a scorable answer. The fixed-length processes took 225.98 and 167.33 seconds respectively, including startup. The screen took 16 minutes 59.5 seconds. The third visit recovered one answer within the tested cap, so the earlier single-item tie does not establish quality parity. Raw manifests and outputs are in `scratch/n1x-loop-review/followup/varloop-held-out`.

### Qwen short-reasoning GPQA retry

Stock and trained replay with LoopCD both hit the 384-token output cap on the development question after closing the reasoning channel. The held-out comparison used a 128-token thinking budget and a 512-token output cap on a fresh question. All four arms closed thinking and reached the output cap without a correct scored answer. Request times were 100.49 seconds for stock, 146.91 for bare replay, 153.04 for trained replay, and 152.48 for trained replay with LoopCD. The held-out screen took 10 minutes 3 seconds. This measures completion within the selected budget and leaves eventual answer quality open. Raw traces are in `scratch/n1x-loop-review/followup/qwen-held-out`.


The same Qwen question (`recaXdGn3FAIkxLGM`) was requalified at a 1,024-token cap with the same 128-token thinking budget. All four arms stopped naturally, but all answered incorrectly (gold A): stock and bare three-visit replay selected B, while trained three-visit replay with and without LoopCD selected D. Stock used 594 output tokens in 117.24 request seconds; bare replay used 594 in 169.60 seconds; trained replay used 940 in 281.31 seconds; and trained replay with LoopCD used 867 in 257.36 seconds. Startup is excluded from request times. The stock/LoopCD and bare/trained pairs ran separately in 6 minutes 41 seconds and 7 minutes 56 seconds, including startup. These are targeted retries of one previously capped question, not a fresh accuracy estimate. Raw prompts and responses are in `scratch/n1x-loop-review/followup/qwen-retry-1024-{stock-cd,bare-trained}`.


A fresh held-out Qwen question (`recclFbsjbaiVVnnV`) used the same 128-token thinking budget and the 1,024-token cap selected after the retry. All four arms answered correctly and stopped naturally. Stock generated 659 tokens in 129.91 request seconds; bare three-visit replay generated 659 in 188.54 seconds; trained replay generated 676 in 201.14 seconds; and trained replay with LoopCD generated 675 in 203.12 seconds. All missed the 120-second deadline. Request times exclude startup; the four-arm screen ran in reverse order from the previous held-out screen and took 12 minutes 54 seconds including startup. This is one fresh item, not a general quality estimate. The workload and results are in `scratch/n1x-loop-review/followup/qwen-fresh-1024-01`.


A separate matched-depth check on `recclFbsjbaiVVnnV` tested the corrected two-visit adapter, with bare two-visit replay as control and the same prompt and budget. All three stopped naturally and answered correctly. Bare replay generated 659 tokens in 159.04 request seconds; trained replay generated 728 in 180.50 seconds; trained replay with LoopCD generated 741 in 184.41 seconds. Request times exclude startup; none met 120 seconds. The screen took 9 minutes 21 seconds including startup. The three-visit and stock controls were measured in the preceding separate run, so timings are not a paired repeat. One question cannot establish a general accuracy or performance ranking. Results are in `scratch/n1x-loop-review/followup/qwen-fresh-1024-t2-01`.


The previously missed question `recaXdGn3FAIkxLGM` also received the matched two-visit check. All three variants stopped naturally and missed gold A: bare replay selected B in 594 tokens and 143.87 request seconds, trained replay selected C in 856 tokens and 212.81 seconds, and trained replay with LoopCD selected D in 851 tokens and 210.76 seconds. Request times exclude startup and all exceeded 120 seconds. The three-arm retry took 10 minutes 4 seconds including startup. This requalifies one adverse result, rather than excluding any variant generally. Results are in `scratch/n1x-loop-review/followup/qwen-retry-1024-t2-01`.


A fresh dense-Qwen MATH-500 screen used seed 730054, the pinned dataset, a previously unused level-two or level-three item `test/prealgebra/1252.json`, 128 thinking tokens, and a 1,024-token output cap. Stock, bare two-visit replay, trained two-visit replay, and trained replay with LoopCD all answered correctly and stopped naturally within 120 seconds. Stock generated 250 tokens in 49.46 request seconds; bare replay generated 250 in 60.62 seconds; trained replay generated 333 in 82.71 seconds; and trained replay with LoopCD generated 333 in 83.35 seconds. Request times exclude startup. The four-arm screen took 5 minutes 27 seconds including startup and Math-Verify scoring. The scorer passed its positive and negative sanity checks. One item cannot establish a general quality ranking. The pinned workload, outputs, and scored results are in `scratch/n1x-loop-review/math500/qwen-dense-t2-01`.


A harder fresh dense-Qwen MATH-500 screen used seed 730055 and level-four-or-five item `test/intermediate_algebra/90.json`, the same 128-token thinking budget and a 1,024-token cap. Trained two-visit replay with LoopCD answered correctly and stopped naturally in 983 tokens and 243.26 request seconds. Trained replay without LoopCD stopped with an incorrect boxed answer in 999 tokens and 248.01 seconds. Stock and bare two-visit replay both hit the cap without a correct scored answer, in 204.88 and 249.71 seconds. None met 120 seconds. The four-arm screen took 16 minutes 37 seconds including startup and scoring.

A separate reverse-order retry raised the stock and bare replay cap to 1,152 tokens. Both again hit the cap without a correct boxed answer, taking 226.64 and 278.31 request seconds. Both visible outputs contained the correct sum, but continued reasoning without a scorable final answer; eventual completion remains unknown. The retry took 8 minutes 50 seconds. The LoopCD outcome is a promising single-item difference against trained replay, not a general quality result. Raw workloads, outputs and scores are in `scratch/n1x-loop-review/math500/qwen-dense-hard-t2-01` and `qwen-dense-hard-t2-retry-01`.


Further matched baseline retries on the same harder item raised the cap to 1,536 and then 1,792 tokens, alternating arm order. Stock and bare replay hit both caps without a correct boxed answer: at 1,536 they took 302.34 and 370.06 request seconds; at 1,792 they took 353.51 and 432.29 seconds. Their text contained the correct sum and began a final explanation, but neither completed it within the tested cap. Eventual completion remains unresolved. The paired screens took 11 minutes 37 seconds and 13 minutes 31 seconds including startup and scoring. Results are in `scratch/n1x-loop-review/math500/qwen-dense-hard-t2-retry-{1536,1792}-01`.


A 2,048-token retry was interrupted during the bare-replay arm when the evaluation shifted to broader coverage. Before interruption, stock answered the same item correctly and stopped naturally after 1,971 tokens in 389.43 request seconds. The bare result is incomplete; no matched comparison was completed. Partial logs and the prompt are in `scratch/n1x-loop-review/math500/qwen-dense-hard-t2-retry-2048-01`.

A reverse-order reproduction of the dense Qwen MATH-500 result used the byte-identical workload at a 1,024-token cap. The same trained two-visit adapter produced the correct boxed 898 with LoopCD and incorrect boxed 1006 without it. Both completed naturally and each generated exactly the same token sequence as in its original run (983 and 999 tokens, respectively). Request time was 246.16 seconds for each arm, and the pair took 8 minutes 40 seconds including startup and scoring. This confirms the wrong-to-right change on the original item. Results are in `scratch/n1x-loop-review/math500/qwen-dense-hard-t2-reproduction-01`.

A fresh dense-Qwen LoopCD follow-up froze MATH-500 item `test/counting_and_probability/339.json` (seed 730071) with a 1,536-token output cap and 128-token thinking budget. Both trained two-visit arms finished naturally with the same correct 511-token output, byte for byte in the generated token-ID logs. LoopCD took 127.43 request seconds versus 126.28 without it. Neither met 120 seconds. The matched screen took 4 minutes 41 seconds including scoring and startup. This adds a tied fresh item to the reproduced wrong-to-right result on the earlier algebra problem. Rows are in `scratch/n1x-loop-review/math500/qwen-dense-loopcd-confirm-01`.

The second fresh dense-Qwen follow-up used seed 730072 for `test/intermediate_algebra/279.json` and `test/number_theory/753.json`, matched trained two-visit arms, a 1,024-token cap, a 128-token thinking budget, and reversed arm order across items. Both arms stopped naturally with the same correct token sequence on each item (612 and 550 tokens). Request times without and with LoopCD were 152.58 and 151.56 seconds on algebra and 136.05 and 135.77 seconds on number theory. The batch took 10 minutes 30 seconds including startup and scoring. Together with the earlier matched dense MATH-500 screens, counting the reproduced algebra correction once, LoopCD scored 5/5 versus 4/5 without it. The only changed correctness result is the original reproduced correction. This small result motivates research and leaves the overall quality gain uncertain. Rows and token logs are in `scratch/n1x-loop-review/math500/qwen-dense-loopcd-confirm-02`.

A December 3 version check compared the local dense Qwen exit with the paper-style fixed Hidden equation on the same isolated ARM64 CUDA build (DLL SHA-256 `a9e66191de9090981197d0e26688d29f576971787f6d9c4237cc48a73b783893`). Both used the same trained two-visit adapter, first-visit reference, 0.15 strength, 128-token thinking budget, and 1,024-token output cap. The paper-style arm applied extrapolation at every position without RMS matching or a thinking mask. Both exits reproduced the correct 898 and the exact prior 983-token sequence on the known witness in 244.27 seconds (paper-style) and 242.62 seconds (local). Both reached the cap on the fresh seed 730073 algebra item `test/intermediate_algebra/960.json` without a correct boxed answer, also with identical generated token IDs. They took 252.05 and 251.88 request seconds respectively. The matched screen took 17 minutes 33 seconds. The reproduced correction does not require the local RMS and thinking-gate additions on this item. The fresh capped pair cannot rank the variants by eventual accuracy. Outputs and manifest are in `scratch/n1x-loop-review/math500/qwen-dense-loopcd-paper-01`. [Paper equation and reference options](https://arxiv.org/html/2610.02185v1#S3).

### VarLoop margin calibration retry

Four-visit prefill produced first-token margins of 14.16 and 16.60 on the two development prompts. The midpoint threshold of 15.38 would make those prompts exit at different times. On both held-out prompts, the margin exceeded the threshold immediately, and neither run used four visits on a decode step. At 768 output tokens both adaptive and fixed two capped without a scorable answer. Adaptive took 311.85 and 178.10 seconds, versus 264.75 and 170.10 for fixed two. Adaptive took 12.7% longer in total. The held-out comparison took 15 minutes 24.8 seconds. This threshold did not produce input-dependent depth on the held-out draw. Raw traces are in `scratch/n1x-loop-review/followup/{adaptive-dev,adaptive-held-out}`.

### VarLoop MATH-500 continuation

The operator reported that Eco mode had lowered clocks during earlier work and switched the host to boost mode during the first natural-completion run. Historical timings on this host lack power-mode records and should not be compared as stable absolute rates. The mixed-mode run remains valid as a record of its token outputs and scores.

With boost enabled, two fresh-process runs used the same two MATH-500 items, a 768-token cap, stopping at model EOS, and reversed arm order. All outputs were correct and reached EOS. On algebra item 425, two visits generated 202 tokens in 44.04–44.14 seconds, three generated 186 in 49.43–49.74 seconds, and adaptive generated 202 in 46.63–46.87 seconds. On intermediate algebra item 1572, two visits generated 515 tokens in 97.83 seconds, three generated 353 in 87.39–87.52 seconds, and adaptive generated 459 in 93.53–93.59 seconds. Times include model startup. Adaptive used the 15.38 margin, four prefill visits, and two visits for every decode step. GPU samples at at least 30% utilization in the first run averaged 2,531–2,544 MHz across arms, with a 2,431–2,567 MHz range. Each screen took about 7 minutes. This small draw demonstrates how answer length can offset per-token speed. Raw logs and clock samples are in `scratch/n1x-loop-review/math500/varloop-boost-{01,02}`.

A subsequent boost-mode GPQA draw used two fresh questions, seed 730045, the pinned multiple-choice prompt, and a 768-token cap. Every arm hit the cap without a scorable answer. On the first item, two, three, and adaptive visits took 153.99, 197.28, and 160.24 seconds including startup. On the second they took 193.34, 253.40, and 207.63 seconds. The six-arm screen took 19 minutes 26 seconds. An initial launch with conflicting answer instructions was stopped before it produced a row. The corrected draw and raw traces are in `scratch/n1x-loop-review/gpqa/varloop-boost-02`.

A one-versus-three visit GPQA draw used two fresh questions, seed 730051, the pinned prompt, alternating order, and a 1,024-token cap. All four responses reached the cap without a scorable answer. On the first item, one and three visits took 174.63 and 351.32 seconds including startup. On the second they took 165.19 and 324.34 seconds. The screen took 16 minutes 55 seconds. The approximately halved wall time applies to these equal-length capped outputs. Accuracy beyond the cap remains open. The graded rows, manifests, and clock samples are in `scratch/n1x-loop-review/gpqa/varloop-one-vs-three-01`.

The matched retry of the first GPQA item raised the cap to 1,536. Both depths answered correctly and reached EOS. One visit generated 1,259 tokens in 216.88 seconds, and three visits generated 1,427 tokens in 503.30 seconds, including startup. Neither met the 120-second serving deadline. The screen took 12 minutes. Results and clock samples are in `scratch/n1x-loop-review/gpqa/varloop-one-vs-three-retry-01`.

The second GPQA item also received a matched 1,536-token retry, reversing the run order. Both depths reached the cap without a scorable answer. One visit took 266.83 seconds and three took 533.40 seconds, including startup. The screen took 13 minutes 20 seconds. Eventual answer quality remains unresolved. Results are in `scratch/n1x-loop-review/gpqa/varloop-one-vs-three-retry-02`.

An eight-question fresh GPQA screen used direct first-token choice likelihoods at the same rendered prompt frontier. One visit selected the correct option on 3/8 questions and three visits on 4/8. Both chose option A on six and seven questions respectively. The sole correct-versus-incorrect difference was item `recIOlKBsOeEcgkA1`. Rotating its four answer positions preserved the result: three visits selected the correct answer in all four positions, and one visit selected the same incorrect answer in all four. Two visits selected the correct answer in one of four positions. These four rotations are checks on one question. The first-token protocol tests direct selection without a generated explanation. The fresh screen took 11 minutes 57 seconds, the one/three rotation check 6 minutes 53 seconds, and the two-visit check 3 minutes 24 seconds. Manifests, candidate token IDs, logits, and results are in `scratch/n1x-loop-review/gpqa/varloop-choice-01`, `varloop-choice-order-01`, and `varloop-choice-order-t2-01`.

Normal generation requalified that same question using the pinned prompt and a 1,536-token cap. Three visits answered correctly and reached EOS after 1,250 tokens in 477.25 seconds. One visit reached the cap without a scorable answer in 290.92 seconds. A separate two-visit run emitted the correct answer and then reached the cap in 442.41 seconds. Times include model startup, and the time at which the two-visit answer appeared was not captured. None of the runs met the 120-second serving deadline. Raw traces are in `scratch/n1x-loop-review/gpqa/varloop-choice-generation-01` and `varloop-choice-generation-t2-01`.


A second fresh eight-question direct-choice GPQA draw used seed 730053 and the same frontier protocol. One visit scored 2/8 and three visits 3/8: two questions favored three visits, one favored one, and five had matching correctness. Both depths selected A on five questions. The screen took 11 minutes 10 seconds, including startup. These small, position-sensitive samples do not establish a general quality ranking. Results and logits are in `scratch/n1x-loop-review/gpqa/varloop-choice-02`.

Answer-order checks requalified two questions from that draw. On `recINGR1z01Fh1Z3A`, which originally favored three visits, one visit selected the correct answer in 1/4 rotations and three visits in 3/4; both missed the correct answer at C. On `recI1ls9OXdxatHQn`, which originally favored one visit by a narrow logit margin, both depths scored 1/4 rotations. Each set of rotations tests one question, not four independent questions. The checks took 5 minutes 59 seconds and 5 minutes 49 seconds. Results are in `scratch/n1x-loop-review/gpqa/varloop-choice-order-new-{three,one}-01`.

Normal generation requalified `recINGR1z01Fh1Z3A` with the original answer order and a 1,536-token cap. Three visits produced the correct final answer and EOS in 859 tokens and 297.66 seconds. One visit reached the cap in 281.46 seconds without a scorable final answer; its reasoning named the correct choice and its final explanation had started. Neither met the 120-second serving deadline. The paired screen took 9 minutes 39 seconds. Results are in `scratch/n1x-loop-review/gpqa/varloop-choice-generation-new-three-01`.

A one-visit retry raised that item's cap to 1,664. It produced the correct final answer and EOS after 1,544 tokens in 283.87 seconds: eight tokens beyond the earlier cap. Thus both depths completed correctly on this item, with the one-visit retry 13.79 seconds faster including startup. This is one question, and the runs are not a general speed or accuracy estimate. The retry took 4 minutes 44 seconds; results are in `scratch/n1x-loop-review/gpqa/varloop-choice-generation-new-three-one-retry-01`.


Normal generation requalified `recI1ls9OXdxatHQn` with its original answer order and a 1,536-token cap. Both depths answered correctly and stopped at EOS. One visit used 817 tokens and took 140.76 seconds; three visits used 894 tokens and took 307.75 seconds, including startup. Neither met the 120-second deadline. The matched screen ran in reverse depth order and took 7 minutes 29 seconds. The direct-choice difference did not carry over to these full answers. Results are in `scratch/n1x-loop-review/gpqa/varloop-choice-generation-new-one-01`.


Separate two-visit requalification runs used the same prompts and 1,536-token cap on both questions. Both completed correctly with EOS. For `recINGR1z01Fh1Z3A`, two visits generated 1,175 tokens in 316.78 seconds; three visits previously took 297.66 seconds, and one visit completed in 283.87 seconds only after its cap was raised to 1,664. For `recI1ls9OXdxatHQn`, two visits generated 865 tokens in 223.09 seconds, between one visit at 140.76 and three at 307.75 seconds. Each time includes startup. Both runs exceeded 120 seconds and took 5 minutes 17 seconds and 3 minutes 43 seconds respectively. All three depths eventually solved these two questions; the separate runs and tiny sample do not establish a general ranking. Results are in `scratch/n1x-loop-review/gpqa/varloop-choice-generation-new-{three,one}-t2-01`.

A split-depth VarLoop screen used seed 730059, two fresh MATH-500 questions, a 640-token cap, and natural EOS stopping. The split arm selected the first token with one visit, then opened a three-visit session and built its complete history from the prompt and that token. Fixed one, fixed three, and split answered item `test/precalculus/819.json` correctly in 41.39, 64.90, and 92.22 seconds. All reached the cap without a scored answer on `test/counting_and_probability/10.json`, in 80.65, 149.28, and 173.87 seconds. Times include process startup and, for split, both loads and the full backfill. All arms selected the same first token, a chat framing marker. The split output matched fixed three token for token on both items. Exact causal backfill worked but added time and yielded no quality signal at this boundary. The full screen took 10 minutes 6 seconds including scoring. Results are in `scratch/n1x-loop-review/math500/varloop-split-depth-01`.

A second split-depth screen supplied the model and thinking markers as part of the same prompt for all arms. Depth then selected a substantive first reasoning token. The seed 730066 draw covered `test/intermediate_algebra/1300.json` and `test/algebra/524.json`. One, three, and split visits all finished correctly. Each depth chose the same first reasoning token and split matched the full fixed-three output on both items. The two-process split added 27.05 and 25.84 wall seconds over three visits. The extra measured inference time after subtracting startup was about 4.68 and 1.96 seconds. The full screen took 8 minutes 15 seconds. Logs and rows are in `scratch/n1x-loop-review/math500/varloop-split-content-01`.

The native runner repeated the same two prompts using `--passes 3 --prefill-passes 1`. It retained the weight owner and rebuilt the full-depth attention and convolution histories in place before continuing. The new CPU and CUDA fixture matched independent full-depth continuation from the shallow first token. On the real checkpoint, both split outputs matched both the two-process split and fixed-three outputs token for token, with all answers correct. For the two prompts, split versus fixed-three wall times were 121.50 versus 125.50 seconds and 46.60 versus 44.09 seconds. Startup varied between processes. Summed prefill, rebuild, and decode timings were 99.05 versus 95.59 seconds and 23.71 versus 21.28 seconds, adding 3.46 and 2.43 seconds of measured inference. The screen took 5 minutes 40 seconds. Logs and rows are in `scratch/n1x-loop-review/math500/varloop-split-resident-01`.

A fresh boost-mode MATH-500 draw with seed 730046 used two further level-two or level-three algebra items, the same 768-token cap, and EOS stopping. All six arms answered correctly and ended naturally. Two visits took 49.04 and 43.94 seconds, three took 56.47 and 52.36, and adaptive took 52.72 and 46.49, including startup. Each adaptive output matched the corresponding two-visit output length. The screen took 5 minutes 1 second. These two items and the prior two EOS items are too few to resolve overall quality differences. Raw outputs, grades, and clock samples are in `scratch/n1x-loop-review/math500/varloop-natural-02`.

A fresh seed 730049 draw compared one, two, and three visits on two level-two or level-three MATH-500 items, with alternating order and the same EOS and 768-token cap. All six answers were correct and ended naturally. For geometry item 802, one, two, and three visits took 39.51, 51.20, and 64.00 seconds including startup. For counting item 389 they took 37.58, 46.71, and 72.93 seconds. The screen took 5 minutes 12 seconds. One visit is a candidate for further evaluation, with accuracy across two easy items insufficient to establish a general quality tradeoff. Outputs and clock samples are in `scratch/n1x-loop-review/math500/varloop-one-visit-01`.

A requalification draw used seed 730050 and two fresh level-four or level-five items. Every depth answered algebra item 101 correctly and ended naturally. One, two, and three visits took 39.93, 53.01, and 62.36 seconds respectively. Each depth capped without a correct scored answer on precalculus item 323, taking 113.56, 165.38, and 218.43 seconds. The screen took 10 minutes 53 seconds. One visit remains a candidate, and eventual accuracy on the capped item remains unresolved. Raw results and clock samples are in `scratch/n1x-loop-review/math500/varloop-one-visit-hard-01`.

The matched retry on item 323 increased the cap to 1,024 tokens. All three depths reached the cap without a correct scored answer. One, two, and three visits took 159.15, 235.69, and 312.08 seconds. The retry took 11 minutes 47 seconds. Raw traces are in `scratch/n1x-loop-review/math500/varloop-one-visit-retry-01`.

A harder fresh MATH-500 draw used seed 730047 and two level-four or level-five items. All three settings capped without a correct scored answer on geometry item 711. They answered prealgebra item 153 correctly and reached EOS. Two, three, and adaptive visits took 53.38, 62.00, and 60.10 seconds on the solved item. On the capped item they took 144.91, 189.80, and 148.33 seconds. The screen took 10 minutes 59 seconds. Raw results are in `scratch/n1x-loop-review/math500/varloop-hard-01`.

A second harder draw used seed 730048 and fixed two, three, and four visits, without adaptive depth. All three answered algebra item 1072 correctly and stopped at EOS. They took 102.57, 126.52, and 179.87 seconds respectively, including startup. All three capped without a scored answer on algebra item 733, taking 192.93, 255.56, and 318.99 seconds. The screen took 19 minutes 36 seconds. Four visits showed no scored improvement on these two items. Raw results and clock samples are in `scratch/n1x-loop-review/math500/varloop-fixed-depth-01`.

The matched requalification of item 733 raised the output cap to 1,024. All three depths again capped without a correct scored answer. Two, three, and four visits took 265.83, 354.92, and 439.34 seconds including startup. The retry took 17 minutes 40 seconds. Results remain inconclusive about eventual answer quality. Raw outputs are in `scratch/n1x-loop-review/math500/varloop-fixed-depth-retry-01`.

Two fresh screens used the pinned MATH-500 dataset, two and three visits, a 512-token cap, and alternating arm order. A seeded draw selected five previously unused level-two and level-three items. Both depths answered two items correctly and reached EOS. Both reached the cap without a correct scored answer on the other three. Math-Verify 0.9.0 graded the visible answer before EOS, including answers emitted before a cap.

The screens took 7 minutes 14 seconds and 13 minutes 50 seconds. The CLI generated a fixed 512 tokens per process even when EOS appeared earlier. Therefore process wall time includes work after EOS and is not time to answer or natural-completion latency. Model, prompts, outputs, EOS positions, timing logs, and graded rows are in `scratch/n1x-loop-review/math500/varloop-fresh-{01,02}`.

[Review procedure and requalification rules](../../../loop-review.md)
