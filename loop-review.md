# Layer-loop review on N1X

Select looping candidates for standardized reasoning benchmarks and use local N1X runs to screen for serving regressions. The local targets are DeepSeek-V4.1-Flash-1017 UD-IQ2_XXS and Qwen3.8-Flash-Next W4A16 AutoRound.

[November 30 requalification evidence](docs/evidence/experiments/n1x-layer-loop-2026-11-30.md)

On the six-task N1X smoke test, both stock models tied their best loop variant at **5/6 correct within 120 seconds** and had the lowest total request time. DeepSeek with two visits plus LoopCD was the only DeepSeek arm to solve all six at 2,048 tokens, with two answers arriving after the deadline. Stock is the provisional serving default. Overall reasoning accuracy remains inconclusive.

## Start here

The local reasoning tasks, including the newly generated short and long sets, are smoke tests for serving, scoring, and failure modes. Use standardized evaluations to rank candidates for reasoning quality.

### Serving decision

Use stock inference for the N1X serving profiles. The completed comparisons did not establish a repeatable accuracy or latency gain that justifies deploying layer replay or LoopCD. The dense Qwen correction reproduced on one problem. Broader matched screens did not establish a quality improvement. Keep the diagnostics and results for reference.

Where the caller has an independent verifier, allow one stock retry after a failed check and account for both attempts.

### LoopCD version and applicability

As checked December 3, 2026, Apple's LoopCD paper lists one revision, v1 from October 1. The paper defines fixed Hidden guidance and fixed or adaptive Logits guidance. Hidden extrapolates the final residual away from a reference visit before a single coda and head. Logits runs a separate readout for the reference visit. Adaptive Logits scales the strength by one minus the unguided top-two probability gap. With a stateful coda, a faithful reference readout needs its own history across tokens. [Apple paper](https://arxiv.org/abs/2610.02185) · [Merged Inkling MLX implementation](https://github.com/ddalcu/mlx-serve/pull/1348)

A different paper by Yu et al. also calls its method LoopCD. It uses loop-wise logit contrast with a plausibility filter. Treat these as two research methods, with their own settings and reference choice. [EMNLP paper](https://aclanthology.org/2026.emnlp-main.1367/)

The local dense Qwen tests used a fixed strength of 0.15, the preceding visit, RMS matching and a thinking-only mask. At two visits the preceding visit is the first visit. Flash Next's fixed Hidden experiment instead used RMS matching over four residual streams. The local DeepSeek experiment applied a fixed extrapolation to its full hyper-connection stream. These are scoped Hidden experiments. Research results for adaptive Logits require their own validation.

The December 1 trained Flash Next release is a stronger candidate than another bare four-layer replay sweep. Its pinned v3.1 checkpoint repeats physical layers 16–31, includes trained entry and mixing, router and coda LoRA, and uses two visits by default. The checkpoint config sets LoopCD to zero. Its author-reported 46/50 versus 40/50 GPQA result is evidence for the trained configuration and gives no isolated LoopCD effect. The native pilot's four-layer, four-coefficient adapter cannot load this sidecar. Qualify the new trained artifact on the existing base before isolating an optional contrastive exit. [Flash Next release and scorecard](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-Flash-Next) · [Pinned checkpoint config](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-Flash-Next/blob/e494c4da2b1461e128e3034f1a006148dbd50d9f/ckpt_final.json)

The December 1 DeepSeek adapter targets layers 24–35, a separate trained configuration from the local 15–18 and 11–14 replays. In the author's matched-depth MXFP4 run, two visits scored 28/33 without LoopCD and 27/33 with it. The reported low-bit gain compares stock against a combined trained recurrence and LoopCD configuration. It does not isolate the exit. [DeepSeek paired scorecard](https://blog.tiltastech.com/projects/looped-deepseek-v41-recurrent-depth/)

The paper-style Hidden exit reproduced the known dense Qwen correction and gave identical tokens to the local exit on both matched prompts. The fresh item reached the cap in both arms. If research resumes, the published trained Flash Next adapter is the strongest remaining candidate for native parity. Its unguided exit gives a baseline for measuring the effect of Hidden guidance at the same depth. [Local version comparison and evidence](docs/evidence/experiments/n1x-layer-loop-2026-11-30.md)

### Four accuracy experiments

1. **Verifier-triggered Flash Next retry.** Run stock once. For a failed local check, compare stock retry and two-visit replay retry with the same feedback and output budget. Count corrections and charge both attempts to each policy. A benchmark key can test the policy offline. A serving trigger needs a verifier available at request time.
2. **Train Flash Next re-entry.** Fit a small adapter at the 19-to-16 boundary with the block entrance and first visit output as inputs. Start at the bare-replay function and freeze base weights. Separate training, tuning, and held-out items. Compare stock, bare two visits, trained two visits, and the same trained exit with LoopCD.
3. **Split VarLoop depth.** Select the first token with one visit, then reconstruct causal histories at three visits before continuing. Include all reconstruction and process startup in time. Compare fixed one and fixed three. When the first token matches fixed three, verify the continuation matches it too.
4. **DeepSeek loop range.** Earlier development results selected 11-14 over 15-18 and 19-22. Check 11-14 on fresh standardized questions against stock and 15-18 at the same plain exit and visit count. Keep gains and regressions paired by item and separate completion from the 120-second serving target.

The paired retries corrected the same fresh GPQA failure with or without replay. The fitted Flash Next adapter and both controls tied on GPQA and MATH-500. Resident VarLoop split preserved fixed-three output on the two tested reasoning prompts and added full-depth rebuild work. On fresh GPQA and MATH-500, stock DeepSeek scored 4/4 versus 3/4 at either replay range. Retain the tested stock serving profiles. These conclusions apply to the measured samples. [Results and reproducibility details](docs/evidence/experiments/n1x-layer-loop-2026-11-30.md)

### Candidates if research resumes

| Priority | Candidate | Matched comparison |
|---|---|---|
| 1 | Released dense Qwen 27B recurrent adapter | Stock base, bare replay, and trained replay at the same visit count. Compare the trained two- and three-visit exits with and without LoopCD. This isolates what training and the exit contribute. |
| 2 | Qwen Flash Next two-visit replay at layers 16–19 | Advance plain replay against stock on fresh reasoning items. It matched stock and LoopCD on both completed Flash Next screens, with shorter responses on some items. Keep DFlash2 off for quality evaluation and measure it separately for serving. |
| 3 | DeepSeek two-visit replay at layers 15–18 | Retain stock, plain replay, and matched-depth LoopCD. GPQA favored LoopCD over plain replay on one item, while the MATH-500 budget retry favored plain replay on one. |
| Conditional | Inkling VarLoop | Freeze one adaptive policy and compare it with the same checkpoint at stock depth and at fixed depth. Match the extra-compute budget or report the accuracy–compute curve. Evaluate this separately from the ds4 replay runs. |

Stock remains the provisional serving default. Plain Flash Next replay is the leading local candidate for further evaluation. The dense Qwen adapter is the leading quality candidate and requires its own weights. These priorities select experiments. The completed samples leave overall reasoning quality unresolved.

Five fresh Flash Next GPQA questions gave stock and plain replay the same four correct answers. Replay generated 385 more tokens and took 33.35 seconds longer in total. The small local replay benefit seen on selected LiveBench and RULER prompts did not repeat on this draw. [Flash Next benchmark evidence](docs/evidence/experiments/n1x-layer-loop-2026-11-30.md#flash-next-livebench)

The dense Qwen authors' paired 24K screen gives a reason to prioritize trained recurrence and compare exits at equal depth. On their 50-item GPQA gate, stock scored 86%, trained three-visit recurrence scored 68%, and LoopCD raised it to 80%. On AIME 2025 the same arms scored 73.3%, 86.7%, and 90%, respectively. These are author-reported results for the dense checkpoint. The GPQA loop averaged about 5.5K output tokens, so the local 1,536-token screen measures a different budget regime. [Paired dense Qwen scorecard](https://blog.tiltastech.com/projects/looped-qwen38-recurrent-depth/)

The standalone VarLoop runner supports fixed depth and a margin-based adaptive experiment, with depth traces. Local fixtures cover fixed execution and parity at one, three, and five passes. The verified trained checkpoint defaults to three visits. The tested adaptive policy reduced decode visits but did not separate held-out prompts and added prefill cost. Fixed-depth and answer-order retries remain too small to rank quality; compare any revised policy with fixed depths at matched realized compute. [VarLoop CLI](crates/ds4-cli/src/bin/ds4-varloop.rs)

For DeepSeek attention reuse, start with layers 19–22 if the investigation aims to remove repeated selector work. The 15–18 baseline already uses layer 14's selection on both visits. Test selector reuse first with fresh visit-specific values, then combine it with shared compressed global KV only if profiling shows that the latter materially contributes to the remaining cost. Use the same layer range for all controls so the result isolates reuse. [DeepSeek sparse attention evidence](docs/knowledge/attention/dsa.md)

The position-only prototype is ready for broader quality screening. In two matched launch orders it raised 4K prefill throughput by 1.5–1.7%, with mixed 7K results. One long teacher-forced continuation showed lower mean loss, and the tested cold and cached frontiers agreed within each arm. Keep the experiment isolated until those results repeat on varied held-out prompts. [Selector timing and quality probes](docs/evidence/experiments/n1x-layer-loop-2026-11-30.md#selector-reuse)

The follow-up compared ordinary 19–22 replay with selector reuse on the same DLL. GPQA scored 2/3 for ordinary replay and 1/3 with reuse. RULER tied at full coverage on all four 4K and 7K cases. The fixed-token ABBA repeat with the Qwen download paused found flat 4K prefill and slightly slower 7K prefill with reuse. Keep ordinary replay as the baseline while the selector prototype remains available for further experiments. [Matched results](docs/evidence/experiments/n1x-layer-loop-2026-11-30.md#selector-reuse)

Use pinned **LiveBench Reasoning** and **MATH-500** for the first quality comparison. Add **GPQA Diamond** for graduate-level scientific reasoning and **RULER** when testing long-context retention. Keep the RULER result separate from the reasoning scores. [LiveBench](https://github.com/LiveBench/LiveBench) · [LightEval benchmark runner](https://github.com/huggingface/lighteval) · [GPQA Diamond protocol](https://github.com/google-deepmind/gbench/blob/main/docs/evals/gpqa_diamond.md) · [RULER](https://github.com/NVIDIA/RULER)

Freeze dataset and scorer revisions, item IDs, model and quantization, prompt template, decoding and budget settings, and answer extraction before evaluation. Cap each benchmark at 20 minutes total, including model startup, all comparison arms, and scoring. Freeze a small subset that fits that budget and report the exact items and paired outcomes as a benchmark screen. Stop at the wall-clock limit and disclose any unfinished pairs. Compare each loop with its own stock model and report paired uncertainty per benchmark. Report the 120-second serving result separately from benchmark accuracy. Avoid tuning loop ranges, visit counts, or budgets on the final benchmark items.

1. **For an evidence review**, read the historical baseline below and the section for the assigned question. Check its linked source and look for matching raw results. Label each conclusion **measured**, **inferred**, or **untested**. Deliver the short report at the end. A request to review the evidence can be answered without building or loading a model.
2. **For an experiment**, start with item 1 and the stock/plain pair in item 2. Use a development pilot to verify scoring, effective loop depth, cache behavior, and timing before spending a full run on a candidate. Run the selected comparison to completion and record where its evidence lives. Follow the repository’s task-specific instructions, including the pinned YoungAi reference for ds41 behavior, before changing the port. [Repository instructions](AGENTS.md)
3. **Choose the next item from the result.** Items 1–2 form the first round. Try item 3 when block placement is the open question. Choose item 4 when repeat cost limits a promising configuration, or item 5 when quality limits it and training is in scope. Items 6–8 answer separate drafting, deployment, and porting questions. Close the review with item 9 before ranking approaches.

### Historical baseline

**GPQA Diamond screen.** A seed-zero draw selected two of 198 questions and fixed their option order across stock, plain replay, and LoopCD. The 1,024-token reasoning budget leaves space for the answer within a 1,536-token output cap. Stock and LoopCD each scored 1/2 on the same question, both within 120 seconds. Stock stopped at 95.76 and 104.75 seconds, and LoopCD stopped at 125.73 and 112.60 seconds. Plain replay reached the output cap twice in 141.98 and 130.67 seconds, both without a parseable answer. The host guard interrupted the first LoopCD process before it captured a row. A fresh launch reproduced the manifest and finished the missing arm. Total elapsed time including the retry was about 15 minutes 10 seconds. Raw rows are in `scratch/n1x-loop-review/gpqa/{screen-01,recover-01}/scored.json`. The two-item result does not establish a population ranking. [Pinned evaluator](https://github.com/openai/simple-evals/blob/652c89d0ca9df547706735883097e9537d40dc47/gpqa_eval.py)

**RULER variable-tracking screen setup.** Use two four-hop cases per length at approximately 4K, 8K, and 16K input tokens on the existing Flash Next artifact. Use a 16,384-token slot, a 30-token output cap, thinking off, and the same chat framing across all three arms. The chat request omits RULER's assistant prefill. Record the upstream fraction of correct variable names, the full-match count, and actual served prompt length and prefill time. The draw varies cases across lengths, so changes in score by length will be descriptive. [Pinned RULER generator](https://github.com/NVIDIA/RULER/blob/db43f92ff634bbce1c33d1fb15858aec4bba509a/scripts/data/synthetic/variable_tracking.py)

The initial stock arm hit 30 tokens on all six cases while generating explanations. Its answered-name coverage was 20% at 4K and 8K and 0% at 16K. Plain replay failed admission while the previous process held the port. A matched retry uses the same six prompts, a 256-token output cap, and a 17,408-token slot to fit the longer output at 16K. The retry waits for port release between arms and uses the original 20-minute deadline.

With 256 output tokens, all three arms recovered all five names on all six items. At 4K, both replay arms used 47 output tokens per item versus 244 for stock and finished in about 6.6–6.7 seconds versus 14.4–14.5. Both replay arms were slower at 8K and 16K. LoopCD and plain replay had the same coverage, cap hits, and total output tokens. The server reported 4,032, 8,132–8,136, and 16,307 input tokens with zero reuse and zero prompt truncation. The initial pass and retry together took about 12 minutes 19 seconds. [RULER results](docs/evidence/experiments/n1x-layer-loop-2026-11-30.md#ruler-variable-tracking)

**LiveBench Web of Lies v2 screen.** The frozen draw selects three of 50 items with seed 31801 from question-ID order. It compares stock, plain two-visit replay at layers 15–18, and the same replay with LoopCD, at a 1,536-token cap with thinking enabled. The harness preserves original prompts and grades the visible response with the upstream scorer. Report capped items and the 120-second serving result separately. This screen covers one reasoning task. The exact items, artifact hashes, and scorer revision are in `scratch/n1x-loop-review/livebench/screen-01/workload.json`. [Pinned dataset](https://huggingface.co/datasets/livebench/reasoning/tree/6fc6498a5dfba553f69f4413feabade1f1a2d384) · [Pinned scorer](https://github.com/LiveBench/LiveBench/blob/97747e5519c36b880ef415a474561e38f47b2131/v1/livebench/process_results/reasoning/web_of_lies_v2/utils.py)

Stock and plain replay reached the cap on all three items with no visible answer. Stock took 129.51, 121.14, and 118.54 seconds. Replay took 141.67, 131.04, and 129.97 seconds. LoopCD reached the cap on the first two items in 144.94 and 132.09 seconds with no visible answer. The 20-minute watchdog stopped its third request, leaving two complete three-arm comparisons. All eight recorded responses scored zero under the upstream scorer. The cap hits leave eventual answer quality unresolved. Raw rows are in `scratch/n1x-loop-review/livebench/screen-01/scored.json`.

**Flash Next LiveBench screen.** Seed 40139 selected two fresh Web of Lies v2 items. All arms used 1,024 reasoning tokens and a 1,536-token output cap with drafting off. Each scored 2/2 within 120 seconds. Stock took 95.36 seconds across both requests, plain replay took 93.67 seconds, and LoopCD took 106.60 seconds. The first plain replay launch could not bind while the stock listener was closing. The retry waited for port release and retained both stock rows. The original attempt and retry together took about 8 minutes 44 seconds. [Paired results](docs/evidence/experiments/n1x-layer-loop-2026-11-30.md#flash-next-livebench)

**MATH-500 cap requalification.** The two previously capped problems were repeated with a 1,024-token reasoning budget and the original 1,536-token output cap across all arms. Stock and plain replay solved geometry (229) in 118.72 and 125.80 seconds respectively. LoopCD still capped on geometry. All three capped on counting and probability (731). The selected retry took about 12 minutes 37 seconds including startup and scoring. The outcome favors stock on this pair within 120 seconds and leaves population accuracy unresolved. Raw rows are in `scratch/n1x-loop-review/math500/screen-03/scored.json`.

**Hard MATH-500 screen.** A fresh seeded draw selected one level-five problem each from geometry (229), number theory (427), and counting and probability (731). All three arms solved only number theory. Each arm reached the 1,536-token cap on the other two problems, leaving their eventual correctness unresolved. Total request time was 263.59 seconds for stock, 279.69 for plain replay, and 310.04 for LoopCD. The run took about 14 minutes 45 seconds including startup and scoring. Raw rows are in `scratch/n1x-loop-review/math500/screen-02/scored.json`.

**MATH-500 screen.** The first seeded draw selected three algebra items (1343, 2780, and 2023). Stock, two-visit DeepSeek replay at layers 15–18, and the same replay with LoopCD each solved all three under a 1,024-token output cap. Request totals were 94.91, 115.55, and 115.02 seconds respectively. Startup, inference, and scoring took about six minutes. The draw covered only algebra and left all arms tied on correctness. This is a timing and scoring screen. The dataset was pinned at `6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be` and scored with Math-Verify 0.9.0. Raw rows are in `scratch/n1x-loop-review/math500/screen-01/scored.json`.

The November 26, 2026 depth sweep used UD-IQ2_XXS, one active slot, a 64 GiB GPU expert cache, and plain decoding. On AC, stock versus one repeat of layers 15–18 gave **75.17 versus 68.16 prefill tok/s** and **10.53 versus 9.57 decode tok/s**. At those decode rates, a looped answer needs about 9.1% fewer tokens to break even on generation time alone. The **55.38 prefill and 7.98 decode tok/s** figures come from three repeats on battery. Power changed during the two-repeat run. Each depth had one timing run and all depths scored 12/12 on ARC. [N1X depth and context results](docs/benchmarks/n1x-cache-policies.md#repeated-deepseek-layers-and-active-context)

For a local audit, the original workspace has `scratch/n1x-loop-review/extended/loop-optimization-depth.csv` for workload timings and power, and `scratch/n1x-loop-review/arc-paired.csv` for item-level layer-range comparisons. Scratch data may be absent in another checkout. Use the tracked report for published numbers and identify any claim that needs the missing rows.

## 1. Establish the paired benchmark

**Input.** Select direct-answer tasks, verifiable reasoning problems, and long-context questions that require an earlier detail. On development items, choose the scorer, a wall-clock deadline, and tight and generous output-token caps. Freeze them before evaluating held-out items. Reuse the ARC scorer for its four-choice and cold-replay checks. Natural answers need a scorer that accepts complete responses. [Existing ARC scorer](native/windows/eval-layer-loop.py)

**Method.** Use the same item IDs, prompts, sampler settings, and per-item seeds for both arms. Alternate configurations across fresh starts on AC with the same build, weights, cache budget, warm-up, request order, and active slots. Record effective settings and artifact identifiers once per run. Keep two workloads separate.

| Workload | Record | Use |
|---|---|---|
| Natural completion | Item ID, cap, correctness, stop reason, output tokens, time to first token, total wall time | Fraction of **all** items correct by deadline, total accuracy, paired wins/losses, and cap hits. Include timeouts in the denominator. |
| Fixed token sequence | Prefill and decode times at identical token IDs and context lengths, absolute tok/s and repeat ranges | Estimate the engine cost without variation from different output lengths or continuations. |

**Decision.** Confirm the pilot produces comparable rows for both arms. Use fresh repeats to estimate timing variation and paired uncertainty over items for quality. If plausible outcomes include both a useful gain and a meaningful loss, report the result as inconclusive and identify which additional pairs would resolve it. [Measurement playbook](docs/playbooks/optimization.md)

## 2. Test LoopCD at the exit and whether it saves a pass

**Scope.** Use zero-based inclusive layers 15–18, ordinary attention, and plain decode. A *visit* includes the original execution. `DS4_N1X_LOOP_REPEATS` counts extra visits. Apply the range and repeat settings before model load and verify the effective depth in the log. [Loop controls](docs/evidence/experiments/n1x-legacy-profiles.md#experimental-deepseek-layer-looping-on-n1x)

| Configuration | Range / extra repeats | Visits / logical layers | Comparison |
|---|---|---|---|
| Stock | Both settings unset | 1 / 40 | Serving baseline |
| Plain loop | 15–18 / 1 | 2 / 44 | Against stock for the value of replay |
| LoopCD | 15–18 / 1, proposed exit enabled | 2 / 44 | Against plain loop for the effect of the exit alone |
| Deeper plain loop | 15–18 / 2 | 3 / 48 | Against two-visit LoopCD to test saving a pass |

**Method.** Stock and both plain loops use existing controls. LoopCD requires implementation. First identify the residual state consumed by the next DeepSeek block. At the same block boundary and token position, test `h_final + ω × (h_final − h_previous)`. Check the zero-weight control and a known-state calculation, then check cold prefill against incremental decoding. Use the explicit-layer-copy fixture for ordinary replay. Tune a small positive weight on development items and freeze it for the comparison. The Qwen project's 0.15 at three visits is a reference value. [Loop fixture](native/windows/test_layer_loop.py) · [LoopCD paper](https://arxiv.org/abs/2610.02185) · [Qwen evaluations](https://blog.tiltastech.com/projects/looped-qwen38-recurrent-depth/)

**Decision.** Report three paired results separately: bare replay against stock, LoopCD against the same-depth plain loop, and two-visit LoopCD against the deeper plain loop. Include temporary memory and prefill cost. A same-depth quality gain justifies further study. A serving recommendation also needs the comparison with stock.

## 3. Select the layer range

**Method.** Inspect the historical range results first. On the new development tasks, compare a single extra visit over 11–14, 15–18, and 19–22 with the ordinary exit. Hold width and repeat count fixed and measure each range’s actual cost. Different blocks can have different attention and expert work.

**Decision.** Select a range on development data. Confirm it on fresh held-out items against stock and the original 15–18 range. If LoopCD helped in item 2, recheck its same-depth effect at the selected range. Repeated tuning on previously scored items turns those items into development data.

## 4. Profile repeat cost and choose one change

**Method.** Trace a representative request first. Separate prefill from decode and compare the first and second visits at short and long occupied contexts. Attribute time to indexing, attention, expert computation, and expert loads. Pick the row below with the largest measured opportunity.

| Evidence in the trace | Smallest useful comparison | Check for a tradeoff |
|---|---|---|
| A repeated block rebuilds costly sparse indices | Reuse the first visit’s positions for that block, keeping second-pass queries and KV | Time saved, overlap of selected positions, long-context retrieval quality |
| The next visit reloads recently evicted experts | Retain those weights through the repeat at the same cache budget | Reads saved, displacement elsewhere, whole-request time |
| Routed expert work dominates even with shared weights | On the repeat only, compare six routed experts with four for DeepSeek 1017. Keep the highest-ranked experts, apply the checkpoint’s normalization and scale to the retained weights, and keep the shared expert. | Up to one-third fewer routed expert evaluations on the extra visit. Measure expert time and bytes, routing stability, and held-out quality. Test a token-dependent count if fixed-count data show a useful tradeoff. |
| Compressed global KV dominates memory or bandwidth | Share first-pass global KV while retaining the repeated visit’s local KV | Peak memory per context, long-frontier retrieval accuracy, end-to-end time |

**Decision.** Keep each A/B to one policy change. Weight residency can preserve model arithmetic. Reusing attention or reducing routed experts changes the model’s predictions. For those changes, compare teacher-forced loss on identical continuations and task quality, including long frontiers. Measure the host’s numerical noise floor for arithmetic changes. Remeasure end-to-end without the profiler and report both costs and gains before selecting another change. [N1X expert-cache results](docs/benchmarks/n1x-cache-policies.md#repeated-deepseek-layers-and-active-context) · [GLM attention design](https://z.ai/blog/glm-5.4?lang=en)

For adaptive expert counts, first collect the retained top-four router mass and the teacher-forced loss on the same tokens at widths four and six. Evaluate a cutoff on held-out continuations before building token-dependent dispatch. A useful cutoff must preserve loss on sensitive tokens and skip enough actual expert evaluations to offset routing and batching overhead. The fixed four-expert experiment showed no stable speed gain and raised loss on the long probe, so carry six experts as the control.

The retained experts follow the router's biased selection scores, and the mixture uses their unbiased weights. Compute retained mass in selection order. Sorting the mixture weights separately can select a different subset.

The existing four- and six-expert traces match token IDs but change routing throughout each prefix. At 4,006 input tokens, six of eight target losses increased, with a mean increase of 0.371 nats and a maximum of 2.885. Use these results to select sensitive probes. To calibrate a per-token policy, build the same six-expert prefix for both runs, capture baseline layer-wise router weights, and switch width only at the tested frontier. The captured losses then describe the frontier intervention. A held-out run with the policy enabled across the whole sequence still needs to check accumulated state effects.

On a separate six-expert trace of 19–22 replay, the 80% retained-weight cutoff would skip 0.049% of routed evaluations on the added visits. At 75% the estimate rises to 3.107%. That lower cutoff merits a loss probe if natural prompts show similar coverage. Leave the dispatch unchanged until the retained work and quality justify it. [Router trace](docs/evidence/experiments/n1x-layer-loop-2026-11-30.md#adaptive-expert-count-opportunity)

## 5. Train a re-entry adapter if quality is the limit

**Method.** Freeze the base checkpoint and keep stock and bare replay as controls. At the selected interval, compare a learned gate with a mixer that also receives the saved state from the block entrance. Initialize the adapter to reproduce bare replay. Give the trained variants identical data and training budgets.

**Decision.** Select on development data and score the fixed adapter on held-out items. Report accuracy, natural answer length, time to a correct answer, and memory cost. This question involves training DeepSeek-specific weights. [Frozen Qwen retrofit](https://github.com/jasontitus/loopedqwen) · [GLM gated updates](https://z.ai/blog/glm-5.4?lang=en)

## 6. Test speculative throughput after choosing the target

**Method.** Fix target weights, loop depth, and exit. Compare plain decode with a compatible drafter on the same tasks. Record proposed and accepted tokens, draft and verification time, and delivered tok/s. If low acceptance explains a material loss, calibrate the draft head on looped outputs and compare at the same draft depth.

**Decision.** Check the target sampling contract with greedy and sampled requests. Judge the drafter by whole-request time at the selected target quality. [Speculative sampling contract](docs/serving/speculative-sampling.md) · [Qwen calibration](https://blog.tiltastech.com/projects/looped-qwen38-recurrent-depth/)

## 7. Compare precision and depth for a deployment choice

**Method.** Use two available quantizations of the same checkpoint. On each, run stock and the selected loop. Hold context, sampler, and cache budget fixed. Record resident memory, expert reads, fixed-continuation loss, and task outcomes.

**Decision.** Compare the smaller looped artifact directly with the larger stock artifact. If extra memory could improve expert caching, measure the increased cache budget as a separate run. [Qwen low-bit experiments](https://github.com/jasontitus/loopedqwen)

## 8. Reproduce Qwen when reviewing a Qwen port

**Method.** Pin the Qwen base, adapter, tokenizer, and reference runtime. Save prompt IDs and frontier logits for one, two, and three visits. Toggle LoopCD at fixed depth. Include prompt processing and incremental decoding.

**Decision.** Use those fixtures to identify the first divergence in a ds4 Qwen implementation before comparing task scores or speed. Qwen reproduction has the highest priority when the assignment is validating that port. [Reference implementation](https://github.com/jasontitus/loopedqwen) · [Released adapter](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B)

## 9. Requalify inconclusive and adverse results before ranking approaches

**Triage.** At the end of the review, revisit each candidate whose result was inconclusive or adverse. Record what failed, what evidence survived, and what could change the conclusion. Check prompt length under the actual tokenizer, cap hits, cache behavior, power and warm-up, matched artifact and build, and differences in request order. Keep original rows, including failed requests. A missing or invalid pair leaves the comparison open.

| What the original run showed | Requalification comparison |
|---|---|
| Launch, context, capture, or scoring failure | Repair the harness and rerun both arms with the same inputs and settings. For example, size context for the longest rendered prompt plus its output budget, then confirm the effective size in both logs. |
| Timing drift or a single noisy launch | Repeat fresh paired runs in alternating order. Check absolute rates and ranges on fixed tokens, then compare wall time on naturally finishing tasks. |
| A ceiling, widespread cap hits, or a shallow quality sample | Recalibrate caps and scoring on development items. Freeze a fresh held-out set that can distinguish the arms and apply it to both. |
| A plausible implementation improvement addresses the observed loss | Isolate the improvement by comparing the original and revised variants at the same depth, then compare the revised variant with stock. Preserve the original result with its own settings. |
| Two changes may help each other | Test the strongest retained setting with a promising or previously adverse change when there is a reason for the interaction. For example, a shallower exit that lost accuracy on its own may recover it with LoopCD. |

**Recombine.** Pick a small set of combinations from the measured failure modes. State what each combination might recover and what it might cost. When testing two changes, use the common baseline, each change alone, and the pair together. Reuse comparable standalone runs where available. Compare the pair with the stronger standalone result to see whether the second change earns its cost. Use development items to refine a promising combination, then lock its settings and verify it on fresh held-out items.

**Completion retry.** Keep 120 seconds as the serving score. Let each retry run to a natural stop or a 4,096-token cap. When a configuration hit the original cap or finished past the deadline, rerun that task across the original stock and replay arms with the same prompt, model, context allocation, and sampler. Report natural completion accuracy, time to completion, and remaining cap hits separately. A cap hit leaves eventual accuracy unknown. For tasks that still cap, test whether the same enforced reasoning budget lets stock and replay reach an answer sooner.

**Decision.** Give each candidate with a correctable flaw a targeted retry before ruling it out. For a valid adverse result, retest the specific change most likely to affect it or repeat the original comparison when uncertainty is the issue. Record the quality, latency, memory, and workload conditions of the retry. A verified loss can retire the standalone configuration for that workload while leaving a specific combination eligible for testing. Keep unresolved results marked inconclusive. For the N1X launcher default, rank candidates by paired accuracy on fresh questions at the same output budget. Count every paired item and disclose cap hits. A repeatable accuracy gain can justify a modest increase in request time. Report the extra seconds per request and the fraction answered correctly within 120 seconds so the tradeoff is visible. When accuracy is comparable, prefer the faster configuration. [Optimization adoption criteria](docs/playbooks/optimization.md#adoption)

## Report and handoff

Keep one short record per comparison. Another reviewer should be able to resume from the raw rows without rereading the full campaign.

| Field | What to record |
|---|---|
| Question and scope | Item number, target artifact/build, baseline, variant, and single changed variable |
| Evidence | Source or raw-results path, paired item count, missing rows, power and cache conditions |
| Outcome | Measured absolute rates and ranges, correct counts by deadline, paired wins/losses, and observed costs |
| Decision | Keep, drop, or inconclusive for the specified workload. Label unmeasured ideas as untested and explain any inference. |
| Resume point | Smallest remaining comparison that could change the decision, plus the input or implementation it needs |

## Full review coverage

The tests leave the overall accuracy effect of replay inconclusive. Stock and replay each failed tasks, often on different inputs. The six-task comparison had at most two different deadline outcomes per stock–replay pair, and the later retries selected tasks with known cap hits or late answers. Those retries diagnose specific failures. A larger, independent paired sample is needed to estimate how often replay helps or hurts.

In the original six-task comparison, DeepSeek plain replay won routing and stock won exact demand. On Qwen, both replay exits won code trace. Stock beat plain replay on routing and beat LoopCD on scheduling.

For quality, select each configuration on development data and compare it with stock on fresh standardized items under identical caps and reasoning budgets. Record replay-only wins, stock-only wins, both correct, both missed, and incomplete pairs. Keep cap requalification results with their original items and settings. Report paired uncertainty within each benchmark, grouping related prompt variants together. For serving, separately report accuracy by 120 seconds and the time to a correct answer. Estimate the sample required for a useful accuracy difference from the rate of discordant pairs. Under the 20-minute limit, treat a draw too small for that estimate as a screen.

Stock is the provisional serving default for a 120-second deadline. It tied the highest deadline accuracy and finished fastest on the selected tasks with matched reasoning budgets. Plain DeepSeek replay's routing win reproduced at both output caps before the stock reasoning-budget retry. At the 4,096-token cap, two-visit DeepSeek LoopCD eventually solved four of four selected tasks versus three for stock. Plain Qwen replay also beat stock on short-context scheduling.

The cross-quantization result requires a second complete DeepSeek artifact. The released dense Qwen adapter ran on native Windows ARM64. The corrected adapter is within the stock reference drift at the measured frontiers. The matched GPQA screen hit its output cap in all four arms, so it leaves answer quality unresolved. Learned re-entry on DeepSeek and Flash Next requires target-specific training evidence. The measured DFlash2 comparison covers end-to-end speed, draft and verification timings, and short continuation reuse. The cause of the output divergence remains open.

| Item | Evidence and remaining comparison |
|---|---|
| 1. Paired benchmark | Both families have matched natural-completion and long-context results. At 8,192 tokens, two fresh timing pairs put the replay loss at 3.3–5.2% prefill and 8.7–9.3% decode on DeepSeek, and 7.4–8.0% prefill and 6.3–7.0% decode on Qwen. |
| 2. Exit and depth | Both DeepSeek depths were tested with and without LoopCD. At long context, the two-visit DeepSeek exit left the capacity miss unresolved and all Qwen arms reached the accuracy ceiling. |
| 3. Layer range | DeepSeek 11–14 won development at 3/3 on time versus stock's 2/3. In the fresh range-by-LoopCD comparison all five arms solved 4/4 on time. Stock was fastest at 203.23 s total, followed by plain 15–18 at 215.74 s and 11–14 with LoopCD at 218.51 s. |
| 4. Repeat cost | The 8,192-token trace measured 0.028 s more named index work for 11–14. The original 15–18 range already shares the selector across visits. Expert cache-to-GPU staging at prefill measured 121.36 GB for stock, 130.05 GB for 15–18, and 114.28 GB for 11–14. The diagnostic could not attribute copies to individual added visits. Four experts showed no stable speed gain and raised loss on the 4,006-token probe. Both replay arms scored 5/6 within 120 seconds versus 6/6 for stock. [Profile](docs/evidence/experiments/n1x-layer-loop-2026-11-30.md#fixed-input-controls-for-profiling) |
| 5. Learned re-entry | The selected artifacts use untrained replay. A trained re-entry comparison needs DeepSeek- or Flash Next-specific weights and a matched training and evaluation split. |
| 6. Speculation | Qwen DFlash2 width two cut total time from 98.53 s to 59.56 s on replay and from 94.58 s to 60.70 s on stock. All four arms solved 6/6 pilot requests. Matched-prefix tests found output divergence on both targets, earlier on the two greedy replay cases. All 24 warm continuations matched cold on the next token. Draft-on requests reused at least 7–9 accepted tokens per case. [Draft evidence](docs/evidence/experiments/n1x-layer-loop-2026-11-30.md#dflash2-with-replay) |
| 7. Precision | The UD-IQ1_S download was canceled at the user's request. The local DeepSeek tests use UD-IQ2_XXS. A cross-quantization serving decision needs a complete second artifact from the same checkpoint. [Quantization files](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/tree/dfcee0ec8d6b874c6663eca0fc55d90ab32534c8/UD-IQ1_S) |
| 8. Qwen reference | The dense stock and trained native probes matched the pinned reference top token on 18 fixed frontiers. The initial trained drift traced to grouped versus tiled GDN heads. The corrected adapter reduced KL to 0.00013–0.00213. Stock and bare generated the same capped output, as did trained and trained plus LoopCD. Every arm capped on the single GPQA question. [Dense reference setup](docs/evidence/experiments/n1x-layer-loop-2026-11-30.md#dense-qwen-reference) |
| 9. Requalification | DeepSeek's range-by-exit test measured a 43.11 s gain from LoopCD at 11–14 and a 16.58 s cost at 15–18. In the 4,096-token retry, two-visit LoopCD solved 4/4 targeted DeepSeek tasks, with 2/4 within 120 seconds versus 3/4 for stock. On the two Qwen long tasks, stock solved 2/2 at the larger cap and LoopCD still capped on both. At a 1,024-token reasoning budget both solved 2/2 within 120 seconds, with stock 27.51 s faster in total. [Retry evidence](docs/evidence/experiments/n1x-layer-loop-2026-11-30.md#completion-beyond-the-serving-deadline) |
