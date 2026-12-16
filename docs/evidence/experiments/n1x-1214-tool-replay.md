# STC2 replay and sampled calls at 16K

2026-12-16 · `cb7daf6b` plus this change · Windows ARM64 RTX Spark N1X,
CUDA 13.5 driver 621.47 · OhRats DeepSeek V4.1 Flash 1214 STC2 2.19.
Use the [N1X host](../../../native/windows/stc/README.md).

## Tool replay

The [official output parser](../../../tests/ds41_ref/oracle/encoding.py#L156-L176)
leaves non-string JSON values in their original spelling. The previous
server rebuilt a sorted object. Even with the same values, its replay
could first diverge at the parameter name or nested JSON whitespace.
[DeepSeek Recipe](https://github.com/deepseek-ai/deepseek-recipe/blob/main/deepseek-recipe-encoding/src/v4/dsv41.rs#L82-L112)
and the [1214 template](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/chat_template.jinja)
both render typed values. Neither can reconstruct arbitrary sampled
spacing from parsed values alone.

[CallHistory](../../../native/windows/stc/tools.rs) keeps a FIFO of
sampled blocks on the running server, bounded by 1 MiB of DSML text.
It hashes ordered IDs, names and typed arguments. Unchanged calls keep
their sampled bytes once per transcript. Sort results by call ID order
before replacing the call block. Preserve assistant prose, reasoning
and client result text. A changed identity, order or value falls back
to the template. No tool runs on the host.

Compare the parallel fixture with the vendored Python output parser.
The two JSON argument strings match, including quotes, nested spaces
and key order. Run `tool_checks::parallel_replay` with the pinned
tokenizer. Whole output and character splits both restore the generated
prefix at effort 90 and with thinking disabled. The test changes JSON
layout, reverses results, then edits a nested integer. Only the last
change invalidates the saved call. With zero-based indices the template-only control first diverged
at 269 of 350 tokens in direct mode and 295 of 376 at effort 90.
Replay kept every token. Also run `tool_checks::replay_tool_ids` for plain
prose, blank lines and an edited query.

## Live workload

Run [long_tools.py](../../../tests/stc_1214/long_tools.py) once per
fresh server with a new output path. Use 262,144 context, three draft
tokens, 54 GiB of slots, profiling on, default Engram settings and
the configurations below in order. Request 1,800 MHz per run, then
restore automatic clocks. Busy prefill and decode medians were
1,794 MHz. Keep OS caches. Each session starts with the same
16,392-token Rust question with unrelated stock records and the
stock tool available. Seed 17 uses JSON and seed 42 uses SSE, with
the other transport on tool return. Temperature 1, top-p 0.95, effort
90, test ceiling 1,024 tokens. Require the exact parsed array on code.
Check the two SKU and warehouse pairs, reverse their results and
check reuse and both stock counts. Inspect the counts against the
warehouses manually.

| Schedule | Prefix | FFN batch | Prefill s | Tok/s | Misses | Expert read s | Expansions | GPU peak MiB | Min host GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard | 2 | 0 | 180.05 | 91.04 | 19,454 | 28.83 | 27,407 | 94,800 | 15.84 |
| Wide | 3 | 0 | 166.20 | 98.63 | 11,515 | 17.57 | 26,530 | 94,946 | 15.36 |
| Wide and grouped | 3 | 1 | 137.77 | 118.98 | 11,532 | 17.04 | 14,496 | 94,989 | 15.18 |

Single order, one prompt, warmer OS cache for later runs. Standard
waited 1.72 s for Engram, the others under 1 ms. Increasing expert
capacity left ample host headroom. This cannot qualify low host memory.

| Schedule | Seed | Rust outcome | Rust tokens | Rust wall s | Calls s | Return s | Reused / prior tokens |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Standard | 17 | Called stock tools | 972 | 382.64 | 33.53 | 39.88 | 16,571 / 16,571 |
| Standard | 42 | Reasoning cut off | 1,024 | 229.47 | 30.40 | 46.70 | 16,541 / 16,541 |
| Wide | 17 | Reasoning cut off | 1,024 | 397.62 | 32.90 | 36.75 | 16,571 / 16,571 |
| Wide | 42 | Correct array | 540 | 120.50 | 28.96 | 48.58 | 16,541 / 16,541 |
| Wide and grouped | 17 | Called stock tools | 580 | 255.54 | 23.51 | 27.51 | 16,514 / 16,514 |
| Wide and grouped | 42 | Reasoning cut off | 1,024 | 218.67 | 29.15 | 95.42 | 16,541 / 16,541 |

The first Rust request includes initial prefill. The second reused
16,340 prompt tokens. All six parallel calls were correct. Each return
used all prior tokens and reported 31 for North and 82 for South.
Grouped seed 17 also gave an irrelevant Rust explanation. All three
clients reported failed Rust checks. Only wide seed 42 answered the
mixed-context task with the required `[100,75,90,null,null,"none"]`.

Keep both settings opt-in. A single timing order and two seeds cannot
establish improved accuracy or consistent throughput. The wider sweep
[previously lost a cold run](n1x-1214-prefix.md#wide-sweep) and
[grouping shifted mean KL](n1x-1214-ffn.md) more than the control.
Neither setting is needed for lossless Engram scheduling or replay.

## Code-only control

For a separate pair use the Rust prompt in [sampling.py](../../../tests/stc_1214/sampling.py)
with `inputs.rs`, `tools.rs` and `server.rs` frozen at `cb7daf6b`.
Read those files as UTF-8 with LF, join with a single newline and use
the same six-value question. No stock cases, ledger or tools. Use 48
GiB of slots, prefix mode 2, a 1,536-token test limit and the same
sampler settings and seeds. Cold seed 17 uses JSON and the identical
seed 42 prompt reuses 9,230 of 9,231 tokens over SSE. Run grouped first.

| FFN | Prefill s | Expansions | Misses | Read s | Engram wait s | Decode s, seeds 17 / 42 | GPU peak MiB | Host min GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Grouped | 152.12 | 21,477 | 40,337 | 57.86 | 7.30 | 75.49 / 59.91 | 88,325 | 15.72 |
| Standard | 149.53 | 23,099 | 40,337 | 58.05 | <0.001 | 72.44 / 58.74 | 88,100 | 15.96 |

All four answers were correct. For each seed, reasoning and final
text matched across schedules. Both accepted 247/419 proposals on
seed 17 and 223/360 on seed 42. Busy medians were 1,794 MHz. The
first visit waited longer for mapped pages. No consistent speed
inference follows from this order alone. The shorter context, source
and available tools all changed from the mixed test.
