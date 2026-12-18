# Model Zoo

For RTX Spark N1X, start with [DeepSeek V4.1 Flash 1214 hVQ](../../README.md#quick-start).
The wider catalog includes results from other platforms. Check each model's
runtime guide before choosing hardware or a context size.

Browse the releases in the
[VQ collection](https://huggingface.co/collections/Baekpica/ds4-vq-for-dgx-spark)
and the [mixed-quant collection](https://huggingface.co/collections/Baekpica/ds4-mxq-for-dgx-spark).

| Model | GGUF architecture | Artifact | Runtime guide / scope |
|---|---|---|---|
| DeepSeek V4 Flash / PRO | `deepseek4` | [antirez GGUF](https://huggingface.co/antirez/deepseek-v4-gguf/tree/main) | Flash live oracle, DeepSeek MTP and DSpark |
| DeepSeek V4.1 Flash | `deepseek4` (V4.1 shape) | [YoungAi VQ GGUF + GR/RB sidecars](https://huggingface.co/wenzhouwu/YoungAi-DeepSeek-V4.1-Flash) + [DeepSeek Engram](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) | [Port by JLFN (#80)](https://github.com/Baekpica/ds4-dfm-rs/pull/80); [serial CUDA, embedded MTP and limits](../../docs/models/deepseek41-flash.md) |
| DeepSeek V4.1 Flash 1017 | `deepseek4` (V4.1 shape) | [VQ](https://huggingface.co/Baekpica/DeepSeek-V4.1-Flash-1017-VQ-GGUF) / [iVQ](https://huggingface.co/Baekpica/DeepSeek-V4.1-Flash-1017-iVQ-GGUF) / [hVQ](https://huggingface.co/Baekpica/DeepSeek-V4.1-Flash-1017-hVQ-GGUF) | [2K–64K sweep measured on the 1017 hVQ release](https://huggingface.co/Baekpica/DeepSeek-V4.1-Flash-1017-hVQ-GGUF#speed) |
| DeepSeek V4.1 Flash 1214 | `deepseek4` (V4.1 shape) | [hVQ](https://huggingface.co/Baekpica/DeepSeek-V4.1-Flash-1214-VQ-GGUF) | [Windows N1X results](../../docs/benchmarks/ds41-hvq-n1x-1214-2026-12-16/dec17.md) and [Linux GB10 serving checks](../../docs/evidence/experiments/deepseek41-1214-spark-2026-12-15.md) |
| DeepSeek V4.1 Flash 1017 UNCENSORED | `deepseek4` (V4.1 shape) | [Baekpica UNCENSORED VQ](https://huggingface.co/Baekpica/DeepSeek-V4.1-Flash-1017-UNCENSORED-VQ-GGUF) | Release card records a loader check. Artifact-specific Spark serving is unmeasured. |
| Solar Open2 250B | `solar-open2` | [Baekpica mixed quant](https://huggingface.co/Baekpica/Solar-Open2-250B-Mixed-Quant-GGUF) | KDA/GQA state and persistent banks |
| K-EXAONE 236B A23B | `exaone-moe` | [Baekpica mixed quant](https://huggingface.co/Baekpica/K-EXAONE-236B-A23B-Mixed-Quant-GGUF) | LLLG KV; [partial reuse limits](../../docs/models/families.md#partial-prefix-reuse) |
| Motif-3 | `motif3` | [Baekpica mixed quant](https://huggingface.co/Baekpica/Motif-3-Mixed-Quant-GGUF) | Latent KV, SWA rings and persistent banks |
| dots3-note Preview | `dots3note` / `dots3-note` | [Baekpica mixed quant](https://huggingface.co/Baekpica/dots3-note-prev-Mixed-Quant-GGUF) | [Serial default; opt-in banks and MTP](../../docs/models/families.md#dots3-serving) |
| Qwen3.8 Flash Next | `qwen4exp` | [Baekpica Q5 + SSD-PLE](https://huggingface.co/Baekpica/Qwen3.8-Flash-Next-Mixed-Quant-SSD-PLE-GGUF) | [BF16/FP8 PLE, embedded MTP, banks and images](../../docs/models/families.md#qwen-release-scope) |
| Xing4.1-Preview (285B-A17B) | `xing41_vq` | [R13+8 Q8_0](https://huggingface.co/Baekpica/Xing4.1-Preview-VQ-GGUF) · [Q4_K](https://huggingface.co/Baekpica/Xing4.1-Preview-VQ-Q4K-GGUF) | [CUDA text, DSA/MLA cache, tool calls, two banks and serial predictor](../../docs/models/xing41-vq.md) |
| Tencent Hy4-flash | `hy_v4_flash` | [Baekpica Q5 and Q5-Q8 + SSD Engram](https://huggingface.co/Baekpica/Hy4-flash-Mixed-Quant-GGUF) | [CUDA, SSD embeddings and Engram, visual inputs and DFly2](../../docs/models/hy4-flash-mxq.md) |
| NemoChonk-Flash 422B-A24B Preview | `nemochonk_vq` | [Baekpica hVQ](https://huggingface.co/Baekpica/NemoChonk-Flash-422B-A24B-Preview-VQ-GGUF) | [GB10 sweep](../benchmarks/performance.md#nemochonk-flash-preview-hvq) and [CUDA, GDP, DSA, Pixtral, serial MTP and text banks](nemochonk-vq.md) |
| Baidu ERNIE 5.5 Flash Preview | `ernie55_vq` | [Baekpica hVQ R13+8](https://huggingface.co/Baekpica/ERNIE-5.5-Flash-Preview-VQ-GGUF) | [CUDA, HCA/DSA, host-read embedding and DSpark](../../docs/models/ernie55-vq.md) |
| Qwen3.8 Flash Next Uncensored | `qwen4exp` | [Baekpica Q5 + SSD-PLE](https://huggingface.co/Baekpica/Qwen3.8-Flash-Next-Uncensored-Mixed-Quant-SSD-PLE-GGUF) | [Separate Base/Uncensored gates](../../docs/models/qwen38-ple-fp8.md) |
| Swift1.5-Qwen3.8 Flash Next | `qwen4exp` | [Baekpica Q5 + FP8 SSD-PLE](https://huggingface.co/Baekpica/Swift1.5-Qwen3.8-Flash-Next-Mixed-Quant-GGUF) | [Qwen runtime; bounded serving, throughput unmeasured](../../docs/models/families.md#qwen-derivatives) |
| Darwin-180B-RSI | `qwen4exp` | [Baekpica Q5 + FP8 SSD-PLE](https://huggingface.co/Baekpica/Darwin-180B-RSI-Mixed-Quant-GGUF) | [Rust hosts: 8K two-bank CUDA, MTP, images and disk restore; throughput unmeasured](../../docs/models/families.md#darwin-180b-rsi) |
| ThinkingCap-Qwen3.8 Flash Next | `qwen4exp` | [Baekpica Q5 + FP8 SSD-PLE](https://huggingface.co/Baekpica/ThinkingCap-Qwen3.8-Flash-Next-Mixed-Quant-GGUF) | [Rust hosts: 8K two-bank CUDA, MTP, thinking, images and disk restore; throughput unmeasured](../../docs/models/families.md#thinkingcap-qwen38-flash-next) |
| Prism Bonsai 2 27B | `qwen35` | [Pinned PQ2_0](../../docs/models/BONSAI.md) | Serial CUDA text and CPU reference; [limits](../../docs/models/BONSAI.md) |
| GLM 5.3 Flash | `glm5-next` | [antirez Q2](https://huggingface.co/antirez/glm-5.3-flash-gguf/blob/main/GLM-5.3-Flash-Q2.gguf) + [vision](https://huggingface.co/antirez/glm-5.3-flash-gguf/blob/main/GLM-5.3-Flash-Vision-Encoder.gguf) | [Historical 2K text/image qualification](../../docs/models/families.md#glm-53-flash-release-scope) |
| GLM 5.3 Flash Uncensored | `glm5-next` | [Baekpica mixed IQ2_XXS/IQ2_XS/Q2_K + BF16 vision](https://huggingface.co/Baekpica/GLM-5.3-Flash-Uncensored-Mixed-Quant-GGUF) | [Optional SSD streaming, banks, MTP, native 1M and cached HTTP/image gates](../../docs/models/glm53-uncensored.md) |
| GLM 5.3 Flash VQ | `glm5-next` (GVQ1 parts) | [Baekpica VQ experts (R13+8 on 19 layers) + Q4_K nonexperts](https://huggingface.co/Baekpica/GLM-5.3-Flash-VQ-GGUF) | [GVQ1 v2 format, embedded MTP (two drafts) and vision tower, native 1M context, partial reuse and disk KV; 2K–64K measured](../../docs/models/glm53-vq.md) |
| GLM 5.3 Flash Uncensored VQ | `glm5-next` (GVQ1 parts) | [Baekpica VQ experts + Q4_K](https://huggingface.co/Baekpica/GLM-5.3-Flash-Uncensored-VQ-GGUF) | GVQ1 v2 with R13+8 on 19 layers. [Release-specific speed and quality evidence](https://huggingface.co/Baekpica/GLM-5.3-Flash-Uncensored-VQ-GGUF#speed-and-quality). |
| Sage-S2.1-Flash hVQ | `glm5-next` (GVQ1 parts) | [Baekpica Sage hVQ](https://huggingface.co/Baekpica/Sage-S2.1-Flash-VQ-GGUF) | [Native 1M serving, 900K-token retrieval, Sage template, images, projected video and MTP 3](../../docs/evidence/campaigns/2026-11/glm53-vq-optimization-2026-11-18.md#serving-and-memory) |
| Swift1.5-GLM-5.3-Flash hVQ | `glm5-next` (GVQ1 parts) | [Baekpica Swift1.5 hVQ](https://huggingface.co/Baekpica/Swift1.5-GLM-5.3-Flash-VQ-GGUF) | [Native 1M serving with MTP 2, images, OCR, projected video and tool follow-up](../../docs/evidence/campaigns/2026-11/glm53-vq-optimization-2026-11-18.md#serving-and-memory) |
| Nex-N2.6 hVQ | `glm5-next` (GVQ1 parts) | [Baekpica Nex hVQ](https://huggingface.co/Baekpica/Nex-N2.6-VQ-GGUF) | [GLM VQ family layout and template](../../docs/models/glm53-vq.md#derivatives). Spark execution on this release is unverified. |
| K2-Horizon 375B A23B | `k2-horizon` | [Baekpica MQ87](https://huggingface.co/Baekpica/K2-Horizon-375B-A23B-Mixed-Quant-GGUF) | [32K one bank, IFM tools, no MTP](../../docs/models/families.md#k2-horizon-375b-release-scope) |
| K2-Horizon 375B A23B hVQ | `k2_horizon_vq` (GVQ1 release directory) | [Baekpica 13-bit hVQ experts + Q8_0 nonexperts](https://huggingface.co/Baekpica/K2-Horizon-375B-A23B-hVQ-GGUF) | [NVFP4 K/V; 425,984 tokens in one bank on a 128 GB Spark (the native 524,288 do not fit), IFM tools, partial reuse, disk KV, snapshots and banks, no drafter; 2K–64K measured](../../docs/models/k2h-vq.md) |
| Inkling Small | `inkling` | [Baekpica MQ85GB](https://huggingface.co/Baekpica/Inkling-Small-Mixed-Quant-GGUF/tree/main/MQ85GB) + [MTP-BF16](https://huggingface.co/Baekpica/Inkling-Small-GGUF/tree/main/MTP-BF16) | [Serial text/image/audio input](../../docs/models/inkling-small.md) |
| Step 3.7 Flash | `step35` | [Baekpica MQ83 + MTP + vision](https://huggingface.co/Baekpica/Step-3.7-Flash-Mixed-Quant-GGUF) | [Opt-in text banks/MTP, disk KV; images serial](../../docs/evidence/campaigns/2026-09/step37-serving-2026-09-13.md) |
| Ling-3.0-flash-VL | `bailingmoe3` | [Baekpica MQ-Q5 + BF16 mmproj](https://huggingface.co/Baekpica/Ling-3.0-flash-VL-Mixed-Quant-GGUF) | [Images, persistent banks, disk KV and YaRN](../../docs/models/ling3-flash-vl.md) |
| Ling-3.1-flash VQ | `ling31_vq` (GVQ1 release directory) | [Baekpica VQ experts + Q4_K/FP8 nonexperts](https://huggingface.co/Baekpica/Ling-3.1-flash-VQ-GGUF) | [Embedded MTP (two drafts), FP8 latent KV, native 262K in two banks or one MTP bank; 2K–64K measured](../../docs/models/ling31-flash-vq.md) |
| Ling-3.1-flash-1019 VQ | `ling31_vq` (GVQ1 release directory) | [Baekpica 1019 all-12-bit VQ](https://huggingface.co/Baekpica/Ling-3.1-flash-1019-VQ-GGUF) | [MTP, serving recipe and measured 2K–64K sweep](https://huggingface.co/Baekpica/Ling-3.1-flash-1019-VQ-GGUF#measured-on-dgx-spark-gb10) |
| Ling-3.2-flash VQ | `ling32_vq` (GVQ1 release directory) | [Baekpica 12-bit hVQ + Q4_K, BF16 mmproj](https://huggingface.co/Baekpica/Ling-3.2-flash-VQ-GGUF) | [Images and video, MTP (two drafts), 1M text with YaRN; 2K–64K measured](../../docs/models/ling32-flash-vq.md) |
| Beam-1.0 VQ | `beam_vq` (GVQ1 release directory) | [Baekpica VQ experts + Q4_K nonexperts](https://huggingface.co/Baekpica/Beam-1.0-501B-A23B-VQ-GGUF) | [Harmony output, FP8 full-layer KV, native 1M in one bank, serial DFlash2 drafting; 2K–64K measured](../../docs/models/beam-vq.md) |
| MiniMax-M3.1-Flash VQ | `minimax_vq` (GVQ1 release directory) | [Baekpica VQ experts + Q4_K](https://huggingface.co/Baekpica/MiniMax-M3.1-Flash-VQ-GGUF) | [Sparse attention, vision/video tower and DSpark](../../docs/models/minimax-vq.md). [GB10 measurements](https://huggingface.co/Baekpica/MiniMax-M3.1-Flash-VQ-GGUF#dgx-spark-performance). |
| A.X-K2 VQ | `axk2_vq` (GVQ1 release directory) | [Baekpica 9/10-bit VQ experts + Q4_K/Q8_0 nonexperts](https://huggingface.co/Baekpica/A.X-K2-VQ-GGUF) | [MLA with the DSA indexer, FP8 latent and key rows, native 262K in one bank, Hermes tools, no drafter; 2K–64K measured](../../docs/models/axk2-vq.md) |
| MiMo-V2.6-Flash-RL | `mimo2` | [Baekpica mixed quant](https://huggingface.co/Baekpica/MiMo-V2.6-Flash-RL-Mixed-Quant-GGUF) | [256K two-bank text and serial media; longer-context limits](../../docs/evidence/campaigns/2026-09/mimo2-serving-2026-09-25.md) |
| MiMo-V2.6-Flash-MOPD | `mimo2` | [Baekpica mixed quant](https://huggingface.co/Baekpica/MiMo-V2.6-Flash-MOPD-Mixed-Quant-GGUF) | [Own text/performance gates; drafting remains separate](../../docs/models/families.md#mimo-mopd) |
| MiMo-V2.6-Flash VQ (RL, UNCENSORED, MOPD) | `mimo2_vq` (GVQ1 release directory) | [Baekpica RL VQ](https://huggingface.co/Baekpica/MiMo-V2.6-Flash-RL-VQ-GGUF) / [UNCENSORED VQ](https://huggingface.co/Baekpica/MiMo-V2.6-Flash-RL-UNCENSORED-VQ-GGUF) / [MOPD VQ](https://huggingface.co/Baekpica/MiMo-V2.6-Flash-MOPD-VQ-GGUF) experts (R13+8 on 32 layers) + Q8_0 nonexperts | [FP8 full-layer KV, Q8_0 vision/audio, embedded MTP or DFlash, native 1M on the serial lane; 2K–64K measured](../../docs/models/mimo2-vq.md) |
| Gemma-4 26B A4B hVQ | `gemma4_vq` (GVQ1 release directory) | [Jlfn R13+8](https://huggingface.co/Jlfn/gemma-4-26b-a4b-vq-gguf) and [13-bit hVQ](https://huggingface.co/Jlfn/gemma-4-26b-a4b-hvq-gguf) experts + Q4_K nonexperts | [Sliding and full GQA, optional FP8 full-layer KV, native 262K, banks, partial reuse, disk KV and opt-in drafter. GB10 plain prefill/decode reached 1,115.5 / 40.94 tok/s at 7K and 882.1 / 25.61 at 128K. The contributor measured 2,635.6 / 42.6 with the opt-in tile on a 12 GiB RTX 4070 SUPER](../../docs/models/gemma4-vq.md) |
| Inkling-2-Small VQ | `inkling2_vq` (GVQ1 release directory) | [Baekpica 12-bit hVQ experts + Q4_K nonexperts](https://huggingface.co/Baekpica/Inkling-2-Small-VQ-GGUF) | [NVFP4 full-layer K/V, native 1M with K/V past 262K on the SSD, images, partial reuse, disk KV and snapshots, opt-in banks and DSpark drafter; 2K–64K measured](../../docs/models/inkling2-vq.md) |
| Naive-N0.5-Flash | `naive_n05_flash` | [Baekpica MQ87](https://huggingface.co/Baekpica/Naive-N0.5-Flash-Mixed-Quant-GGUF) | [Banks, partial reuse and disk KV; draft acceleration unqualified](../../docs/models/naive-n05-flash.md) |
| IQuest-Q1 | `iquest_q1` | [Baekpica mixed quant](https://huggingface.co/Baekpica/IQuest-Q1-Mixed-Quant-GGUF) | [Hybrid Q8 KV, banks and embedded MTP; bounded Spark thinking-mode gates](../../docs/models/iquest-q1.md) |

<a id="qwen-release-scope"></a>
<a id="glm-53-flash-release-scope"></a>
<a id="k2-horizon-375b-release-scope"></a>

Detailed [Qwen](../../docs/models/families.md#qwen-release-scope),
[GLM](../../docs/models/families.md#glm-53-flash-release-scope) and
[K2](../../docs/models/families.md#k2-horizon-375b-release-scope) artifact and
release scopes live in the [model-family guide](../../docs/models/families.md).
The [generated capabilities](../../docs/serving/capabilities.md) describe the runtime
plan; dated family gates retain their narrower workload boundaries.

### Video and audio generation

| Model | Format | Artifact | Runtime guide / scope |
|---|---|---|---|
| MiniMax-H3 | BF16 safetensors, FL2VA + Ref2VA | [Official checkpoint at 42ed227](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/42ed227ee7df40d41602854ae760620d6eb651fe) | [Experimental CUDA CLI and local video API](../../docs/models/minimax-h3/README.md); text, frame anchors and image/video/audio references |

H3 uses `h3-rs` and `h3-server-rs`. The selected download is **210.3 GB**;
see the [GB10 validation and timings](../../docs/evidence/campaigns/2026-10/minimax-h3-validation-2026-10-26.md)
for the tested workloads and their limits. Diffusion generation has its own
frame, resolution and denoise-step contract.
