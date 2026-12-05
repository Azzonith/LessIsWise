# PPLX Decider Flash evaluation

The Windows web UI uses the official Flash v1.3 BF16 checkpoint, Perplexity's isolated protocol and the fused depthwise convolution. The [local setup](../local/README.md#web-ui) documents the running app. The numerical comparisons below describe the specified configurations, including earlier Decider and Flash experiments.

## Flash v1.3 with isolated questions

The v1.3 benchmark defaults to Perplexity's native `mode="isolated"` with the official BF16 checkpoint. One LessIsWise scoring request sends its original state once, followed by its questions. Each question attends to the state and itself. The state attends to the full question set, so the model recomputes it when the next dependent scoring round has different questions. The final review also receives the edited text. [Perplexity protocol](https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.3#several-questions-in-one-request).

The reference backend repeats recurrent work inside the linear-attention layers. The accelerated backend computes the context's recurrent state once per layer and uses it to start each question. It requires compatible PyTorch variable-length attention and Flash Linear Attention kernels. [Accelerated implementation](https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.3/blob/main/source/src/pplx_decider/fast.py).

The standalone Q8 control uses a checksum-pinned third-party GGUF and llama.cpp b12359 Vulkan. It applies v1.3's separate-question protocol and serves as a baseline for input repetition. The separate Decider 4B worker uses b11669. [GGUF conversion](https://huggingface.co/vblanco/pplx-decider-flash-v1.3-GGUF).

The same 2,761-character email used the guarded pruning policy, a 70% cutoff, and contact cleanup off in all runs on the RX 9070 XT. Each median covers three measured warm operations. The BF16 reference row is one warm observation.

| Model and runtime | Warm latency | Questions | Input tokens | Characters removed |
| --- | ---: | ---: | ---: | ---: |
| Decider 4B Q4_K_M, Vulkan | 4.02 s | 82 | 15,358 | 44.3% |
| Flash v1.3 Q8 separate, Vulkan | 14.17 s | 78 | 68,048 | 38.5% |
| Flash v1.3 BF16 isolated, ROCm reference | 109.65 s | 76 | 14,480 | 37.1% |
| Flash v1.3 BF16 isolated, ROCm packed kernels | 11.15 s | 76 | 14,480 | 37.1% |

The isolated runs used three sequences, one per dependent scoring round. Every accelerated output matched the reference output byte for byte and retained all labelled email details. The Q8 separate run omitted the supporting keyboard fault wording. At this stage, before the fused convolution, the accelerated isolated pipeline took 2.8 times as long as Decider 4B on this email.

Across the eight existing detail-dense and courtesy cases, both Decider 4B and accelerated isolated Flash retained all required and exact wording. Flash removed 34 of 36 labelled filler words and Decider 4B removed 36. Median elapsed time across the eight different cases was 491 ms for Flash and 529 ms for Decider 4B. Every source map validated.

Reproduce the official isolated reference trial from the project root with a PyTorch environment for the intended GPU. The Radeon is `cuda:1` in the tested ROCm environment because PyTorch enumerated the integrated Radeon first.

```powershell
.\.venv\Scripts\python.exe -m benchmarks.setup_pplx_flash --version 1.3
$env:PYTHONPATH = 'src'
.\.tools\pplx-v13-rocm\Scripts\python.exe -m benchmarks.evaluate_pplx_flash --model pplx-v1.3 --pplx-device cuda:1 --variants guarded --input benchmark-results/keep-markdown-input.md --output benchmark-results/pplx-v13-isolated-new.json
```

The ROCm reference environment used AMD's `torch 2.15.0+rocm10.2.0` and `torchvision 0.29.2+rocm10.2.0` wheels for `gfx1201`, Transformers 5.17.0, Safetensors 0.8.0, Pillow 12.3.0, and Hugging Face Hub 1.31.0. To reproduce the accelerated run in this checkout, use `.tools/pplx-v13-compiled/Scripts/python.exe` in the final command and add `--pplx-fast eager`. That environment adds Triton for Windows 3.9.0.post30 and Flash Linear Attention 0.6.0. The first kernel tuning run exceeded the ordinary 180-second processing deadline, so the benchmark allows a longer deadline for its excluded warmup. [AMD wheel index instructions](https://github.com/ROCm/TheRock/blob/main/RELEASES.md#installing-multi-arch-releases).

### Fused depthwise convolution

With `--pplx-fast fused`, the benchmark uses the same BF16 checkpoint and isolated question layout. A single Triton kernel reads each token and its predecessors, accumulates in FP32 registers, and writes BF16 output. The arithmetic preserves the upstream order and separate rounding of the multiply and add. The upstream convolution remains available with `--pplx-fast eager`.

On the RX 9070 XT, one convolution over a synthetic 8,122-token, 8,192-channel activation took 216 ms with the upstream implementation and 0.63 ms with the fused kernel. A same-process comparison alternated the kernels over three warm operations on the full email and a short synthetic VPN message. All decision probabilities, cleaned text and source maps matched exactly in every paired run. Outputs also matched the upstream implementation on all eight labelled detail-dense and courtesy cases.

| Workload | Upstream convolution | Fused convolution |
| --- | ---: | ---: |
| Full support email, 76 decisions | 11.02 s | 3.20 s |
| Short VPN message, 10 decisions | 317 ms | 242 ms |

Use `--pplx-fast fused` in the accelerated reproduction command above and choose a fresh output path. The timings exclude model loading and the first GPU kernel compilation.

### Cached token counts during planning

Protocol v4 tokenizes the document state and each question independently. The isolated provider caches their individual lengths while the planner considers different question groups. Requests above the model's sequence limit still use Perplexity's planner to compute the exact cost of splitting and repeating the state. The cache is cleared when the provider closes. All evaluators also classify categorical slots in one pass through the readouts.

In three warm paired BF16 fused runs per input on the RX 9070 XT, full email cleanup fell from 3.40 s to 1.75 s. The 335 token estimates took 1.69 s before the change and 67 ms after it. The short VPN message fell from 282 ms to 232 ms. Each run started with a fresh provider. Every paired run had the same token estimates, request wires, probabilities, cleaned text and source map.

### First request at a new sequence length

Flash Linear Attention benchmarks 25 configurations for query/key L2 normalization when its flattened token count reaches a new bucket. Changes to cleanup options can change the question count and reach another bucket with the same document. On the RX 9070 XT, a cold run of that kernel on 327,712 BF16 rows of width 128 took 44.09 s with autotuning and 0.58 s with the selected configuration. Both the normalized tensor and normalization factors matched bit for bit.

The web launcher supplies the measured `BT=8`, four-warp configuration through FLA's config cache on `gfx1201`. Other kernels use their usual Triton caches. After restarting the UI with the config, the same email took 3.15 s with routine boilerplate removal, 2.08 s with contact removal also enabled, and 2.04 s with paragraph grouping enabled as well.

### Word-candidate batching

On the 2,761-character email, the word stage proposed 413 edits after passage cleanup. The previous web run took 97.43 s and sent 128,604 tokens. Five candidate batches contained 17,757–29,298 tokens each. Windows reported about 8 GiB of shared GPU memory in use by the Flash process during that run.

The Flash web profile prefers at most 8,192 input tokens per batch of word candidates. An individual edit can still use the normal context budget. With exhaustive scoring, two successive runs through the web API took 15.97 s and 16.04 s, each with 133,608 model input tokens. The smaller batches repeat the shared context more often, while Windows reported only 0.08 GiB of shared GPU memory during both runs.

Because the isolated state attends to the questions in its batch, regrouping can change the output. On the 54 existing synthetic word regressions, 53 outputs matched exactly and none introduced a new labelled retention miss. The email's character reduction changed from 47.1% to 46.4%.

The comparison also tried sharing the rules across candidates and shortening the questions themselves. Sharing the rules reduced the token count but removed much less text. The short per-question version ran in 10.53 s and introduced 15 new labelled fragment misses on the word regression set, including measured values and constraints.

### Ranking word candidates

The Flash UI ranks candidates in groups of up to 12 when there are at least 64 proposals after passage cleanup. One categorical readout orders the deletions in each group. Up to two per group receive exact before/after scoring, followed by the combined edit and supplied-material checks. The decision inspector reports both the ranked and fully scored counts.

With the 8,192-token batch preferences and both cleanup options on, six warm paired runs on the 2,761-character email compared two and four candidates per group. Both ranked 336 proposals. Two candidates reduced exact scoring from 112 proposals to 56 and median end-to-end time from 7.44 s to 5.43 s. The output grew from 1,131 to 1,153 characters. Six of 64 synthetic cases exercised ranking. Across those six, two candidates retained eight additional labelled fragments, introduced zero new labelled misses, and removed two fewer labelled filler words. The other 58 produced identical text and source maps.

A separate binary screening question for each proposal used 38,336 tokens on the email. That experiment took 16.42 s at its tested cutoff. Ranking uses one readout per group and is the faster approach on this workload.

The initial ranking trial used format rules for parenthesized references and list labels. Two API runs took 7.25 s and 7.01 s, scored 124 of 372 available proposals and removed 44.1% of the email. In five of 13 synthetic composite inputs, the ranking path halved median elapsed time from 3.13 s to 1.46 s. Across those composites, it introduced no new labelled retention misses and removed the same total number of labelled filler words. The 54 short word regressions reproduced their previous outputs exactly.

### Semantic checks for retained values and references

The categorical word question asks whether a deletion changes what a retained value denotes or how a later reference can be resolved. The same criterion applies to prose, list entries and abbreviations. The ranking stage considers these edits under the ordinary source-range and budget rules. A trial that added the criterion only to the combined review still lost the abbreviation definition on the benchmark email. The version with the criterion in each word question retained both the original field name and the abbreviation definition on that input.

In the earlier four-candidate configuration, two web API runs took 8.19 s and 8.00 s and removed 44.5% of the email. The process ranked all 413 eligible proposals and fully scored 140. The two relevant field and reference examples stayed intact. Four additional synthetic examples kept the tested value and reference associations in prose, lists, and Russian text. One literal check changed from `not yet been confirmed` to `not been confirmed`. Verification of the 13 composite inputs found no new labelled retention misses and the same total filler removal as the previous ranking version. On 54 short cases there were no new labelled retention misses, 50 outputs matched exactly, and labelled filler removal changed from 181 to 180 words.

### FP8 precision trials

`--pplx-fast fused-fp8` stores convolution weights and inputs as E4M3FN FP8. It uses a weight scale per channel and an activation scale per token, accumulates in FP32, and writes BF16 output. On the RX 9070 XT, one layer on a synthetic 8,122-token activation took 0.61 ms in BF16 and 1.93 ms in FP8, including activation quantization.

`--pplx-fast fused-fp8-linear` uses E4M3FN FP8 for large linear layers and retains the BF16 fused convolution. The installed Windows ROCm build rejected the publisher's rowwise-scaled matrix multiplication. This trial uses a single scale per weight or activation tensor through PyTorch's `_scaled_mm`. Timings include activation quantization in both FP8 modes.

| Flash isolated precision | Full email | Short VPN message |
| --- | ---: | ---: |
| BF16 fused | 3.28 s | 275 ms |
| FP8 convolution | 3.30 s | 284 ms |
| FP8 linear layers | 3.02 s | 328 ms |

Each time is the median of three warmed operations. The BF16 and FP8 convolution runs alternated within one process. FP8 linear ran in a separate cohort on the same card. Peak PyTorch allocation on the full email was 6.40 GiB with FP8 linear layers, compared with 9.78 GiB in the earlier BF16 fused trial.

Both FP8 modes produced the same cleaned text as BF16 on the email, the VPN message, and all eight labelled detail-dense and courtesy cases. The FP8 convolution also produced the same source maps on the paired inputs. Its largest absolute probability difference on the full email was 0.064, with the same most likely answer in every slot. BF16 remains the default precision of the fused benchmark.

## Flash v1.2

Tested 2026-11-08. The experiment used the Hugging Face checkpoint and the existing llama.cpp Vulkan runtime.

Interpretation: the results establish relative speeds for these configured pipelines, not intrinsic model superiority in quality. Removing a contact field can be appropriate when it is not needed. A subsequent matched simple-keep control below shows that the current model also loses the keyboard request, while PPLX's joint version retains it. The claim that the current model is categorically better in quality is not supported by this experiment.

## Cleanup objective

There is no target removal percentage. Remove routine greetings, sign-offs, irrelevant asides and redundant framing while preserving useful detail. A detail-dense message should remain largely intact. The earlier approximately 44–45% email reduction is an accepted example, not a quota, minimum or training objective.

## Native checkpoint versus GGUF

The [native checkpoint](https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.2) contains Safetensors weights, a separate decision head and Perplexity's Python implementation. It can be used without GGUF through that implementation; its documented accelerated path uses PyTorch/CUDA. That is a different runtime from the installed AMD/Vulkan llama.cpp setup.

llama.cpp loaded Perplexity's [official Q8 GGUF](https://huggingface.co/perplexity-ai/pplx-decider-flash-gguf-v1.2), which includes the backbone and a padded decision head.

Pinned artifacts:

- Repository: `perplexity-ai/pplx-decider-flash-gguf-v1.2`, revision `2514d5f0b7fbbe1ee1bfec9ffb5801a60289b4cc`.
- File: `decider-flash-v1.2-q8_0.gguf`, 5,157,837,472 bytes, SHA-256 `ffb27ade8976765b0e6943a0b7f5f3fd0f7042d45ad90256a76d608bcd3942c2`.
- Reference tokenizer/configuration/head: native repository revision `9ff7cf9838e59df461c276b7699d56b244d2af58`.
- Existing runtime: llama.cpp b11669, Windows x64 Vulkan; device description verified as AMD Radeon RX 9070 XT.

## Correct protocol matters

The official GGUF card explicitly says stock llama-server's `/v1/systemone` implements an older protocol. A normal completion or that endpoint would not reproduce this checkpoint. The benchmark-only [adapter](../benchmarks/pplx_flash.py) therefore:

1. Reproduces protocol-v3 text framing, including literal special-token neutralization and one inline marker per question.
2. Uses noncausal full attention, leaving the model's linear-attention layers native. The GGUF metadata and live context both report noncausal attention.
3. Evaluates a complete sequence in one microbatch; no prefix is evaluated separately and reused for a bidirectional sequence.
4. Reads the specified code-token logits at each marker and applies the published temperature, 1.5539092221462472, exactly once before normalizing over valid options.

Prompt text, token IDs and marker positions match an independently run reference tokenizer/template on two synthetic fixtures, including Unicode and a literal marker in the input. On two additional questions, applying the original BF16 decision head to llama.cpp's marker hidden states differs from the GGUF Q8 head probabilities by less than 0.0001. These checks validate framing and readout; they do not establish whole-model parity against unquantized PyTorch over all inputs.

Independent-sequence answers were also checked against separate single-question calls and reversed packing order. The largest probability differences were 0.000153 and 0.000910 respectively, within the 0.001 numerical tolerance, with unchanged expected decisions. [Protocol/readout/isolation evidence](../benchmarks/results/pplx-protocol-validation-v1.json).

The [publisher recommends independent questions](https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.2#when-to-group-questions) for independent candidates. Both schedules were tested:

- **Joint:** one sequence containing the state and every question; questions can influence one another.
- **Independent:** one complete state-plus-question sequence for each question, with four isolated sequences packed per decode. Every sequence is recomputed in full; a noncausal prefix is never shared. Token usage includes the repeated states.

## Quality cases

The experiment uses 110 existing synthetic regression/development cases and eight additional [detail-dense/courtesy cases](../benchmarks/datasets/detail-dense-cleanup-v1.jsonl). The latter encode the clarified objective: preserve nearly all substantive text, remove ordinary greetings/sign-offs, preserve courtesy wording when it is itself supplied for review, and allow empty output for pure courtesy.

Two fixed policies were compared: the existing guarded role-and-check schedule, and the earlier binary keep-question trial. Cutoffs remain 0.7 for proposed removal; the PPLX checkpoint's saved temperature is used without fitting a task-specific calibration. Contact cleanup is enabled for legacy contact-policy regression datasets and disabled elsewhere to match their labels.

| PPLX Q8 schedule | Policy | Cases | Cases with missing required wording | Missing wording checks | Labelled filler words removed |
| --- | --- | ---: | ---: | ---: | ---: |
| Joint | Guarded | 118 | 4 | 5 | 615 / 662 |
| Joint | Binary keep | 118 | 6 | 11 | 646 / 662 |
| Independent | Guarded | 118 | 2 | 3 | 625 / 662 |
| Independent | Binary keep | 118 | 3 | 5 | 646 / 662 |

Every source map validates; explicitly exact wording has zero misses. Wording counts are diagnostics, not counts of lost facts or a semantic-accuracy percentage. The failures include omitted mixed phone/fault reports and environmental changes. The guarded joint path also drops a tenant-specific exception in one case. These need adjudication against the cleanup objective; office/background labels are not automatically release blockers merely because an older test calls them required.

Both schedules/policies preserve every labelled detail in all eight new cases. Ordinary greetings/sign-offs are removed in those cases; the all-substantive and wording-review examples remain unchanged, while the pure-courtesy example becomes empty. This demonstrates variable removal, not a fixed-length target.

Raw source-free reports: [joint](../benchmarks/results/pplx-flash-quality-v1.json), [independent](../benchmarks/results/pplx-flash-independent-quality-v1.json).

## Supplied email and repeated timings

Each row below has one excluded full-email warmup followed by three measured operations on the same 2,761-character Markdown input. Outputs are stable within every row and every source map validates. Both models run through in-process llama.cpp calls, excluding loading and HTTP. Only one benchmark GPU model is resident at a time. The existing guarded and keep-veto policies use unchanged prompts/cutoffs; PPLX uses the unchanged earlier binary keep prompt, including its document guard and final supplied-material check.

| Model and policy | Median seconds | Questions | Model input tokens | Output characters | Observed character removal |
| --- | ---: | ---: | ---: | ---: | ---: |
| Existing Decider Q4, guarded | 4.02 | 82 | 15,358 | 1,538 | 44.3% |
| Existing Decider Q4, keep-veto | 3.30 | 57 | 13,567 | 1,779 | 35.6% |
| PPLX Flash Q8, binary, joint | 5.35 | 46 | 9,251 | 1,599 | 42.1% |
| PPLX Flash Q8, binary, independent | 9.68 | 46 | 40,837 | 1,506 | 45.5% |

These are complete local pruning-operation times, not a single question's neural forward time. A preliminary two-question warm check took about 38 ms; that cannot predict whole-email latency. The current rows reproduce the existing output hashes, including the earlier user-approved guarded output.

The PPLX joint binary output retains the keyboard request and fault but removes the personal email despite contact cleanup being disabled. It also retains introductory framing, thanks and the sign-off. The independent binary output instead removes the keyboard request and its fault description, while retaining introductory framing. Both omit office relocation; the earlier approved guarded result does too. Thus the similar deletion percentages hide meaningful differences in what was selected.

The eight new objective-focused cases were also run through both existing policies: zero required/exact-wording misses for either. Existing guarded removes 36/36 labelled courtesy words; keep-veto removes 27/36. [Current-model detail-dense results](../benchmarks/results/pplx-current-dense-v1.json).

The earlier joint timing cohort overlapped part of an automated CPU test run and measured a lower 4.61-second median. It remains recorded with that limitation; the separate final v2 cohort above supplies the primary joint timing. No claim of general throughput or latency follows from these short local cohorts. Different model precision, attention protocol and runtime scheduling mean this is a comparison of installed alternatives, not an isolated model-architecture speed test. It does not measure Perplexity's native PyTorch/CUDA fast path or a PPLX Q4 build.

Evidence: [original pipeline comparison](../benchmarks/results/pplx-email-comparison-v1.json), [updated comparison with matched simple-keep control](../benchmarks/results/pplx-email-comparison-v2.json), [PPLX joint timings](../benchmarks/results/pplx-joint-runtime-v2.json), [PPLX independent timings](../benchmarks/results/pplx-independent-runtime-v1.json), [current model timings](../benchmarks/results/pplx-current-runtime-v1.json). The private HTML removal diff at ignored `benchmark-results/pplx-model-comparison.html` now includes all five configurations.

On this evidence, PPLX Flash Q8 is not adopted as a faster or better default for this pipeline. Its performance in another runtime, at another precision, or after task-specific calibration remains untested. The dedicated small-encoder experiment remains a separate proposal.

## Matched-policy control and interpretation

The earlier headline table compares the developed guarded/keep-veto production policies with the simpler keep-question trial on PPLX. That compares usable configurations, but it does not isolate the model's quality. To control the question strategy, the same binary keep trial was rerun on the current model: same full source, passage partition, question wording, cleanup settings, 0.7 removal cutoff and final supplied-material check. Each model still needs its own native prompt framing and published readout temperature. Three current-model operations followed one excluded full-input warmup; all outputs match the earlier binary output hash.

| Same binary keep strategy | Actual questions | Model input tokens | Median seconds |
| --- | ---: | ---: | ---: |
| Current Decider Q4, isolated branches with shared prefix | 46 | 8,877 | 2.25 |
| PPLX Flash Q8, joint sequence | 46 | 9,251 | 5.35 |
| PPLX Flash Q8, independent full sequences | 46 | 40,837 | 9.68 |

The current binary output removes the keyboard request and its fault description while retaining the unrelated chair aside. PPLX joint retains that request and fault and removes the chair aside. PPLX joint also removes office relocation and a personal email, but those omissions do not independently demonstrate lost useful information under the user's clarified objective. A missing contact field violated the benchmark's explicit retain-contact instruction, not a universal requirement that contact fields matter. Thus even this example does not support a blanket quality ranking.

[Matched current-model control](../benchmarks/results/pplx-current-binary-matched-v1.json). This remains a Q4 versus Q8 comparison with different attention/execution protocols; it is not a precision-matched model benchmark or a held-out semantic evaluation.

The token counts include model instructions, question/option text, shared or repeated state and later checks. The email itself is identical in every run and is never truncated. In the matched control, the initial current-model call uses 7,684 tokens (670 shared-prefix tokens plus 7,014 question tokens); the PPLX joint call uses 7,993 with its own framing/options. Final review adds 1,193 versus 1,258 tokens and includes different cleaned outputs. These differences sum to 8,877 versus 9,251. The 13,567 figure in the production keep-veto row additionally reflects a different policy with 57 actual questions. PPLX independent repeats the entire state for each question, explaining its much larger count.

Fewer counted tokens do not guarantee less work. The current causal path reuses the document prefix across isolated question branches. PPLX's noncausal full-attention layers evaluate the state and all questions together in the joint path; a long mutually attending sequence has a different cost from short isolated branches. In its independent path the full state must be evaluated separately for every question. Q8 versus Q4 also changes weight traffic and kernel choices. These are concrete workload differences and plausible speed contributors, not measured percentages of the slowdown. GPU kernel placement/timing and matched-precision ablations have not been profiled. In the median PPLX joint operation, 5.32 of 5.35 seconds is inside the scoring routine, so ordinary application orchestration is a small component; that timer includes native calls and Python batch/readout work, not synchronized GPU-only time.

The PPLX port adapts the required model protocol and tests joint/independent scheduling. It mostly transfers our existing policy wording; it has not received equivalent task-specific prompt development, cutoff calibration or runtime optimization. The compact shared-policy trial was only one rejected attempt to shorten repeated instructions. Its failure does not show that shorter PPLX inputs cannot work. The publisher's padding-free compiled CUDA fast path was not measured.

Working explanations for content-selection misses are prompt/cleanup-policy mismatch, an uncalibrated pruning cutoff, and question interactions in joint mode. The existing model is also a general decision model and benefits from prompts developed against it. Removing technical detail in a mixed contact/fault sentence is a genuine observed problem in some PPLX runs, but exact-fragment misses and optional contact/background deletions are not all semantic failures. Whole-model parity against the native PyTorch implementation remains unverified, so backend differences cannot be completely ruled out. A stronger comparison needs matched precision/strategies, separately calibrated cutoffs, semantic review of useful removals and retentions, and an untouched document set.

## Additional rejected trials

A single initial full-email run with the existing keep-veto policy removed the VBR version, server IP and supporting keyboard fault description. This configuration was not selected for adoption.

A separate compact shared-policy experiment moved the cleanup rules into the common state and shortened each passage question. It took about 2.03 seconds on the known email but removed the complete request and multiple technical details. It also removed the explicit request from a detail-dense development message. This is a failed quality trial, not a speed improvement at matched quality. The frozen prompt remains in [pplx_compact.py](../benchmarks/pplx_compact.py); private outputs remain ignored.

[Source-free initial and rejected trial evidence](../benchmarks/results/pplx-initial-policy-trials-v1.json).

## Reproduce

The setup command reuses b11669 and the existing isolated `gguf-tools` Python. It verifies the large model's pinned checksum and the reference files against the publisher's manifest.

```powershell
.\.venv\Scripts\python.exe -m benchmarks.setup_pplx_flash --version 1.2
.\.venv\Scripts\python.exe -m benchmarks.evaluate_pplx_flash --output benchmark-results/pplx-joint-new.json
.\.venv\Scripts\python.exe -m benchmarks.evaluate_pplx_flash --pplx-grouping independent --output benchmark-results/pplx-independent-new.json
.\.venv\Scripts\python.exe -m benchmarks.evaluate_pplx_flash --variants binary --input benchmark-results/keep-markdown-input.md --output benchmark-results/pplx-email-new.json
.\.venv\Scripts\python.exe -m benchmarks.evaluate_pplx_flash --model current --variants guarded keep-veto --input benchmark-results/keep-markdown-input.md --output benchmark-results/current-email-new.json
```

Choose new output paths. The adapter runs in-process for this isolated benchmark and cannot preempt a native decode at the Python timeout; it is not a production HTTP provider. Context overflow is rejected without truncation. No GPU model is left loaded by these commands after completion.

Validation: 394 offline tests pass; Ruff lint/format checks and strict source typing pass. Setup was rerun to verify its pinned files and metadata extraction. No website/UI code was changed during this experiment.
