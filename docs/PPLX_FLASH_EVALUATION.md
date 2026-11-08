# PPLX Decider Flash evaluation

Tested 2026-11-08. The user requested PPLX Decider Flash and then asked to use Hugging Face and llama.cpp instead of installing Ollama. The model was tested locally through the existing Vulkan runtime. The application's model registry, default policy and running services were not changed.

Interpretation: the results establish relative speeds for these configured pipelines, not intrinsic model superiority in quality. Removing a contact field can be appropriate when it is not needed. A subsequent matched simple-keep control below shows that the current model also loses the keyboard request, while PPLX's joint version retains it. The claim that the current model is categorically better in quality is not supported by this experiment.

## Cleanup objective

There is no target removal percentage. Remove routine greetings, sign-offs, irrelevant asides and redundant framing while preserving useful detail. A detail-dense message should remain largely intact. The earlier approximately 44–45% email reduction is an accepted example, not a quota, minimum or training objective.

## Native checkpoint versus GGUF

The [native checkpoint](https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.2) contains Safetensors weights, a separate decision head and Perplexity's Python implementation. It can be used without GGUF through that implementation; its documented accelerated path uses PyTorch/CUDA. That is a different runtime from the installed AMD/Vulkan llama.cpp setup.

llama.cpp loads GGUF weights. Perplexity publishes an [official Q8 GGUF](https://huggingface.co/perplexity-ai/pplx-decider-flash-gguf-v1.2), including the backbone and a padded decision head. We used that file, rather than a third-party conversion. No Ollama installation completed and no Ollama service was started. Its abandoned isolated setup attempt failed on a release-asset HTTP download before extraction.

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
.\.venv\Scripts\python.exe -m benchmarks.setup_pplx_flash
.\.venv\Scripts\python.exe -m benchmarks.evaluate_pplx_flash --output benchmark-results/pplx-joint-new.json
.\.venv\Scripts\python.exe -m benchmarks.evaluate_pplx_flash --pplx-grouping independent --output benchmark-results/pplx-independent-new.json
.\.venv\Scripts\python.exe -m benchmarks.evaluate_pplx_flash --variants binary --input benchmark-results/keep-markdown-input.md --output benchmark-results/pplx-email-new.json
.\.venv\Scripts\python.exe -m benchmarks.evaluate_pplx_flash --model current --variants guarded keep-veto --input benchmark-results/keep-markdown-input.md --output benchmark-results/current-email-new.json
```

Choose new output paths. The adapter runs in-process for this isolated benchmark and cannot preempt a native decode at the Python timeout; it is not a production HTTP provider. Context overflow is rejected without truncation. No GPU model is left loaded by these commands after completion.

Validation: 394 offline tests pass; Ruff lint/format checks and strict source typing pass. Setup was rerun to verify its pinned files and metadata extraction. No website/UI code was changed during this experiment.
