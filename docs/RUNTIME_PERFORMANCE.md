# Current runtime bottleneck

The optional [Passages · faster mode](FASTER_PASSAGES.md) is now implemented. With reference-aware grouping and a conditional keep veto, the supplied Markdown message uses 57 questions and a 3.38-second median, retaining all declared details; the guarded comparison uses 82 questions and 4.04 seconds. Earlier measurements below describe their named historical schedules.

Measured 2026-10-25. The main cost is native evaluation of many long question branches. The model already returns option probabilities without generating answer text. A single decision is subsecond on this machine; a full pruning operation can contain dozens or hundreds of decisions and multiple dependent stages.

## Repeated measurements

### Current conditional passage checks

The native passage schedule now classifies roles first and asks the unchanged information/request questions only for spans whose enabled removal probability exceeds the cutoff. This is ordinary short-circuit evaluation of the existing deletion rule. A missing check cannot authorize deletion. Document-review protection, both vetoes for every possible deletion, final review, source mapping, prompts, and cutoffs remain in place. Audit fields for unasked checks are `null`, not invented zero probabilities. The execution marker is `role-then-candidate-guards-v1`; the prompt recipe remains `shared-span-actions-v3`.

On the same private sample, 47 role questions plus the document guard identify 18 possible removals. Those 18 receive both checks; the final document review adds one more question: **47 + 1 + 18 × 2 + 1 = 85**, compared with 143 previously.

| Passage workload | Full schedule after CPU fix | Conditional schedule |
| --- | ---: | ---: |
| Independent questions | 143 | 85 |
| Model input tokens | 23,804 | 15,832 |
| HTTP requests | 3 | 3 |
| Median elapsed time, three warm runs | 6.32 s | 4.11 s |

That is 41% fewer questions and 35% lower elapsed time on this sample, with the same output hash. [Conditional timing runs](../benchmarks/results/runtime-conditional-guards-v1.json) contain one excluded warmup and three measured runs. A separate one-run word-mode check also returns the same previous word-output hash; its 26.76 seconds is a verification observation, not a repeated word-speed estimate. [Word handoff check](../benchmarks/results/runtime-conditional-words-v1.json).

A live paired comparison of the complete and conditional schedules on 70 existing synthetic regression cases produced identical output text and source maps in every case, with zero labelled required-fragment misses in either schedule. Total questions fell from 579 to 357. [Paired comparison](../benchmarks/results/conditional-guards-regressions-v1.json). These are known regression cases, not held-out proof of safety. Contract tests also cover sync/async parity, word-stage handoff, protected ranges, unscored audit values, and missing-score retention.

The benefit depends on how many spans are retained by the role classifier. When nearly every span is proposed for deletion, few checks are skipped and the additional dependent round can add latency. Planning reserves the worst-case guard requests and token budget before inference.

### Earlier measurements: CPU fix with all passage checks

Hardware: AMD Ryzen 7 9800X3D, Radeon RX 9070 XT, llama.cpp b11669 Vulkan, installed Decider 4B v3 Q4_K_M. Runtime device enumeration confirms `Vulkan0` is the RX 9070 XT, not the integrated GPU. We did not replace the runtime, weights, or GPU configuration.

The existing local test message has 2,647 characters. Boilerplate cleanup is enabled, redundant contact cleanup is disabled, passage cutoff is 70%, and word cutoff is 90%. Each table entry is the median of three sequential warm runs; one full-message warmup per mode is excluded. Before/after comparisons below both follow the passage-to-word handoff correction and use identical prompts, thresholds, batches, native instrumentation, and weights. They isolate the CPU wire-construction change. This is one known example on a shared desktop, not a throughput or quality benchmark.

| Mode | Before CPU fix | After CPU fix | Application time outside provider, before → after | After native worker time |
| --- | ---: | ---: | ---: | ---: |
| Passages | 6.72 s | 6.32 s | 0.47 → 0.06 s | 6.22 s |
| Passages → words | 30.72 s | 29.40 s | 1.59 → 0.34 s | 28.71 s |

All before/after output hashes agree within each mode; source maps validate in every run. Passage output is 1,427 characters, and word mode returns 1,391. The extra word stage therefore removes 36 additional characters on this sample. Its correctness has not been established by this timing exercise.

Evidence: [comparison summary](../benchmarks/results/runtime-comparison-v1.json), [before runs](../benchmarks/results/runtime-before-wire-v1.json), [after runs](../benchmarks/results/runtime-after-wire-v1.json). Reports contain only hashes, counts, and timings; the private source/output remain outside tracked files.

## Where the work goes

| Stage in word mode | HTTP scoring requests | Independent question slots | Model input tokens | Median provider time |
| --- | ---: | ---: | ---: | ---: |
| Passage decisions and document guard | 2 | 142 | 22,669 | 6.03 s |
| Retained-text word/pair candidates | 8 | 355 | 99,572 | 19.61 s |
| Combined word-edit reviews | 8 | 40 | 13,465 | 3.12 s |
| Final supplied-material check | 1 | 1 | 1,129 | 0.27 s |

There are 47 passage spans. Each span receives role, information, and request judgments; the document guard adds one question. Scalar probability readouts are not separate native questions when they share a categorical distribution. Passage-only mode uses 143 actual slots including its final review, 19 question decode groups, and 23,804 input tokens. Of those tokens, 21,515 are question suffixes; the original shared source prefix is only 638 tokens per passage request. The final review also includes edited text.

The runtime processes at most eight independent question branches in each native decode. Additional groups run successively. Each stage/batch starts a new request and re-evaluates its prefix; no cross-request KV cache exists. Dependent reviews cannot all be submitted before their proposed output exists. Word candidates and word reviews use the **1,427-character passage output**, not the original 2,647-character message. The final document check intentionally compares against the original.

After the CPU correction, native worker time accounts for about 98% of end-to-end time in both modes. HTTP/client overhead, tokenization, rendering, and planning are secondary on this sample. The raw `timings` fields measure wall time in native calls, tokenization, readout, and orchestration. They are not synchronized GPU kernel timings: asynchronous runtime work can be charged to a later decode/readout call. In particular, the small prefix-call time must not be read as a complete isolated measurement of prefix GPU work. Whole-worker and end-to-end totals are the useful attribution here.

## What was fixed

- Staged word planning now waits for actual passage output. The original is indexed for the audit, but no speculative word/pair plan or full fine-stage cost estimate is constructed there. Fine budgets are checked on retained text.
- Every UI model selection runs a passage stage before word compression, even when both removal flags are disabled. Library callers can choose `passage_first=True`; strict standalone word profiles remain available.
- Native wire construction no longer computes unused edit hunks for passage questions or full-document reviews. Necessary hunks use exact prefix/suffix comparisons in C-backed string operations instead of per-character Python scanning. Unicode property tests compare the resulting boundaries against an independent reference and reconstruct the exact edited text.
- Worker responses expose source-free timing/token diagnostics, and `benchmarks/profile_runtime.py` records per-stage client and worker workload.

No prompt shortening, threshold reduction, review removal, question merging, or model replacement was used to obtain the measured improvement.

## Why published millisecond claims differ

A direct probe on the same full message asked one binary question: whether it reports a technical problem. Five sequential warm calls, after one excluded warmup, had a **0.184-second median**, with 673 input tokens, one decision slot, and zero generated tokens. [Single-decision evidence](../benchmarks/results/runtime-single-decision-v1.json) records the exact question and method. This establishes local single-question latency, not the cost or quality of cleaning a document.

The publisher's reported 5.2 ms support-ticket example uses a 4B model on an NVIDIA B300 with CUDA graphs and `torch.compile`. Its other speed examples explicitly specify short contexts and small question sets. Those hardware, serving, and workload conditions differ from this quantized Vulkan pipeline with hundreds of question branches. [Publisher's performance conditions](https://github.com/Mapika/decider/blob/main/docs/RESULTS.md#speed) support the comparison; the [GGUF card](https://huggingface.co/Mapika/decider-4b-GGUF) describes the option-logit readout.

The local result supports a subsecond expectation for an individual short decision. It does not support a subsecond promise for the current full passage/word workflow. Removing autoregressive generation avoids an answer-generation loop; source and question tokens still require model evaluation.

## Next experiments, in priority order

The [one keep-probability question trial](KEEP_PROBABILITY.md) now evaluates a simpler alternative to role classification and local guards: 49 questions and 2.43 seconds on the known sample, with less labelled filler removal across the aligned 90-case set. It is a benchmark prototype, not the active application policy.

1. **Completed 2026-11-09:** [groups of 8/16/32](NATIVE_GROUPS.md) were measured with unchanged semantic questions. The larger settings are slower and use more GPU memory on both inputs. Outputs/maps match across 128 cases and all three strategies, but numeric scores drift. Keep eight; the profile setting is now explicit and configurable. This experiment provides no speedup.
2. Evaluate fewer/shorter passage judgments against the frozen semantic and downstream-QA sets. Repeated instructions dominate token volume. Combining checks or moving instructions changes the model's prompt and requires quality validation; an earlier instruction-lifting experiment already produced wrong decisions.
3. Compare a cheaper fine-edit strategy against the current single-word-plus-pair proposals. Candidate scoring is the largest word-mode cost; global review alone is not the bottleneck. A dense token classifier would be a separate model/architecture project.
4. Measure source-prefix reuse across requests after the first three items. Repeated source tokens are a smaller fraction of this particular workload than question suffixes. Reuse also needs correct invalidation when the retained text changes.

The remaining items are proposed follow-ups, not implemented speed claims. Automatic document chunking is a separate gap described in [input limits](INPUT_LIMITS.md). [Current project priorities](IMPROVEMENT_PLAN.md) place input preflight and consolidated semantic acceptance before further optional pipeline expansion.

## Reproduce

With the existing worker running and the private input file available locally:

```powershell
.\.venv\Scripts\python.exe -m benchmarks.profile_runtime --input benchmark-results/spacing-input.txt --output benchmark-results/runtime-new.json --label current --repeats 3
```

Use `--modes passages` for the faster measurement, or `--contact-cleanup` to test that policy separately. Outputs must be new files. The profiler writes partial results after each measured run and never serializes source text, edited text, or probabilities. Use `docs/TASKS.md` to track ongoing work.
