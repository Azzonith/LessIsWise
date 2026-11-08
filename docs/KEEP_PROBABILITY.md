# One keep-probability question per passage

An improved keep-score path with a conditional veto is now integrated as **Passages · faster**. See [the implemented faster mode](FASTER_PASSAGES.md) for its behavior, checks and limitations. This page preserves the earlier unverified one-question trial and its failure evidence.

Evaluated 2026-10-25. A three-category passage classification is not required by the model or the app's extractive renderer. We can ask one policy-aware binary question for each eligible span and use its yes probability as `P(keep)`. This trial replaces both the role distribution and the separate span-local information/request checks. It remains isolated in the benchmark; the running application still uses the conditional role schedule.

## Question and decision

The question asks whether the selected span should remain, while spelling out the enabled cleanup rules and the requirement to preserve useful facts, real topics/requests, constraints, uncertainty, possible causes, and supplied wording under review. A mixed span with any needed content stays. Contact cleanup and tone settings are part of those instructions; category labels are unnecessary for expressing the policy.

The native adapter reads the yes/no option logits directly. It does not ask the model to generate a percentage or parse a number from prose. This is a binary decision probability, not an intrinsic importance score or the fraction of the document to retain.

At the existing 70% removal setting, the trial deletes only when `1 - P(keep) > 0.7`, equivalently `P(keep) < 0.3`. Ties stay. The numerical cutoff is an initial operating choice; a new binary question needs its own evaluation rather than assuming the old category/guard thresholds transfer unchanged.

The trial retains the same document-review guard and final supplied-material check, caller protections, syntactic span boundaries, source-only rendering, and source-map validation. On the 47-span example that means at most **47 passage questions + two document questions = 49**. There are no separate information/request questions per span. The prototype runner is passage-only; it has not replaced the app's staged word executor or production budgeting/error paths.

## Measured runtime

The same known 2,647-character local message was run through both variants, alternating order. One full-message warmup per variant is excluded; the table reports medians of three warm runs. Boilerplate cleanup is enabled, redundant contact cleanup is disabled, and the checkpoint, Vulkan runtime, and machine are unchanged.

| Metric | Active conditional role schedule | One binary keep question |
| --- | ---: | ---: |
| Model questions | 85 | 49 |
| Model input tokens | 15,832 | 9,336 |
| Median end-to-end time | 4.13 s | 2.43 s |
| Output characters | 1,427 | 1,368 |

This is about 41% lower latency on one example. The outputs differ, so it is a policy-quality experiment rather than an output-equivalent runtime optimization. The smaller output on this message does not imply greater compression on other inputs. [Source-free timing evidence](../benchmarks/results/keep-probability-runtime-v1.json) includes the exact fixed question; neither source nor output text is stored in that report.

## Retention and compression

The first fixed prompt was compared with the current schedule on 70 existing regression cases and the 20 predeclared passage-evaluation cases. The 70-case comparison enables boilerplate/contact cleanup. The 20-case comparison disables contact cleanup to match its retention labels. No prompt or threshold tuning was performed after inspecting these outcomes.

| Metric across the aligned 90 cases | Active schedule | Binary keep trial |
| --- | ---: | ---: |
| Labelled required-fragment misses | 0 | 0 |
| Labelled exact-wording misses | 0 | 0 |
| Labelled filler words removed | 447 / 494 (90.5%) | 287 / 494 (58.1%) |
| Total actual model questions | 580 | 400 |

The simple question is viable, and this version retains more labelled filler overall. Neither zero fragment misses nor a fast runtime establishes general semantic safety; retaining everything would also pass a retention-only check. Compression is therefore measured alongside retention. These cases have been used in earlier policy work, and no downstream reader QA was rerun for this trial.

Evidence: [policy-aligned comparison](../benchmarks/results/keep-probability-comparison-v1.json), [regression run](../benchmarks/results/keep-probability-quality-v1.json) (use its first 70 regression rows), and [20-case evaluation with contact cleanup disabled](../benchmarks/results/keep-probability-qa-v1.json). The initial combined report is retained unedited: it ran all cases with contact cleanup enabled and consequently recorded one current-policy contact-field retention-label mismatch. The aligned comparison uses the matching cleanup setting for those 20 cases; that mismatch is not presented as lost substantive information.

## Decision and next work

### Additional supplied Markdown example: failed retention

A later supplied Markdown email was tested verbatim, including emphasis, mailto links, lists, and signature breaks. With boilerplate cleanup enabled and contact cleanup disabled, the binary prototype took 2.36 seconds median, used 46 questions (44 spans plus two document checks), and removed 44.1% of source characters. All three measured runs agreed and source maps validated.

It nevertheless removed a legitimate secondary request and its supporting issue description, while retaining unrelated furniture small talk and some thanks. Technical incident details survived. The active role/guard schedule retained the secondary request but removed useful office-relocation context. Neither variant passed all declared retention checks. [Source-free smoke evidence](../benchmarks/results/keep-markdown-smoke-v1.json) records the failure; the source and outputs are local ignored artifacts.

The binary keep scores were 0.198 for the secondary request, 0.247 for its issue description, and 0.350 for the unrelated aside. The default keep cutoff is 0.3. Lowering the cutoff would retain the request but also retain the aside; raising it enough to delete the aside would still delete the request. This ordering needs better model judgments, not just a single cutoff adjustment. Passing the earlier 90-case retention checks did not predict this case. Formatting differs from the earlier plain-text input, but a controlled formatting comparison has not been run, so formatting alone is not established as the cause.

### Adoption status

The current extra categories/checks are an empirical design choice, not a fundamental requirement. One well-specified keep question can express the complete deletion decision. The fixed trial gives a credible simpler architecture and a useful faster operating point, with a different compression level. It has not been promoted to the default.

Next, use a separate calibration set to refine the keep question/cutoff against an explicit retention-versus-compression target, then validate it on untouched inputs and downstream QA. Production adoption also needs the existing execution-budget, rollback, staged-word, audit, and UI contracts. Sharing repeated policy instructions in the prefix is a separate possible speed experiment; it would change the prompt layout and must be tested too.

## Reproduce

```powershell
.\.venv\Scripts\python.exe -m benchmarks.keep_probability --output benchmark-results/keep-new.json
.\.venv\Scripts\python.exe -m benchmarks.keep_probability --dataset benchmarks/datasets/passage-qa-evaluation-v1.jsonl --no-contact-cleanup --output benchmark-results/keep-qa-new.json
.\.venv\Scripts\python.exe -m benchmarks.keep_probability --input benchmark-results/spacing-input.txt --no-contact-cleanup --output benchmark-results/keep-runtime-new.json --repeats 3
```

Outputs must be new files. Interrupted quality runs can use `--resume` only with matching question, trial version, cutoff, cleanup settings, and dataset hashes. The first command uses contact cleanup for all cases; interpret its evaluation contact labels accordingly, or use the second command for that set. Five mechanical tests cover cutoff ties, exact protections/source mapping, document review, and final-check rollback. The full suite has 369 passing tests; lint, formatting, and type checks pass.
