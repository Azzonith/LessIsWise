# Faster passage scoring

Implemented 2026-10-25. Select **Passages · faster** with **Decider 4B · shared scoring** in the running UI. The existing **Passages · fast** default remains available for comparison. This is an optional experimental operating point, not a universal accuracy or latency guarantee.

User calibration (2026-11-08): the earlier roughly 45% email reduction is considered solid. Future speed work should match that cleanup/retention balance rather than treating the newer 35.6% result as the quality target. This does not mean forcing the same deletion percentage on every input. [Smaller encoder research and next experiment](ENCODER_COMPRESSION.md).

## Decision path

1. Ask one two-outcome question per eligible span about the effect of deleting it: loss of needed content, or removal of permitted expendable material. The loss probability is the keep score. Every substantive topic and request matters, including indirect secondary requests and facts explaining them. Cleanup options and tone requirements are expressed in the options.
2. Only when removal probability exceeds the passage cutoff, ask a separately phrased binary keep question. A keep-check score of at least 0.5 vetoes deletion. Missing checks cannot authorize deletion. At the default 70% removal setting, primary keep must be below 0.3 and the keep check below 0.5.
3. Keep the existing document-review guard, caller protections, final supplied-material check, exact rendering, budget/deadline handling, and rollback behavior. Word-mode library callers rebuild word candidates on retained passage output, as before.

This uses one initial score plus at most one confirmation per possible deletion. It is not the initial unverified one-question prototype. The production prompts exactly match the tested candidate and confirmation; contract tests check every boilerplate/contact/tone setting.

The faster strategy also uses `english-source-references-v1` grouping. Coordinated clauses referring back through third-person pronouns, and consequence clauses starting with “so,” stay attached to their preceding clause. These are syntactic boundaries, not semantic deletion rules. This prevents a retained pronoun clause from being detached from the clause introducing its antecedent within the same sentence. It is a conservative English heuristic, not a complete coreference parser. The existing guarded strategy retains its earlier segmenter.

Prompt recipe: `shared-keep-loss-veto-v1`; execution marker: `loss-then-keep-veto-v1`. The checkpoint, runtime, temperatures and eight-question native grouping are unchanged. The UI shows the actual keep score and optional keep check; unasked checks are absent/null.

## Supplied Markdown email

The known 2,761-character user message was evaluated with boilerplate cleanup on, contact cleanup off, and the 70% cutoff. One warmup per strategy is excluded; medians are over three alternating measured runs on the existing local machine.

| Metric | Existing guarded mode | Faster mode |
| --- | ---: | ---: |
| Median end-to-end time | 4.04 s | 3.38 s |
| Actual model questions | 82 | 57 |
| Model input tokens | 15,358 | 13,567 |
| Output characters | 1,538 | 1,779 |
| Declared retention checks missing | Office relocation | None |

The 57 questions are 42 span scores, one document guard, 13 conditional keep checks, and one final review. All three measured faster outputs are identical, with valid source maps. They retain the technical incident facts, the office relocation, the keyboard request and its supporting fault description. Coffee/parking small talk, the chair aside, family aside and generic footer are removed. The family sentence is removed as a coherent unit; no orphaned “helping her move” clause remains.

The result is intentionally conservative: some communication framing and thanks remain, and requester contact fields remain with contact cleanup disabled. It is not exhaustive PII removal or maximum compression. The test establishes behavior on this example, not general safety.

[Source-free paired timing evidence](../benchmarks/results/keep-faster-runtime-v1.json). Private source, cleaned Markdown, maps and highlighted HTML remain under ignored `benchmark-results/`.

## Wider checks and rejected variants

The integrated path was run on 110 synthetic cases: 70 existing regressions, 20 predeclared passage-evaluation cases, and 20 additional cases frozen before candidate selection. The latter became development/regression evidence during refinement; these are not untouched held-out data. Contact cleanup settings match each dataset's labels.

- Zero labelled required-fragment or exact-wording misses; source maps validate in every case.
- 388 of 626 labelled filler words removed. Some ancillary wording remains; retention alone does not establish useful compression or semantic safety.
- 387 contract tests pass, covering protections, cutoff ties, conditional checks, budgets, sync/async word-stage handoff, UI routing and syntax grouping. Lint, formatting and strict type checks pass.
- The local UI was checked for mode selection, model compatibility, diff/plain-text switching, score inspection and the supplied email output.

[Integrated regression evidence](../benchmarks/results/keep-veto-integrated-v1.json).

The direct yes/no keep prompts failed the secondary request. A two-outcome deletion-loss prompt fixed the supplied retention checks but lost case-specific instructions and a configuration value elsewhere. Its [90-case results](../benchmarks/results/keep-loss-quality-v1.json) and [additional-case results](../benchmarks/results/keep-loss-validation-v1.json) are retained, rather than presented as a success. Adding the conditional keep veto repaired those labelled failures in the [candidate comparisons](../benchmarks/results/keep-loss-veto-quality-v1.json) and [additional-case checks](../benchmarks/results/keep-loss-veto-validation-v1.json). A subsequent UI review found the orphaned clause, motivating the final reference-aware boundaries. The final integrated report above covers those boundaries too.

No production rule looks for example-specific names, products, devices, locations or phrases to decide what to remove. Prompt choices were developed with the known example and tested against other topics; representative deployment evaluation and downstream QA remain future work.

## API and CLI

The UI/API accepts `mode: "sentences-fast"`; responses normalize the output mode to `sentences` and include `passage_strategy: "keep-veto"`. Unsupported legacy models reject this mode before inference; the UI disables it for those models. `/api/status` exposes `supports_fast_passages`.

Python callers can use `PruningPolicy.model_driven(shared_scoring=True, passage_strategy="keep-veto", remove_boilerplate=True)`, or the same strategy with `PruningPolicy.word_pruning(...)`. It requires a categorical shared-scoring provider. Strict fine-word planning resets the passage strategy internally; it never reprocesses the original as fine-stage input.

```powershell
.\.venv\Scripts\python.exe -m lesswise prune input.txt --provider local --local-profile local/decider-4b-shared-profile.json --policy-profile model-v1 --shared-scoring --passage-strategy keep-veto --remove-boilerplate --max-requests 128 --deadline 180
.\.venv\Scripts\python.exe -m benchmarks.evaluate_fast_passages --output benchmark-results/fast-check-new.json
```

The UI default and Python/CLI default passage strategy remain `guarded`. Choose the faster mode explicitly. Retained wording and timing depend on the text and settings; fewer question slots do not guarantee faster execution on every workload.
