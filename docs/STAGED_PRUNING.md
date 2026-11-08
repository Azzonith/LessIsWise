# Sentence/line roles, then word edits

**Legacy comparison path.** The active UI default uses [shared native scoring](SHARED_SCORING.md), not the separate contact pass described below. See [current state](CURRENT_STATE.md).

`PruningPolicy.word_pruning(remove_boilerplate=True)` runs recipe `staged-roles-v2` through the local Decider adapter. The UI calls this **Passages → words · experimental**. The Python/CLI default remains the strict word profile unless boilerplate removal is enabled.

The independent opt-in [redundant contact policy](CONTACT_DETAILS.md) uses `staged-contact-roles-v3`; it can also enable passage decisions without boilerplate removal. With both options enabled, the original four-role boilerplate pass runs unchanged, followed by contact-only decisions on retained eligible passages. The contact pass uses five roles but removes only a contact-role winner above 0.7. Removed boilerplate and protected review material are never reconsidered. In sentence mode with that option, `sentence-contact-roles-v3` reuses the role stages and final material check while skipping fine edits. The four-role winner recipe described below remains unchanged when contact removal is off.

## Execution

1. Split nonempty lines into syntactic sentence ranges. There are no semantic keyword lists or footer patterns. Caller-protected ranges prevent intersecting passage removals.
2. Compare the original message with the version after removing each passage. One categorical decision distinguishes case information, redundant communication preambles, routine notices/social wording, and material requested for review/rewriting. The four scores sum to one. A role needs more than 70%; ties and less-confident winners are uncertain and retained. Preambles and routine ancillary material can be removed. Confirmed review material is protected from fine edits. For uncertain passages, exact protection is applied only when the review-material score is not the least likely role. Uncertainty among non-review roles blocks whole-passage deletion but permits independently checked fine edits. Caller protections always apply.
3. Render the retained text, project protections into its coordinates, and build fresh word/pair candidates there. Removed passages receive no word scores. Fine edits require preservation above 0.9 and every information-loss vote below 0.1, including the combined subject, value, constraint and relation checks. Empty lines left by whole-line removals are removed with their unprotected separator; maps still identify every copied source character.
4. For a changed, nonempty output, check whether material requested for assessment or rewriting is missing/altered. A majority verdict (>50%) of either no review task or preserved review material is required. Otherwise the complete original is restored, with no partial deletion. This check does not certify general factual accuracy. An empty output approved entirely by ancillary-role decisions is allowed.
5. Compose the final→retained and retained→original source maps. Unicode offsets, CRLF, inserted separators, and exact caller protections remain valid. A transport/score failure in either stage retains the complete original unless strict mode raises.

Planning is offline and contains only the initial role requests. It reserves the contact stage (when enabled) and final material check. Fine candidates, context limits, cost estimation, and combined-review budgets are always deferred until the retained passage text is known. The UI requests passage-first word execution even with both cleanup flags disabled. Dynamic requests, retries and their reported usage count against the same execution limits. Sync and async use the same staged generator.

`Question.options` and `option_index` represent scalar readouts from one categorical distribution. The local adapter deduplicates the shared prompt and reads exact option-letter logits: A/B/C/D for passage roles and A/B/C for the final supplied-material check. All option scores for a decision stay in one request and come from the same completion. It does not generate a role label and parse the text. Its choice temperature is the publisher's fitted 2.098 for Decider 4B, separate from the 2.795 binary readout. Neither is calibrated for this quantization and pruning task. Other adapters reject categorical requests explicitly until that wire support is implemented.

The audit includes the exact role recipe, original passage ranges and role distributions, word-pass eligibility per passage, stage counts, fine candidates mapped back to original coordinates (including discontiguous source ranges), combined checks, final material check, and applied removals. Rollback clears all applied-removal flags. The UI distinguishes decision scores from actual native prompts and shows roles separately from word-deletion scores.

## Redundant introductions and uncertainty

The earlier recipe classified the user's introductory sentence as about 50.3% ancillary, 42.1% substantive, and 7.5% review material. It was below the 70% deletion cutoff. A blanket uncertainty rule then prevented any word scoring, so the sentence remained exact without a word-level keep decision. Version 2 separates uncertainty about deletion from uncertainty about needing verbatim review material.

The final role taxonomy gives redundant communication preambles their own category, separate from routine notices. Case information explicitly includes priority, history, unique issue details, and required actions. A preamble is removable only when it introduces communication without losing case information; a sentence containing the sole issue identifier must stay. This is a model instruction, not a vocabulary matcher or a replacement string. Thresholds remain 0.7 for roles and 0.9/0.1 for fine edits. On the exact input the final model scored the introduction 88.4% preamble and the urgency statement 97.2% substantive. An earlier ablation that merely enabled fine scoring still retained the introduction: deleting `decided to` scored only about 80% preservation, below the unchanged fine cutoff. No global threshold was lowered to force that edit.

The [seven-case preamble development/smoke set](../benchmarks/datasets/preamble-scope-v1.jsonl) contains a generic preamble, four contrasting substantive communication cases, and two further introductory formulations authored before their first model run. The [final four-role results](../benchmarks/results/preamble-roles-v2.json) retain all labelled required fragments in staged mode while removing all three labelled preambles. The escalation decision, contact history and sole-fact sentences are unchanged. These are small developer-authored cases, not an independent semantic-accuracy benchmark. The [final ten-case regression report](../benchmarks/results/preamble-regression-v2.json) records 71/79 labelled filler words removed, all labelled constraints/priority retained, and one literal-fragment mismatch from article removal (`delete the backup` → `delete backup`). One printing notice is retained. An [intermediate three-role variant](../benchmarks/results/preamble-regression-v1.json) lost `not urgent` and was rejected; it is not the deployed taxonomy. Earlier raw reports remain intact.

The original 359-character UI template now yields 173 characters: the redundant introductory sentence, greeting and confidentiality footer are removed, while the fault, timing, help request, urgency, phone and email remain. That private input is not stored in benchmark datasets.

## Operating cutoffs and measured limits

The [thirteen-case development set](../benchmarks/datasets/staged-calibration-v1.jsonl) extends previously used development labels with the observed `draft contract` type loss. The fixed word-cutoff candidates were (0.5, 0.5), (0.8, 0.2), and (0.9, 0.1). Initial selection was the most permissive candidate with zero required-fragment failures. The 0.5/0.5 [initial staged run](../benchmarks/results/staged-development-v1.json) still lost required wording. The [0.8/0.2 run](../benchmarks/results/staged-calibration-080-v1.json) retained every labelled required fragment. However, subsequent [metadata smoke cases](../benchmarks/results/staged-metadata-smoke-v1.json) exposed losses of `only` and an `except` condition. The [predeclared stricter 0.9/0.1 fallback](../benchmarks/results/staged-metadata-conservative-v1.json) retained all labelled fragments in those four cases, so that is the deployed fine operating point.

The initial 0.5 passage cutoff also removed an urgency statement from the user's complete template (ancillary score 0.608). It was raised to 0.7, which keeps that uncertain passage verbatim. No keyword guard was added. The private template was tested locally and is not included in datasets. These adjustments consume validation evidence: they are development of conservative operating points, not a formal probability-calibration study or an independent held-out accuracy estimate.

Six [smoke cases](../benchmarks/datasets/staged-validation-v1.jsonl) were written before their first run. The [first run](../benchmarks/results/staged-validation-v1.json) exposed lost `only`, altered review material, and a role error deleting a notice under review. Those cases subsequently became regression evidence while the final material check was completed. An [intermediate run](../benchmarks/results/staged-validation-final-v1.json) removed all 48 labelled filler words and restored the original notice-under-review, but still lost articles and the noun `ticket`. A [ten-case final smoke set](../benchmarks/datasets/staged-final-smoke-v1.jsonl) combines those six cases with the four metadata cases; its [final report](../benchmarks/results/staged-final-v1.json) uses the deployed cutoffs and line rendering. It is regression evidence, not held out. Earlier intermediate reports are retained, including a run that accidentally coupled the final material-check threshold to the stricter role cutoff; the deployed final check uses its own majority rule.

Known failure: a standalone confidentiality footer is still classified as substantive by this role recipe, even though the same footer can be removed when attached to a real message. The old sentence mode removes that standalone example. The model also continues to misclassify some review material; the final check catches the observed smoke failure but can itself be wrong. Stricter word cutoffs improve observed retention while reducing word-level compression. Raw earlier reports remain intact.

Example usage:

```python
policy = PruningPolicy.word_pruning(
    remove_boilerplate=True,
    word_delete_threshold=0.9,
    word_retain_threshold=0.1,
)
```

Re-run the final smoke set with a new output filename:

```powershell
.\.venv\Scripts\python.exe -m benchmarks.word_eval --dataset benchmarks/datasets/staged-final-smoke-v1.jsonl --remove-boilerplate --encoding o200k_base --output benchmark-results/staged-new.json
```
