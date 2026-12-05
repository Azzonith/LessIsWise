# Contextual word/span pruning

The Flash v1.3 web UI uses **Passages** by default. **Passages → words · experimental** applies the same passage policy and then scores word or pair deletions on the retained text. The staged passage recipe is `shared-span-actions-v3` and the fine-edit recipe is `word-edits-v3`. See [current state](CURRENT_STATE.md), [span actions](SPAN_ACTIONS.md), and [Flash evaluation](PPLX_FLASH_EVALUATION.md).

## Word decisions and web controls

Every eligible word occurrence and adjacent pair is proposed, without a stop-word list. Punctuation boundaries propose a complete deletion: removing a trailing comma-delimited phrase also removes its opening comma, so a proposal does not leave `, ?`. Caller-protected punctuation blocks an intersecting proposal. Python judges no semantic property of that phrase.

The Flash web provider adds a ranking pass for at least 64 proposals on the retained text. It ranks up to 12 neighboring proposals in one question and sends the two highest-scoring deletion proposals per group to the exact before/after scorer, or one if the group has only one proposal. Smaller sets use exhaustive scoring. During exact scoring, the model considers whether the remaining text still makes the meaning of each value and the target of each reference clear. See [Flash measurements](PPLX_FLASH_EVALUATION.md#ranking-word-candidates).

Categorical providers classify each proposal into three competing roles: dispensable grammatical/social wording, substantive content, or wording requested for review. A content word cannot be deleted just because its meaning can be guessed from the original. Names, subjects, quantities, negation, conditions, uncertainty, and priority remain substantive. Politeness and rhetorical emphasis may be omitted when content stays expressed; `preserve_tone=True` instead requires the tone to remain too. Providers without categorical readout retain the independent preservation/loss predicates.

The native adapter supplies the full source once plus exact local before/after excerpts beside each question. Excerpts include complete containing lines and cover multi-line edits. They are derived from the actual replacement hunk, not summaries. All three role readouts share one slot. Combined reviews use the complete actual edited message.

The UI has independent **Passage removal threshold** (70% default) and **Word removal threshold** (90% default) sliders. Both range from 50% to 100%; lower values allow more edits. Word controls appear only in word mode. Changing a setting clears the old result and applies to the next Clean operation.

- Native passage removal requires the combined probability of enabled removal categories strictly above the passage cutoff, useful-information probability below `passage_information_threshold` (default 0.7), and actual-request probability below 0.5. These checks apply to the selected sentence/clause only.
- Word deletion requires dispensable wording strictly above the word cutoff and both other roles strictly below its complement. The general combined review must also pass preservation/loss at those cutoffs.
- Separate combined-review checks for subjects, values, constraints, and relations require loss strictly below 0.5. This operating cutoff is independent of the candidate cutoff; earlier 0.1 gating of every review dimension suppressed the small edits too. A tie, rejected group, or unreviewed proposal is retained. The document review guard and final supplied-material check still apply.

For example, a 90% word cutoff means deletion >0.9 and content/review <0.1; 80% means >0.8 and <0.2. A 100% word cutoff admits no word deletions. It does not disable separately enabled passage cleanup. Output need not change for every slider step, and combined reviews can reject proposals at any setting. These are experimental scores, not calibrated safety probabilities.

Library settings are `delete_threshold` for passage removal, `word_delete_threshold` / `word_retain_threshold` for staged fine edits, and `word_review_loss_threshold` for dimension reviews. Strict non-staged word profiles use their ordinary `delete_threshold` / `retain_threshold`. The web API takes `passage_threshold` and `word_threshold`, validates them before inference, and returns effective thresholds plus audit details.

The staged candidate limit is evaluated on the retained fine-stage input. Every staged word run defers fine planning and full cost estimation until after passage cleanup. The UI enforces passage-first execution for every model, even with both cleanup flags off. Library callers can request this with `passage_first=True`; strict non-staged word profiles remain available. Remaining request/cost budgets are checked before word inference. If the retained baseline or budget still cannot fit, checked passage output is returned with an explicit word-stage skip reason; words are not silently truncated to the first 512 candidates.

## Current evidence and limits

Earlier v3 checks produced `How do I fix that?` and `Urgency is critical.` at the default 70% / 90% settings. Those results preceded question isolation and are historical observations, not a promise of identical current edits. Current raw reports and observed misses are listed in [span actions](SPAN_ACTIONS.md). A 100% word setting admits no word proposals; passage policy remains independent.

An initial two-outcome edit classifier removed source subjects and qualifiers on the [eight-case development probe](../benchmarks/results/word-operational-v3.json). That trial was rejected. The final function-role classifier retained all labelled fragments on the [same eight cases](../benchmarks/results/word-operational-roles-v3.json). Those cases are now regressions, not held-out evidence. The small [fresh comparison](../benchmarks/results/word-roles-fresh-v3.json) checks different subjects, uncertain evidence, numeric limits, action ordering, priority comparisons, and a courtesy word used as error evidence.

Before the clause-guard update, the 38-case regression suite plus those two eight-case sets produced no labelled required-fragment losses in 108 passage/word runs. Historical reports cover [contacts](../benchmarks/results/word-roles-contact-v3.json), [footers](../benchmarks/results/word-roles-footer-v3.json), [mixed content](../benchmarks/results/word-roles-mixed-v3.json), [priority and negation](../benchmarks/results/word-roles-regression-v3.json), and [review protection](../benchmarks/results/word-roles-review-v3.json). [Current scope and evidence](INCIDENTAL_CONTENT.md) include compound passages and longer-input planning. These small developer-authored cases do not establish semantic safety. The invoice-courtesy case was retained whole; some rhetorical words remain.

Lower thresholds can change meaning. Word mode still needs representative ticket evaluation and downstream answer-quality checks. The reports preserve both successful and unsuccessful experiments; mocked tests establish mechanical contracts only.

## Historical algorithm and measurements

The earlier `word-edits-v2` / `word-message-v1` profiles and repeated-prompt runtime are described below as history. Current strict word questions are `word-edits-v3`; current legacy staged word questions are `staged-roles-v3` or `staged-contact-roles-v4`.

1. Locate Unicode word occurrences, keeping internal punctuation in contractions, identifiers, decimals, and paths together. Propose every single-word deletion and adjacent two-word deletions within sentence boundaries, plus whole sentences, nonempty lines, and blocks. Word mode also proposes sentence ranges inside quoted/structured blocks, so neighbouring material can be judged separately. Candidate selection uses no semantic vocabulary lists. Explicit caller-protected ranges exclude intersecting edits.
2. Describe the actual edit, including adjacent punctuation and whitespace, and compare the full original with the resulting text. Ask whether information is preserved and whether information is lost. These questions concern the proposed deletion, not next-token likelihood or an intrinsic value of the word.
3. Select non-overlapping candidates with preservation > 0.5 and loss < 0.5, preferring larger deletions and then model margin. These are uncalibrated experiment settings, not safety thresholds.
4. Judge the combined output against the original, or the substantive baseline after role-approved boilerplate removal when that scope is enabled. Besides the two general questions, ask about lost subjects, names/values, constraints, and relationships. The edited text replaces the original; a downstream reader cannot use the original to fill gaps. All six votes must pass their relevant cutoffs. Rejected groups are split and rechecked against already accepted edits. Unchecked or rejected edits are retained when the review limit is reached.
5. Copy retained source slices exactly, with a source map. Whitespace may be inserted to prevent fused words. Do not generate replacement words or capitalization. Telegraphic wording is allowed; tone is optional through `preserve_tone=True`.

Both `Pruner` and `AsyncPruner` execute this staged flow. Planning is offline. Attempts, retries, deadlines, actual provider usage, optional pricing, and optional target-token accounting include the combined reviews. Planning reserves review requests and estimated input/output usage before inference. Transport failures and malformed answers retain the full original unless strict mode raises; cancellation propagates.

## Inspect and use

The UI shows individual-word preservation/loss scores and final keep/remove decisions, an original-text word map, candidate counts, review counts, and model input-token usage. A two-word edit may be accepted even if deleting either word alone was rejected; the map and table explain that individual scores and final grouped decisions differ. These scores are model judgments, not calibrated probabilities of factual safety.

~~~python
from lessiswise import ExecutionLimits, Pruner, PruningPolicy
from lessiswise.providers import OpenAIDecisionsProvider

with Pruner(
    OpenAIDecisionsProvider.from_env(model="gpt-6-luna"),
    policy=PruningPolicy.word_pruning(),
    limits=ExecutionLimits(max_provider_requests=128, deadline_seconds=180),
) as pruner:
    result = pruner.prune("My application is, unfortunately, not working after version 2.1.")
    print(result.text)
    audit = result.provenance.get("word_pruning")
~~~

CLI: `liw prune input.txt --provider openai --policy-profile word-v1 --max-requests 128 --deadline 180`. Use `plan` to inspect the request budget first. `--max-word-candidates` and `--max-validation-rounds` override the default limits of 512 candidates and eight combined reviews. When the full candidate set or reserved request budget does not fit, the whole input is skipped rather than scoring only its beginning.

Flash uses the shared source and exact local edits to score word candidates. Word mode adds model work after passage cleanup. Monetary savings are unavailable without explicit prices and a target tokenizer. The UI reports characters and actual model workload, without inventing a target-model token mapping.

## Live results and limits

The first known-example probe removed “unfortunately” from inside the sentence and kept “not”, “after”, and “2.1”, with a valid source map. This demonstrated plumbing, not general semantic quality.

The initial ten-case developer-authored smoke run removed 7 of 17 labelled filler words. It also lost required subjects and qualifiers despite a general two-question combined check. Its [raw results and exact questions](../benchmarks/results/word-pruning-initial.json) are preserved. That failure motivated the explicit replacement instruction and four narrower loss checks in recipe v2.

A fresh eight-case smoke set was authored before running v2. It still exposed losses such as the restriction “only”, the subject “archive”, the key type “decryption”, and the qualifier “apparently”. Some literal required-fragment checks also flag harmless article removal, so fragment failures are not a count of distinct factual errors. These are developer-authored development cases, not an independent held-out safety estimate. Neither run establishes reliable meaning preservation. No keyword guards or cutoff tuning were added to make the examples pass.

| Fresh v2 run | Sentence mode | Word/span mode |
| --- | ---: | ---: |
| Labelled filler words removed | 0 / 8 | 4 / 8 |
| Reference tokens, total (`o200k_base`) | 116 → 116 | 116 → 86 |
| Literal required-fragment failures | 0 | 9 |
| Reported model input tokens, total | 1,212 | 70,492 |
| Median elapsed time per short input | 0.13 s | 3.30 s |

The [fresh raw results and exact question recipe](../benchmarks/results/word-pruning-fresh-v2.json) preserve all outcomes. The word-mode token reduction is **not a successful meaning-preservation result**, given the observed losses. The workload also shows why this adapter cannot yet claim cheap word-level compression: it repeatedly prefills the same document. These are single-run local observations with loaded weights, not throughput or monetary-savings claims.

Run the fresh comparison with:

~~~powershell
.\.venv\Scripts\python.exe -m benchmarks.word_eval --dataset benchmarks/datasets/word-pruning-fresh.jsonl --encoding o200k_base --output benchmark-results/word-new.json
~~~

The optional encoding is an explicit reference tokenizer, not a claimed mapping to a target model. The comparison reports unchanged required fragments, labelled filler-word deletions, reference token counts, model input tokens, requests, and elapsed time for sentence and word modes using the same checkpoint. Functional tests verify edit mechanics, protection, accounting, budgets, sync/async parity, rollback, and review vetoes; passing them does not establish model accuracy.
