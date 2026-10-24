# Contextual word/span pruning

**Execution update, 2026-10-24:** word compression is optional. The default UI uses fast passage cleanup; the shared native adapter batches fine decisions as multiple answer slots while retaining the validation algorithm. See [current state](CURRENT_STATE.md) and [shared scoring](SHARED_SCORING.md).

`PruningPolicy.word_pruning()` enables the experimental `word-v1` profile. The strict question recipe is `word-edits-v2`. With boilerplate removal enabled, the UI now uses **Passages → words · experimental** and recipe `staged-roles-v1`; see [the current staged design and evaluation](STAGED_PRUNING.md). Decider 4B remains the default decision checkpoint; no stock chat model is used.

The earlier `word-message-v1` recipe scored passage roles and word edits together. It is superseded by the staged recipe in the UI. Strict API defaults remain unchanged. The algorithm and measurements below describe the historical strict word profile; the staged fine pass reuses its edit mechanics on a shorter retained baseline with separate 0.9/0.1 cutoffs.

## Algorithm

1. Locate Unicode word occurrences, keeping internal punctuation in contractions, identifiers, decimals, and paths together. Propose every single-word deletion and adjacent two-word deletions within sentence boundaries, plus whole sentences, nonempty lines, and blocks. Word mode also proposes sentence ranges inside quoted/structured blocks, so neighbouring material can be judged separately. Candidate selection uses no semantic vocabulary lists. Explicit caller-protected ranges exclude intersecting edits.
2. Describe the actual edit, including adjacent punctuation and whitespace, and compare the full original with the resulting text. Ask whether information is preserved and whether information is lost. These questions concern the proposed deletion, not next-token likelihood or an intrinsic value of the word.
3. Select non-overlapping candidates with preservation > 0.5 and loss < 0.5, preferring larger deletions and then model margin. These are uncalibrated experiment settings, not safety thresholds.
4. Judge the combined output against the original, or the substantive baseline after role-approved boilerplate removal when that scope is enabled. Besides the two general questions, ask about lost subjects, names/values, constraints, and relationships. The edited text replaces the original; a downstream reader cannot use the original to fill gaps. All six votes must pass their relevant cutoffs. Rejected groups are split and rechecked against already accepted edits. Unchecked or rejected edits are retained when the review limit is reached.
5. Copy retained source slices exactly, with a source map. Whitespace may be inserted to prevent fused words. Do not generate replacement words or capitalization. Telegraphic wording is allowed; tone is optional through `preserve_tone=True`.

Both `Pruner` and `AsyncPruner` execute this staged flow. Planning is offline. Attempts, retries, deadlines, actual provider usage, optional pricing, and optional target-token accounting include the combined reviews. Planning reserves review requests and estimated input/output usage before inference. Transport failures and malformed answers retain the full original unless strict mode raises; cancellation propagates.

## Inspect and use

The UI shows individual-word preservation/loss scores and final keep/remove decisions, an original-text word map, candidate counts, review counts, and model input-token usage. A two-word edit may be accepted even if deleting either word alone was rejected; the map and table explain that individual scores and final grouped decisions differ. These scores are model judgments, not calibrated probabilities of factual safety.

~~~python
from lesswise import ExecutionLimits, Pruner, PruningPolicy
from lesswise.providers import LlamaCppProvider

with Pruner(
    LlamaCppProvider.from_profile("local/decider-4b-profile.json"),
    policy=PruningPolicy.word_pruning(),
    limits=ExecutionLimits(max_provider_requests=128, deadline_seconds=180),
) as pruner:
    result = pruner.prune("My application is, unfortunately, not working after version 2.1.")
    print(result.text)
    audit = result.provenance.get("word_pruning")
~~~

CLI: `lesswise prune input.txt --provider local --local-profile local/decider-4b-profile.json --policy-profile word-v1 --max-requests 128 --deadline 180`. Use `plan` to inspect the request budget first. `--max-word-candidates` and `--max-validation-rounds` override the default limits of 512 candidates and eight combined reviews. When the full candidate set or reserved request budget does not fit, the whole input is skipped rather than scoring only its beginning.

The local adapter renders each proposed edit directly into the Decider prompt. Every question currently repeats context in a separate native completion. Batching reduces HTTP overhead, not the number of model prompts. Word mode is substantially more expensive than sentence mode. Monetary savings are unavailable without explicit prices and a target tokenizer. The UI reports characters and actual model workload, without inventing a target-model token mapping.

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
