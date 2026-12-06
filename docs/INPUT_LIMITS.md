# Large inputs and request limits

The editor and web execution limits apply to the Flash v1.3 UI. The separate Decider 4B worker has its own HTTP and native decode limits. See the [active setup](CURRENT_STATE.md#web-ui) and [native worker](SHARED_SCORING.md#runtime-and-api).

## Limits at each layer

| Layer | Current limit | Behavior when exceeded |
| --- | --- | --- |
| Browser/API input | 100,000 Unicode characters; JSON body at most 1,000,000 bytes | The editor keeps the full paste, shows the character count against the limit and disables cleaning above it. The API also rejects oversized input. Model fit depends on the text and the questions. |
| Flash scoring request | 32,768 tokens in the planner, including shared state and question suffixes | The provider estimates with the checkpoint tokenizer and splits requests to fit. The web profile prefers batches of 8,192 tokens for guarded preservation checks and word scoring. |
| Decider worker HTTP body | 4,000,000 bytes of JSON | Worker rejects oversized requests. |
| Decider worker token budget | 32,768 actual tokens for the shared prefix and all question suffixes | The worker checks actual tokens before inference. This provider uses a conservative planning estimate with a one-token reserve. |
| Question budget | 256 scalar probability readouts per request | The planner keeps all readouts from one categorical distribution in the same slot. |
| Concurrency | One operation at a time in the web UI, one request at a time on the Decider worker | The Decider worker processes up to eight isolated questions per decode under its default profile. Flash packs isolated question groups using its own runtime. |
| Passage plan | At most 512 sentence/clause candidates under the current default policy | Whole operation skips with `word_candidate_limit` (the internal setting is shared with word plans). |
| Fine word plan | At most 512 word/pair deletion candidates on retained text | Staged mode keeps checked passage output and reports the word-stage skip. It never scores only the first 512 proposals. |
| Web execution | 128 provider attempts, 60 seconds per attempt, 180 seconds per operation; up to two attempts per batch | Runtime budgets stop further requests. Provider/error rollback policy applies. Ordinary library defaults are 16 attempts, 20 seconds per attempt, 60 seconds overall. |

The 32,768-token context includes the full input, question text and model formatting. The planner also reserves a final review containing both the original and a copy as the edited-text estimate, so the source allowance can be much smaller. Tokenization, sentence lengths and selected excerpts affect fit. The 8,192-token batch preference applies to groups of questions. Word mode generally proposes both single-word and adjacent-pair deletions, so 512 candidates is substantially less than 512 words.

## What batching does

The planner splits **questions** into requests. Each passage request includes the complete original message, and questions share the state within the request. With a different question set, the next Flash request recomputes the shared state. The Decider worker clears its KV memory for the next request.

**Clean text** plans the work before calling the model. If the full document and a required question cannot fit together, the initial plan returns `status=skipped` with `reason=context_limit`, the original text, and zero model calls. The UI explains the model context, candidate, or request limit that stopped processing and suggests a shorter section. Execution time and request-budget errors leave the editor input available and have separate messages.

Word compression follows passage cleanup. If retained text or its remaining budget cannot fit, the word stage is skipped and the passage result receives its final material check. Block-first can keep blocks whole when their finer checks exceed a limit. The UI identifies which part of the work was skipped and shows the available result. A failed final check restores the original.

`GET /api/status` exposes the editor, JSON request and model context limits in `limits`. Successful `POST /api/clean` responses include `limit_notices`, with entries containing the `stage` (`passages`, `word_edits`, or `block_refinement`), the existing `reason` code and the applicable `maximum`. The original status and stage audit fields remain available to API callers.

## Practical consequence and windowing

The default inline-marked Passages strategy (`inline`, including `PruningPolicy.for_goal()` and `PruningPolicy.cleanup()`) automatically splits long inputs into disjoint owned windows with read-only overlap context:

- **`granularity="two_stage"`** (default for `for_goal()` and the Web UI): short inputs (`<= window_chars`) or single/two-paragraph texts run one sentence pass; long multi-paragraph documents run a global **16,000-character** paragraph pass (Stage 1) to filter irrelevant sections with full cross-document visibility, followed by conservative sentence refinement (`max(delete_threshold, 0.98)`) on surviving paragraphs only (Stage 2).
- **`granularity="paragraph"`** (dedicated RAG fast path): scores whole paragraphs in **16,000-character** windows (~1.23× token amplification).
- **`granularity="sentence"`**: splits on paragraph boundaries (default `window_chars=3500`) and also splits oversized single-paragraph walls of text (such as unformatted transcripts with no blank lines) cleanly along sentence boundaries so windows stay bounded.

Inline windowing scales linearly up to the 100,000-character API/editor limit (with Perplexity Cloud Decisions supporting up to 200K tokens / `max_concurrency=8` and OpenAI Decisions 32K tokens / `max_concurrency=8`), retains any single over-context window verbatim, and reports `provenance["coverage"]`.

Legacy whole-document strategies (`guarded`, `block-first`, `keep-veto`, and experimental `word-v1`) still require the full document and required checks to fit within one context window and skip cleanly without truncation if exceeded.

Boundary contracts are covered in `tests/test_large_inputs.py` and `tests/test_inline_pruning.py`: automatic paragraph windowing, overlap isolation, context overflow, passage-count limits, exact-token rejection before native work, and the web character cap. Existing staged tests cover retained-text limits and sync/async budget fallbacks.
