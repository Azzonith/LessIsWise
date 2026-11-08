# Large inputs and request limits

Audited 2026-10-25 against the active `decider-4b-shared-profile.json` and native worker. These are application limits, not a claim about the checkpoint's maximum trained context.

## Limits at each layer

| Layer | Current limit | Behavior when exceeded |
| --- | --- | --- |
| Browser/API input | 100,000 Unicode characters; JSON body at most 1,000,000 bytes | API rejects the operation; the browser input remains intact. The character allowance does not guarantee model fit. |
| Native request body | 4,000,000 bytes of JSON | Worker rejects the request. |
| Native token budget | 32,768 actual tokens for the shared prefix **plus every question suffix in that request** | Checked with the model tokenizer before memory reset or inference; rejects overflow without truncation. |
| Provider planning | 32,767 estimated tokens per request with this profile (one token inherited as reserve) | Question batches split when their estimated budget is full. A single question that cannot fit causes `context_limit`. Estimates use UTF-8 bytes/2 plus framing, not the exact tokenizer. |
| Question budget | Provider: 256 scalar probability readouts; worker: 256 distinct question slots | Provider splits requests. Several readouts from one categorical distribution share one native slot and stay together. Consequently the provider often reaches its readout limit before the worker's slot limit. |
| Native concurrency | One scoring request at a time; up to eight isolated questions per native question decode | Groups run successively. A simultaneous unrelated request gets a busy response. |
| Passage plan | At most 512 sentence/clause candidates under the current default policy | Whole operation skips with `word_candidate_limit` (the internal setting is shared with word plans). |
| Fine word plan | At most 512 word/pair deletion candidates on retained text | Staged mode keeps checked passage output and reports the word-stage skip. It never scores only the first 512 proposals. |
| Web execution | 128 provider attempts, 60 seconds per attempt, 180 seconds per operation; up to two attempts per batch | Runtime budgets stop further requests. Provider/error rollback policy applies. Ordinary library defaults are 16 attempts, 20 seconds per attempt, 60 seconds overall. |

There is no fixed word or character equivalent of the token budget. Tokenization, sentence lengths, selected excerpts, enabled policies, and question count affect fit. Word mode generally proposes both single-word and adjacent-pair deletions, so 512 candidates is substantially less than 512 words. Final reviews include both original and edited messages and must fit too.

## What batching does

The current implementation splits **questions**, not documents. Every passage request contains the complete original message, even if it asks about only a subset of passages. This preserves full-document context but repeats source evaluation across requests. Within each request the source is evaluated once; isolated question branches reuse it. KV memory is cleared at the start of the next request.

If a document or required review cannot fit even with a single question, offline planning returns the original unchanged with `status=skipped`, `reason=context_limit`, and no model calls. If the heuristic estimate fits but exact native tokenization overflows, the worker rejects it; normal library error policy returns the original (`fallback`), while the web's strict policy reports an error and leaves the editor input intact. There is no silent truncation, sliding window, document chunking, summarization, or partial-prefix cleanup.

Word compression follows passage cleanup. If retained text or its remaining budget cannot fit, the word stage is skipped and the passage result receives its final material check. Provider failures still follow the rollback policy; a failed final check restores the original.

## Practical consequence and remaining gap

Large texts can be accepted by the editor yet exceed planning limits. Users currently need to submit smaller excerpts themselves. Automatic processing of arbitrarily long documents is **not implemented**. Adding it needs a defined overlap/context strategy, document-level review protection, global source-map composition, and whole-operation budgeting; blindly chopping characters would change semantic behavior.

Boundary contracts are covered in `tests/test_large_inputs.py`: full-document question batching, context overflow, the passage-count limit, exact-token rejection before native work, and the web character cap. Existing staged tests cover retained-text limits and sync/async budget fallbacks. These mechanical checks do not establish model quality on long inputs.
