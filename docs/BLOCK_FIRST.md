# Block-first passage cleanup

Implemented 2026-11-08 with the installed Decider 4B v3 Q4_K_M checkpoint, llama.cpp b11669 and Vulkan. This is an optional passage strategy. The default remains the existing guarded strategy. The real-message pilot has not started.

## Use

In the local UI, select **Decider 4B · shared scoring**, choose **Passages · fast** or **Passages → words**, then check **Group paragraphs and lists first**. The existing Changes view highlights removals using the final source map. Decision inspection reports block routing and the smaller spans actually evaluated. The control is unavailable for legacy models and for the separate **Passages · faster** strategy.

Python callers use `PruningPolicy.model_driven(shared_scoring=True, passage_strategy="block-first", ...)`, or `PruningPolicy.word_pruning(...)` with the same arguments. CLI callers use `--shared-scoring --passage-strategy block-first` with the shared model profile. The web clean endpoint accepts the optional Boolean `block_first`; it defaults to false. Combining it with the faster mode is rejected.

## Execution

1. Group the source by paragraph, heading and list layout. Code fences, tables and quote-marked blocks are treated atomically. Boundaries come from syntax, not topic keywords. Large ordinary blocks split at line boundaries after approximately 4,096 characters; this is not document chunking or permission to truncate a long line.
2. Index existing sentence/clause boundaries offline. Blocks with fewer than four spans go directly to the existing guarded questions. Scoring every short greeting twice would add work without a grouping benefit. Eligible larger blocks receive one categorical question: no content is dispensable, all content is dispensable, or the block is mixed/uncertain. Its three probabilities are one model decision slot.
3. Keep a block intact when the whole-block keep score exceeds 0.70. No child gets a model question in that case. Propose whole-block deletion only above the greater of 0.90 and the selected passage deletion threshold. Both existing useful-information and actual-request checks must then permit deletion: information below the lesser of 0.50 and the configured information threshold, and request below 0.50. Otherwise refine the block. These are operating settings, not calibrated safety probabilities.
4. Refine mixed/uncertain ordinary blocks using the existing reference-aware sentence/clause questions and conditional deletion guards. Atomic structured blocks that cannot be confidently decided remain intact. Where independent, refinement questions share a request with small-span preservation checks. A proposed whole-block removal waits for its preservation checks before any child questions are generated.
5. Reuse the existing whitespace renderer, exact protections, final supplied-material review and source-map composition. If optional word compression is enabled, its candidates and inference are built from the retained passage output. Removed passages do not reach word scoring.

Document-review protection still keeps the source. Protected ranges cannot be deleted; ordinary blocks containing protections can route to finer spans so nearby unprotected filler can still be cleaned. Missing/malformed responses follow the existing provider error handling. The original source remains available to all semantic judgments, including judgments about dependencies between blocks.

Initial requests reserve preservation/final checks. Deferred refinement checks candidate, context, request and cost budgets before issuing additional questions. If refinement cannot fit, that block stays unchanged and the audit records the skip reason. Word-stage budgets are checked again on actual retained text. This strategy does not implement long-document windows, automatic chunking, larger GPU question groups, or cross-request prefix caching.

Implementation: [block planner/executor](../src/lesswise/block_pruning.py), [staged integration](../src/lesswise/staged_pruning.py), [contract tests](../tests/test_block_pruning.py).

## Measured results

Timings use one excluded full-input warmup per strategy and three alternating measured runs through the loopback native worker. Only the shared model was loaded for these timings; no test suite or competing model inference ran concurrently. The worker still evaluates isolated question groups of eight. All repeated outputs were stable and all source maps validated. These observations describe this machine and these inputs.

### Supplied Markdown email

Boilerplate cleanup on, contact cleanup off; default passage threshold. Input: 2,761 logical characters, SHA-256 `ecd4c606c660ba17df7a3d9d5fab1b3c27c23ecd11776df4ec6012f9114dd894`.

| Strategy | Median seconds | Actual questions | Input tokens | Requests | Output characters |
| --- | ---: | ---: | ---: | ---: | ---: |
| Guarded | 4.043 | 82 | 15,358 | 3 | 1,538 |
| Keep-veto / faster | 3.354 | 57 | 13,567 | 3 | 1,779 |
| Block-first | 3.817 | 73 | 14,773 | 4 | 1,538 |

Block-first is about 5.6% faster than guarded here, with 11% fewer questions. Its output is byte-for-byte identical to the guarded output. It retains the network-switch speculation and the complete keyboard request, but also inherits the guarded output's omission of office relocation. It is not a new semantic fix for that omission. Keep-veto retains relocation and more framing/thanks, so its different output must accompany its faster timing.

The email has 18 blocks: 15 use direct small-span scoring, two refine into 12 spans, and one technical list stays whole. The extra dependency stage reduces the time saved by asking fewer questions. [Source-free measurements](../benchmarks/results/block-first-runtime-v1.json). Private Markdown, audit and map artifacts remain under ignored `benchmark-results/`.

### Synthetic list workload

The frozen [four-list workload](../benchmarks/datasets/block-first-list-workload-v1.txt) contains technical fields, completed checks and required response instructions, plus a greeting and thanks. Guarded took 2.048 seconds and 44 questions; block-first took 1.969 seconds and 39 questions, about 3.9% faster. Both retained every non-courtesy source line. Block-first retained one whole list and refined the other three because their keep scores did not exceed 0.70. This deliberately reported result does not support a large list-processing speedup. [Measurements](../benchmarks/results/block-first-list-runtime-v1.json).

### Synthetic content checks

The 128 cases combine existing development/regression datasets with eight detail-dense cases and ten new structural block cases. Contact flags follow the existing labels. Dataset hashes are recorded per result; the guarded comparison uses matching cases and policies. These cases were used during development and do not constitute a held-out pilot or establish general semantic accuracy.

| Strategy | Missing required fragments | Missing exact fragments | Labelled filler words removed |
| --- | ---: | ---: | ---: |
| Guarded | 0 | 1 | 646 / 722 |
| Block-first, current keep cutoff 0.70 | 0 | 0 | 592 / 722 |

The guarded exact-text failure concerns a greeting/sign-off explicitly supplied for wording review. Block-first preserves that example. The block strategy leaves more labelled padding overall. There is no target deletion percentage; the filler metric is a comparative check, not an operating quota. [Current block results](../benchmarks/results/block-first-quality-v3.json), [matching guarded baseline](../benchmarks/results/block-first-quality-v2.json).

Earlier evidence is retained: scoring every small block first removed only 279/722 labelled filler words ([v1](../benchmarks/results/block-first-quality-v1.json)); adaptive routing with a 0.50 whole-block keep cutoff removed 565/722 ([v2](../benchmarks/results/block-first-quality-v2.json)). A shorter development prompt lost the email's network-switch speculation and was rejected. The current stricter keep cutoff refines more uncertain blocks, improving cleanup while limiting speed gains.

## Validation and next work

412 tests pass, including sync/async retained-text word handoff, protected ranges, review rollback, deferred budgets, block guards, structural boundaries, API validation and strategy routing. Ruff lint/format and source mypy pass. Browser verification covers the grouping control, model/mode compatibility, the removal diff, decision inspection and the optional word path.

Reproduce content checks with `.venv/Scripts/python.exe -m benchmarks.evaluate_blocks --output NEW.json`; use `--input PATH --strategies guarded keep-veto block-first` for warm paired timings. Reports refuse an existing output path. Input-mode Markdown/maps/audits use the report filename as their artifact prefix.

This delivers the requested grouping architecture, with modest measured gains and a cleanup tradeoff. It does not resolve the wider speed limitation. Larger isolated GPU groups, explicit long-document handling and any further pipeline improvements remain separate work. The focused real-message pilot remains deferred until engineering improvements are complete; only then should real-message evaluation guide final tuning.
