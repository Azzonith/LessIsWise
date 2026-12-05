# Block-first passage cleanup

Block-first is an optional passage strategy for the Flash web UI and the separate shared Decider 4B worker. It can replace several span decisions with one decision on a uniform block. Mixed blocks can require both levels of decision.

## Use

In the local UI, choose **Passages** or **Passages → words** with a shared-scoring model, then check **Group paragraphs and lists first**. The Changes view highlights removals using the final source map. Decision inspection reports block routing and the smaller spans actually evaluated.

Python callers use `PruningPolicy.model_driven(shared_scoring=True, passage_strategy="block-first", ...)`, or `PruningPolicy.word_pruning(...)` with the same arguments. The web clean endpoint accepts `block_first: true` with `mode: "sentences"` or `mode: "words"`.

## Execution

1. Group the source by paragraph, heading and list layout. Code fences, tables and quote-marked blocks get a whole-block decision first. Large ordinary blocks split at line boundaries after approximately 4,096 characters.
2. Index sentence and clause boundaries offline. Ordinary blocks with fewer than four spans go directly to guarded questions. Eligible larger and structured blocks receive one categorical question with three options covering fully needed, fully dispensable and mixed blocks.
3. Keep a block intact when the whole-block keep score exceeds 0.70. No child gets a model question in that case. Propose whole-block deletion only above the greater of 0.90 and the selected passage deletion threshold. Both existing useful-information and actual-request checks must then permit deletion: information below the lesser of 0.50 and the configured information threshold, and request below 0.50. Otherwise refine the block. These are operating settings, not calibrated safety probabilities.
4. Refine mixed or uncertain blocks with conditional deletion guards. Ordinary blocks use sentences or clauses. Structured blocks use physical rows or lines, preserving fence delimiters, table headers and dividers, and quote separators during refinement. The model checks whether deleting a line changes how the rest of the block is interpreted. Where independent, refinement questions share a request with small-span preservation checks. A proposed whole-block removal waits for its preservation checks before any child questions are generated.
5. Reuse the existing whitespace renderer, exact protections, final supplied-material review and source-map composition. If optional word compression is enabled, its candidates and inference are built from the retained passage output. Removed passages do not reach word scoring.

Document-review protection still keeps the source. Protected ranges cannot be deleted; ordinary blocks containing protections can route to finer spans so nearby unprotected filler can still be cleaned. Missing/malformed responses follow the existing provider error handling. The original source remains available to all semantic judgments, including judgments about dependencies between blocks.

Initial requests reserve preservation/final checks. Deferred refinement checks candidate, context, request and cost budgets before issuing additional questions. If refinement cannot fit, that block stays unchanged and the audit records the skip reason. Word-stage budgets are checked again on actual retained text. This strategy does not implement long-document windows, automatic chunking, larger GPU question groups, or cross-request prefix caching.

Implementation: [block planner/executor](../src/lessiswise/block_pruning.py), [staged integration](../src/lessiswise/staged_pruning.py), [contract tests](../tests/test_block_pruning.py).

## Flash v1.3 comparison

In one run of the 128-case synthetic Flash regression suite, block-first reduced the uniform detail-dense example from seven question slots to two, with identical output. Across the full run, guarded used 168,175 model input tokens, removed 654 labelled filler words and had one required-fragment miss. Block-first used 176,126 tokens, removed 646 labelled filler words and had two required-fragment misses. Both methods had a median latency of about 0.24 seconds. The coarse decision can change which details the model checks, so the strategy remains opt-in. See the [Flash regression runner](FLASH_REGRESSION.md).

## Earlier Decider 4B measurements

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
