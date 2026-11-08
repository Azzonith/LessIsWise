# Substantive topics, incidental content, and longer inputs

Updated 2026-10-25. Active native recipe: `shared-span-actions-v3`. The information judgment distinguishes useful details from literal but unrelated facts and explicitly retains useful components of mixed spans. See [current quality and downstream QA](../benchmarks/PASSAGE_QUALITY.md). The v4/v5 results below describe the superseded parent-guard design; [span actions](SPAN_ACTIONS.md) records the span implementation and its limitations.

## Intended scope

Keep every substantive topic, including genuine secondary questions and requests. Cleanup does not pick one main topic and discard everything else. Keep observations, identifiers, priority, requirements, incident history, tentative explanations, and circumstances that may help explain an issue. Unconfirmed causation is not a reason to delete context.

A literal fact is not automatically a substantive topic. Conversational asides without an issue, request, decision, evidence, or useful supporting context may be ancillary. A furniture purchase mentioned as unrelated small talk differs from a furniture fault or replacement request. Python does not identify either case with keywords; the decision model judges their roles in context.

Contact cleanup remains optional removal of redundant requester contact information. This change does not turn it into comprehensive PII anonymization or assume every personal field is already in metadata.

## Passage decision and mixed content

The native path now classifies each selected sentence or clause as substantive content, ancillary material, or redundant contacts. Enabled removable categories share one action probability. Useful-information and actual-author-request questions apply to that same selected span only when its enabled removal probability exceeds the cutoff. Role-kept spans need no guard questions. Every possible deletion still receives both checks, and unasked scores are absent/null. All questions see the full message; clause questions also see the enclosing sentence. A span is removed only above the passage removal threshold and below the separate information/request retention cutoffs. Legacy comparison adapters retain their earlier implementation.

Commas and semicolons supply possible syntactic boundaries; numeric separators and nested brackets are excluded. Short fragments, relative continuations, and contrastive/conditional qualifications attach to neighbours; dependent and structured constructions stay whole. These rules choose units, never semantic removal. Native questions share the document prefix through isolated memory branches, so preceding questions cannot contaminate a score. Both cleanup flags inform one phase; there is no additional PII-policy phase.

Each clause can now be deleted independently. A useful relocation observation therefore does not preserve adjacent small talk. Deletion ranges own the relevant separators and preserve original terminal punctuation whenever part of a sentence survives. Existing caller protections, document-review protection, and final supplied-material review remain. Audit rows show the selected range, keep/remove probabilities, local preservation scores, and retention reason.

The output copies retained source slices. It does not invent replacement words or capitalization. Unsupported syntax can stay grouped, and model uncertainty can still retain filler.

## Word-stage planning

The candidate limit applies to the retained baseline used for fine scoring. An original document with more than 512 word/pair proposals can still proceed through passage cleanup. Every staged word run defers candidate construction until passage cleanup. Its offline plan lists `deferred_stages: ["words"]` and leaves the complete `estimated_cost_usd` unavailable. It does not pretend the partial passage estimate covers word work.

After passage cleanup, the engine builds the actual fine plan and checks remaining request and estimated-cost budgets, including combined reviews and the final material check, before fine inference. The same path is used for synchronous and asynchronous execution. Runtime attempt and deadline limits still apply.

If retained text still exceeds the candidate limit, or its fine budget does not fit, no subset of words is silently selected. Checked passage cleanup is returned, and the audit/UI explicitly report why word edits were skipped. Strict non-staged word pruning retains its whole-input candidate-limit behavior. Provider failures and invalid scores still use the existing rollback/error policy.

## Historical v4/v5 evidence and limits

The long browser example initially had 397 words and 737 fine proposals. Its original-input limit stopped all work before any passage decision. The corrected pipeline defers that limit check; its passage and word results are inspected locally without committing the user's source text or personal fields.

Development probes exposed a mixed-sentence loss: a relocation could be discarded with small talk. Earlier reports [before explicit clause targeting](../benchmarks/results/compound-asides-v4.json) and [before uncertainty vetoes](../benchmarks/results/compound-asides-context-v4.json) preserve that failure. The [final compound-content regression](../benchmarks/results/compound-asides-final-v5.json) includes incidental furniture, a real furniture fault, useful environmental changes, a secondary request, review material, and compound conditions. These are development/regression cases, not independent evidence of safety.

The final 62-case synthetic regression comparison produced no labelled required-fragment losses in 124 passage/word runs. It still retained some routine boilerplate. A later attempt to make clause guards more explicit about generic notices reintroduced a mixed-context loss and was rejected; the active v4/v5 recipes above remain unchanged. [Runtime evidence](../benchmarks/results/long-ticket-runtime-v5.json) omits the private source and output.

In one final local observation, passage cleanup returned 1,822 characters using four evaluations and 24,951 model input tokens. Word mode returned 1,817 characters using 21 evaluations and 193,127 model input tokens; the UI showed 46.43 seconds. This word pass bought only five additional characters of reduction, so it was inefficient on this example. These are individual observations, not a repeated timing benchmark or a monetary-savings estimate.

The model can still misclassify meaningful context, retain incidental text, or make unsafe word edits. Higher recall in clause guards can also preserve routine notices and communication padding. Thresholds are experimental operating settings, not calibrated probabilities. Actual evaluations and input-token usage are shown rather than inferred monetary savings.
