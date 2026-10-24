# Current intent and implementation

Updated 2026-10-25. This page describes the active application. Earlier design scopes and raw experiment reports are retained as history.

## Intent

LessWise extracts expendable text while retaining the facts needed to understand or act on a message. Output is copied from the source and remains traceable by Unicode source ranges. It is not a paraphraser. The decision model supplies semantic judgments; Python handles boundaries, budgets, protected ranges, validation, and rendering. The active path has no semantic regex or keyword gates.

Keep every substantive topic, including genuine secondary requests. Incidental conversational facts need not become a topic merely because they are specific. Potential explanations and environment changes remain context even without confirmed causation. [Incidental content and longer inputs](INCIDENTAL_CONTENT.md) describes the current policy and its limits.

Optional contact cleanup removes redundant requester email/phone information assumed to be held in ticket metadata. It must retain addresses, numbers, names, and relationships that carry issue information or required actions. This is a compression policy, not exhaustive PII anonymization. Metadata integration itself is not implemented.

## Active default

- Python 3.14; Decider 4B v3 Q4_K_M, the same pinned decision checkpoint already installed.
- **Decider 4B · shared scoring**, served on loopback port 8090 by a native worker using the existing llama.cpp b11669 DLL and Vulkan GPU.
- **Passages · fast** is the UI default. All enabled cleanup policies share one passage scoring phase. There is no separate contact phase.
- Current native recipe: `shared-span-actions-v2`, segmenter `english-source-clauses-v1`.
- Each scoring request prefills the source once, then forks its prefix into isolated question sequences in groups of up to eight. Questions cannot attend to other questions. Usage reports prefix and question decode batches; an HTTP request is not one decode.
- Each sentence or separable clause receives a distribution over substantive content, ancillary material, and redundant contacts. Enabled removal categories share one action probability. Local useful-information and actual-request checks retain that same span. Removal needs >70% removal, <70% useful information, and <50% actual request at defaults. Useful neighbouring clauses no longer veto removal of a whole sentence. Syntactic grouping rules choose boundaries, never removal; dependent qualifications stay with their claims.
- Both cleanup flags map the same three categories to actions; toggling contact cleanup does not change the category count or add a PII phase. The model can still retain redundant contact fields.
- A document review-intent question shares the first request. Detected wording-review tasks retain the entire source conservatively.
- Changed nonempty output also receives the existing final supplied-material check in a separate request.
- Optional word/pair compression classifies the function of each proposed deletion: dispensable wording, substantive content, or wording requested for review. Native questions show exact local before/after excerpts, rather than asking the model to reconstruct text from offsets. No word vocabulary determines deletions.
- Web controls expose passage and word removal thresholds independently, defaulting to 70% and 90%. Lower values allow more proposals; they do not bypass combined review or document-review protection. Word candidates require a deletion score above the selected cutoff and content/review scores below its complement. Combined general preservation uses those same cutoffs; each separate subject/value/constraint/relation loss check must be below 50%. See [word execution and controls](WORD_PRUNING.md).
- Word mode costs additional evaluations and can still make semantic mistakes. These cutoffs are operating settings, not calibrated probabilities of safety.
- Oversized original word plans defer fine planning until passage cleanup. Fine request/cost budgets are checked on actual retained text. If the fine limit or budget still fails, checked passage cleanup is returned with an explicit word-stage skip reason.

The legacy 4B and 0.8B adapters remain in the model selector for comparison. The Python/CLI default policy remains explicit and conservative; opt into the native policy with `shared_scoring=True` or `--shared-scoring` and the shared model profile.

## Verification and limits

[Shared scoring](SHARED_SCORING.md) describes the protocol, current measurements, and validation. Source mapping, sync/async execution, malformed scores, execution budgets, exact protections, and package installation have contract tests. Synthetic semantic regressions are separate from those tests; passing a mocked contract test does not establish model accuracy.

The reported long-message opening now retains only the office-move sentence, preserving the useful context. [Span actions](SPAN_ACTIONS.md) records both removal and retention checks, the question-isolation evidence, and remaining semantic misses. Historical four-role and whole-parent-guard results describe earlier implementations.

Quality and timing reports are small development observations. Prompt calibration, representative ticket evaluation, downstream answer-quality tests, hosted endpoint validation, and production deployment remain unfinished. Cross-request prefix reuse, a trained dense token classifier, and metadata-system integration are future work. Prefix reuse within a scoring request is implemented.

The native worker is currently Windows x64 with the pinned b11669 ABI. It does not download or replace model weights. Changing the runtime version requires updating the binding and validating it. The portable legacy HTTP adapters remain available.
