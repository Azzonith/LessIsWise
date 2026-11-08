# Project review and improvement plan

Reviewed 2026-11-08. Baseline saved as Git commit `a97b2c1` and pushed to `origin/main` before new development. Implementation work continues on `codex/project-improvements`. This plan replaces experiment-by-experiment work with explicit priorities and acceptance criteria. The real-message pilot remains deferred until engineering work is complete.

## Current assessment

LessWise has a useful extraction engine and an inspectable local application. It preserves source wording, maps output to Unicode source ranges, supports exact caller protections, rolls back failed final reviews, enforces operation budgets and shows removals for both passages and passage/word mode. The optional word stage consumes retained passage output. There are 412 passing offline tests; lint, formatting and typing passed at the baseline. The configured GPU worker uses the installed Decider 4B checkpoint through pinned llama.cpp b11669/Vulkan.

The main unresolved issues are semantic reliability, repeated model work, and a mismatch between editor limits and supported document size. The application is an experimental review tool. Synthetic checks and source-map correctness do not establish that important meaning is always preserved.

The viability check is net benefit in the intended workflow. The guarded email operation evaluates 15,358 model input tokens across its questions and takes about four seconds. A smaller output alone does not prove lower total compute, lower downstream cost or time saved. Human-reviewed message cleanup and automatic model-input preprocessing need separate end-to-end measurements.

| Area | Evidence at the saved baseline | Consequence |
| --- | --- | --- |
| Passage latency | Supplied email: guarded 4.04 s / 82 questions, keep-veto 3.35 s / 57, block-first 3.82 s / 73 | The native question workload dominates. More grouping alone has delivered only modest gains. |
| Content decisions | Guarded/block-first omit the email's office relocation; keep-veto retains it but leaves more framing | There is no universally superior current strategy, and no threshold or deletion quota fixes every ranking error. |
| Block-first quality | 128 known synthetic cases: no labelled required/exact misses, 592/722 filler words removed versus guarded's 646/722 | Keep the option experimental; it is useful infrastructure with a cleanup tradeoff. |
| Word compression | Historical sample: about 30 s for only 36 characters beyond passage cleanup | Fine candidate scoring needs a separate efficiency decision; it should not become a pilot prerequisite by accident. |
| Large inputs | Editor accepts 100,000 characters; worker has 32,768 tokens shared across source and question suffixes; no document windows | Accepted editor input can still be skipped/rejected. Never truncate silently. |
| Runtime | Eight isolated question branches per decode, one operation at a time, no cross-request prefix cache | Group size is a measurable optimization with unchanged model prompts. Caching is a later experiment. |
| Evaluation | Many useful synthetic/development cases, historical comparisons and downstream QA; no real-message pilot | Consolidate reproducible gates and preserve unseen real messages for final tuning. |
| Product surface | Three passage strategies, legacy models, experimental word controls and raw score thresholds | Preserve development access while defining one understandable pilot workflow after evidence supports a choice. |

The earlier approximately 45% email reduction is a qualitative reference. No universal removal percentage is an objective. Contact information is useful when it supports the recipient's task; specificity alone does not make every contact necessary.

## Prioritized work

### P1 — Measure and improve native question scheduling

Status: **complete; retain eight**. The 16/32 settings are slower on both measured inputs and use more dedicated GPU memory. All three strategies preserve their baseline outputs/source maps on 128 synthetic cases, although individual option probabilities change. [Implementation, measurements and limitations](NATIVE_GROUPS.md).

Expose a validated worker setting for isolated question group size, keeping the default at eight until evidence warrants a change. Benchmark 8, 16 and 32 with the same weights, ABI, source, prompts, policies and thresholds. Load one model at a time. Record warm timing, actual question/token counts, decode groups, memory observations, per-question score drift and full output/source-map parity. Include the supplied email, a list workload and semantic regressions; changing only scheduling must not be treated as permission to change content decisions.

Acceptance: invalid settings fail before loading a DLL, isolation remains covered offline, the selected configuration passes the regression gates, and speed measurements are repeated without concurrent tests/inference. Promote a larger default only if its measured benefit and semantic behavior support that choice. Record unsuccessful results too. No subsecond promise.

Also check normal startup memory: the current UI launcher starts every installed comparison model, although only the shared model is selected by default. Benchmark headroom with one loaded model does not establish headroom with that full startup configuration. Prefer loading comparison models only when needed in a later launcher change.

### P2 — Make input fit predictable before costly execution

Status: **planned**.

Expose a read-only preflight result distinguishing editor/body limits, passage-candidate limits, estimated model context, exact tokenizer fit and operation budgets. Give an actionable reason when an input will be returned unchanged or cannot run. Reuse planning and the model tokenizer; avoid a second pruning request. Keep original text intact and preserve separate passage/word-stage skip reasons.

Acceptance: boundary tests cover Unicode, long single lines, lists, exact context overflow and final-review overhead. A user can tell whether the whole message was processed. No partial-prefix success or misleading deletion statistics.

### P3 — Consolidate semantic acceptance and known failures

Status: **planned**.

Create one versioned evaluation entry point for all current strategies and policies, with source-map validity, useful-content checks, exact-review checks, filler coverage, stable output hashes, latency and downstream task checks. Include the supplied email's known relocation omission explicitly, alongside secondary requests, corrections, negation, zero/false values, contacts required for actions, quoted wording and dependent clauses. Report failures rather than averaging them away. Freeze additional synthetic cases before selecting a semantic change, and identify reused development data clearly.

Acceptance: every reported strategy comparison records matching source hashes, cleanup flags, model/runtime revision and execution settings. A release gate can fail for one critical omission even if token reduction improves. Changes to prompts or thresholds require paired output review; contract-test passes alone do not qualify.

### P4 — Reduce optional fine-word work

Status: **planned after the scheduling measurement**.

Profile retained-text candidate counts and useful additional deletions. Compare a bounded candidate schedule (for example, single-word scoring before conditionally useful adjacent-pair scoring) with current single-word-plus-pair scoring. Preserve combined review, protections, final material checks and passage-only fallback. Any candidate-ranking/model change requires semantic evaluation.

Acceptance: account for additional characters removed and latency together, with no new useful-content loss on the declared checks. If fine editing offers little benefit for the intended workflow, keep passage-only cleanup as the pilot scope and leave words experimental.

### P5 — Define and implement long-document behavior

Status: **planned; currently a documented product limit**.

Choose explicit supported document sizes first. For document windows, split on section/block boundaries, retain relevant surrounding context and cross-section references, preserve global review intent, and compose all source maps into original coordinates. Apply one shared budget/deadline and define conservative behavior when not every section can be examined. Consider a separate section-selection pass only after measuring its costs and semantic risks.

Acceptance: documents exceeding one request can be processed with explicit coverage information and correct mappings, without silent truncation, orphaned references or removal of text supplied for review. If this is outside the first pilot's scope, make the limit explicit in the product before the pilot.

### P6 — Finish the pilot workflow, then use real data for tuning

Status: **deferred until P1–P5 are implemented or explicitly scoped out**.

Choose one default passage strategy based on the consolidated evidence; keep development controls available separately. Make unchanged, skipped, fallback and rolled-back outputs understandable. Preserve the removal diff and plain output. Provide a local way to export a comparison for review without automatically collecting message text.

After engineering readiness, start the focused pilot on varied real messages with human-reviewed useful content and expendable text. Reserve unseen messages before tuning. Measure omissions, readable cleanup, time saved reviewing and complete downstream latency/cost. Do not start a real-message collection or pilot during this task.

## Work log

- Saved and pushed baseline `a97b2c1`; created `codex/project-improvements` for new work.
- Reviewed runtime orchestration, passage strategies, benchmark evidence, input limits, test suite and CI requirements.
- Selected native scheduling as the first implementation: it can be tested locally without changing semantic prompts or requiring real messages.
- Added worker/profile configuration for 1–32 isolated questions per decode, preserving the default of eight and clamping to the request slot limit. Worker properties and source-free timings identify the actual setting. Isolation tests now exercise 35 questions over full and partial groups at sizes 1, 2, 8, 16 and 32; invalid settings are rejected before any DLL load. The offline suite passes 426 tests.
- Completed the isolated benchmark: 54 measured timing runs and 1,152 pipeline case results. Guarded email medians are 3.936 / 4.104 / 4.364 seconds for groups 8 / 16 / 32; process dedicated-memory snapshots are 4.634 / 5.036 / 5.935 GiB. No output/map differences or new labelled content misses occurred. Score drift is recorded, including a maximum absolute option-probability change of 0.046726. Larger groups were rejected as a default change. The shared worker is restored at eight; no real-message pilot started.
- Next priority: P2 input preflight and processing-limit clarity, followed by P3 consolidated semantic acceptance. Scheduling configuration does not resolve the underlying question-token workload or the known content omissions.

## Maintenance boundaries

The staged executor is now over 1,000 lines and coordinates several strategies through shared mutable audit state and local imports. After the evaluation gates are consolidated, extract a common passage-stage result/guard interface and smaller orchestration functions without changing decisions. Keep sync/async, rollback, budget and source-map contracts as the refactor's acceptance criteria. Avoid combining that refactor with semantic prompt tuning.

Keep the pinned runtime/model checks and source-free tracked reports. IDE state, model files, runtime binaries and private message artifacts remain outside Git. New checkpoint searches, trained encoders and cross-request caching have lower priority than the measurable pipeline work above; they remain separate experiments with their own quality/cost evidence.

## References

[Current implementation](CURRENT_STATE.md), [engineering tracker](TASKS.md), [block-first results](BLOCK_FIRST.md), [runtime breakdown](RUNTIME_PERFORMANCE.md), [input limits](INPUT_LIMITS.md), [downstream QA](../benchmarks/PASSAGE_QUALITY.md).
