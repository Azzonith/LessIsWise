# Active engineering tasks

Updated 2026-11-09. Work proceeds in the order below. Evidence, changes, and remaining work are recorded here as each task finishes.

Quality objective (2026-11-08): remove expendable material without a target removal percentage. A message consisting almost entirely of important details should remain mostly intact, apart from routine greetings and sign-offs. The earlier roughly 45% reduction is an accepted example of cleanup, not a minimum or target. See [encoder feasibility and calibration](ENCODER_COMPRESSION.md).

| Order | Task | Status |
| --- | --- | --- |
| 1 | Audit large inputs: per-request limits and behavior beyond those limits | Complete |
| 2 | Verify word scoring receives only retained passage output; fix any unnecessary work | Complete |
| 3 | Measure the current speed bottleneck and assess the subsecond expectation | Complete |
| 4 | Reduce passage questions by checking preservation only for proposed removals | Complete |
| 5 | Evaluate one binary keep-probability question per passage | Complete |
| 6 | Test the supplied Markdown support email with the binary keep prototype | Complete |
| 7 | Make the faster passage option preserve requests/context and remove incidental text | Complete |
| 8 | Assess a smaller trained encoder and record the user-approved quality reference | Complete (research) |
| 9 | Test PPLX Decider Flash through Hugging Face GGUF and llama.cpp on the local GPU | Complete |
| 10 | Implement block-first passage decisions and refine mixed blocks | Complete |
| 11 | Measure larger isolated GPU question groups with unchanged semantic policy | Complete; keep eight |
| 12 | Resolve remaining input/pipeline scope before the real-message pilot | Planned follow-up |
| 13 | Focused real-message pilot and tuning | Deferred until engineering work is complete |

## 1. Large inputs

- Trace web, planner, provider, and native runtime limits.
- Exercise boundary and overflow behavior without silently truncating input.
- Document supported batching, fallbacks, and any gaps; fix mechanical defects found.

Completed: [limits and overflow behavior](INPUT_LIMITS.md). Question batching retains full-document context; automatic document chunking is absent. Added offline and native boundary regression tests in `tests/test_large_inputs.py`. Existing guards retain/reject oversized input without truncation. No chunking policy was invented as part of this audit.

## 2. Passage-to-word handoff

- Inspect both synchronous and asynchronous execution.
- Verify candidate generation, model context, and budgets use retained passage text.
- Add regression coverage for any missing guarantee.

Completed: actual word inference already used retained passage output. Removed speculative original-text fine planning and candidate construction; original words are indexed only for the final audit. All UI model choices now explicitly use passage-first execution, including with cleanup flags disabled. The original is still required by the final whole-document material check. Added sync/async and legacy/shared regression checks that inspect the actual fine-plan input and model context; updated web threshold tests to require a passage stage. Focused checks pass (81 engine/provider/boundary tests and 16 web checks). Full-suite verification follows the performance work.

## 3. Speed

- Profile the active native model on the existing test message in both modes.
- Separate planning/transport time, prefix evaluation, question evaluation, and sequential reviews.
- Research the model/runtime's performance claims against the measured workload.
- Record reproducible measurements and prioritized improvements; apply safe fixes supported by evidence.

Completed: [runtime investigation and proposed follow-ups](RUNTIME_PERFORMANCE.md), including primary model-publisher sources. Added native timing diagnostics and a source-free profiling command. Three warm runs per mode reproduce the delay: the main cost is evaluating question branches (143 slots in passage mode; 538 in word mode). Removed unused hunk computations and accelerated exact hunk construction. Median passage time improved 6.72 → 6.32 seconds; word mode 30.72 → 29.40 seconds, with identical before/after output hashes. A five-call single-question probe measured 0.184 seconds median. The word stage receives 1,427 retained characters from the 2,647-character original. Native worker time remains about 98% of each operation.

## 4. Conditional passage checks

The 143-question sample consists of 47 spans × three judgments, plus the document-review guard and final supplied-material check. Test a role-first schedule: keep the existing prompts/cutoffs, but run information/request checks only where enabled removal probability exceeds the cutoff. Compare full-schedule and conditional outputs, source maps, quality cases, counts, and warm timings before changing the running app.

Completed: native execution `role-then-candidate-guards-v1` classifies roles first, then checks only possible removals. Every possible deletion still gets both unchanged preservation questions. Missing checks cannot authorize deletion, and unasked scores are null/absent in the audit. Worst-case guard budgets are reserved offline. The sample has 18 possible removals: 47 + 1 + 18 × 2 + 1 = 85 questions (down from 143), 15,832 input tokens (down from 23,804), and median passage time 4.11 seconds (down from 6.32). Three warm runs share the previous output hash. A live word-mode check also preserves its previous output hash.

Validation: 364 tests pass; Ruff, formatting, mypy, and diff checks pass. A live paired full/conditional comparison across 70 existing regression cases found identical text/source maps and zero labelled required-fragment misses in both schedules; 579 total questions became 357. Restarted the owned UI and verified its live API reports 85 questions, 18 guarded passages, 58 unasked guards, and the matching baseline output hash. [Measurements and limits](RUNTIME_PERFORMANCE.md#current-conditional-passage-checks).

## 5. One keep-probability question

Evaluate an isolated alternative: one policy-aware yes/no question per passage, reading `P(keep)` from the option logits. Retain caller protections, document-review protection, source rendering, and final supplied-material review. Compare information retention, filler removal, policy options, question count, and latency against the active conditional schedule. Do not change the default based on question count alone; record the trial even if it fails.

Completed: [one-question trial and evidence](KEEP_PROBABILITY.md). Added an isolated benchmark, without changing the application default. On the private sample, questions fell from 85 to 49 and median warm runtime from 4.13 to 2.43 seconds. The policy-aligned 90-case comparison has zero labelled required/exact-fragment misses for either variant; binary removed 287/494 labelled filler words versus 447/494 for the active schedule. The simpler architecture is viable but has a different compression level. A contact-policy/retention-label mismatch in the initial all-flags run is explicitly documented; the aligned comparison uses contact cleanup off for the 20 evaluation cases. No prompt or threshold tuning was used to obtain the results. 369 tests and lint/format/type checks pass. Calibration, downstream QA, and production adoption remain follow-up work, not completed features.

## 6. Supplied Markdown email

Run the new verbatim Markdown sample (including emphasis, mailto links, lists, and signature breaks) through the binary keep prototype. Use boilerplate cleanup on, contact cleanup off, and the default removal cutoff. Inspect technical/request retention, actual removals, whitespace/Markdown, source maps, and repeated warm timings. Keep source and output artifacts under ignored `benchmark-results/`; do not switch the application default as part of this test.

Completed with a quality failure: the binary prototype consistently removed the genuine secondary request and its supporting issue detail, while retaining the unrelated chair aside and some thanks. Its median was 2.36 seconds, 46 actual questions, and 44.1% character reduction. Technical incident checks and contact-policy checks passed; maps validated and output hashes were stable over all three measured runs. The active schedule took 4.07 seconds and 82 questions but lost the office-relocation context instead. Neither variant passed every declared retention check on this example. The binary keep scores ranked the secondary request (0.198) and supporting detail (0.247) below the unrelated chair aside (0.350), so a single cutoff adjustment cannot fix both retention and removal here. The application default was not changed. [Source-free failure evidence](../benchmarks/results/keep-markdown-smoke-v1.json); cleaned Markdown, maps, per-span scores, and highlighted HTML diffs remain in ignored local artifacts.

## 7. Faster passage option

Find a general one-question policy that preserves every substantive topic/request and useful context, including dependent follow-up sentences, while removing incidental asides. Use the supplied message as a development example, never a keyword gate. Freeze additional synthetic validation cases before selecting a candidate. Compare retention, compression, protections, source maps, runtime and staged-word behavior. Integrate a successful result into the app only after checks pass; otherwise preserve and report unsuccessful evidence.

Completed: **Passages · faster** is now selectable in the running app for the shared model. It uses one deletion-loss/keep score per span and a conditional keep veto only for possible deletions. Reference-aware syntax grouping prevents orphaned pronoun/consequence clauses. The supplied email preserves all 26 declared retention checks, including relocation and the complete secondary request, removes the chair/coffee/family/footer asides, and has no orphaned family clause. Some framing and thanks remain.

Three alternating warm runs give 3.38 seconds and 57 questions versus 4.04 seconds and 82 for the guarded comparison. The final integrated 110-case run has zero labelled required/exact-fragment misses and valid source maps, with 388/626 labelled filler words removed. 387 tests, lint/format/type checks pass. UI verification covers the supported-model selector, diff/plain output, decision table and final email result; the app tab is left on the new mode. Existing defaults remain unchanged. [Implementation, evidence and limitations](FASTER_PASSAGES.md). Rejected one-question prompts and failures remain recorded; these are development/regression results, not held-out proof of safety.

## 8. Smaller trained encoder feasibility

Completed research: [architecture, primary sources, local baseline evidence and calibration](ENCODER_COMPRESSION.md). A small bidirectional encoder could score all passages together per document chunk and remove the repeated decision-question workload. A ModernBERT-style backbone requires task-specific fine-tuning; LLMLingua-2 is an available trained baseline, already faster on our historical short-message CPU observations but with observed quality losses at aggressive compression. Matching the older roughly 44–45% email cleanup is the quality reference, not a universal deletion quota. A training/prototype run and held-out speed/quality comparison remain proposed work; the running app and its defaults were not changed.

## 9. PPLX Decider Flash through llama.cpp

Completed: [model-format explanation, protocol verification, quality and timing evidence](PPLX_FLASH_EVALUATION.md). Used Perplexity's official pinned Q8 GGUF through the existing b11669 Vulkan runtime on the RX 9070 XT. Added an isolated benchmark adapter for protocol-v3 inline readouts and noncausal full attention; stock `/v1/systemone` uses the older protocol and was not used. Native Safetensors remain an alternative through Perplexity's Python runtime, whose documented acceleration uses PyTorch/CUDA.

Both joint and independent-question schedules were checked on 118 synthetic cases. Independent questions reduce wording misses but cost more time on the email. Three measured warm runs give PPLX binary keep medians of 5.35 seconds (joint) and 9.68 seconds (independent), versus the existing guarded 4.02 and keep-veto 3.30. The PPLX outputs lose a contact field or the secondary request, respectively. A shorter shared-policy trial was faster but lost important details and was rejected. Precision/runtime differences and development-data limits are explicit; no native-PyTorch speed claim is made.

Interpretation correction: contact fields are not universally needed, and those pipeline rows use different policies. A matched simple-keep rerun gives the current model 2.25 seconds and 8,877 tokens for the same 46 questions versus PPLX joint 5.35 seconds and 9,251. The current simple policy loses the keyboard request and retains the chair aside; PPLX joint does the reverse. This does not establish categorical quality superiority for the current model. The [updated report](PPLX_FLASH_EVALUATION.md#matched-policy-control-and-interpretation) separates policy checks, semantic quality, token accounting and untested runtime/precision explanations.

The eight new detail-dense/courtesy cases exercise the no-quota objective. The current guarded model preserves their required content and removes all labelled greetings/sign-offs. Comparison HTML and private Markdown remain ignored; source-free reports are tracked under `benchmarks/results/`. No model default or application UI was changed. Validation: 394 tests, Ruff formatting/lint and source mypy pass; the setup command verifies official checksums and protocol metadata.

## 10. Focused current-model milestone

Authorized 2026-11-08: implement block-first passage decisions using the current checkpoint, retaining whole useful paragraphs/lists and refining only mixed or uncertain blocks. Preserve deletion guards, document-review protection, caller protections, source maps, execution budgets and the retained-text word handoff. Compare behavior and timings with the current passage modes using the existing supplied example and synthetic cases. The real-message pilot is explicitly deferred until the planned improvements are complete; no real-data pilot begins in this task. Larger GPU groups and long-document processing are separate follow-ups.

Completed: the optional **Group paragraphs and lists first** control is available for shared-model passage and passage/word modes. Blocks with fewer than four spans use direct guarded scoring; larger blocks use one keep/remove/refine decision and only mixed/uncertain blocks receive finer questions. Whole-block deletion needs >90% removal plus both preservation checks. Deferred refinement budgets, review rollback, caller protections and final source maps are retained. The checkpoint, default strategy and GPU question-group size remain unchanged.

Three alternating warm email runs produce the exact guarded output in 3.817 seconds median versus 4.043, with 73 questions versus 82. A separate frozen list-heavy workload gives 1.969 versus 2.048 seconds and 39 versus 44 questions, retaining every non-courtesy source line in both paths. These are modest gains: the model refines many lists instead of keeping them whole. The 128 synthetic content checks have no missing required/exact fragments for block-first; guarded has zero required and one exact-review failure. Block-first removes 592/722 labelled filler words versus guarded's 646/722, so the new path remains optional. No universal deletion ratio or general quality superiority is claimed.

Validation: 412 tests pass; Ruff lint/format and source mypy pass. Live browser checks cover the grouping control, legacy/faster-mode compatibility, email plain/diff output, block decision inspection and passage-to-word cleanup with zero/false values preserved. The small word-mode example removes only greeting/thanks, and its word scores exclude those removed passages. No browser console warnings/errors were observed. [Implementation, reproducible measurements, rejected trials and remaining limits](BLOCK_FIRST.md).

## 11–13. Remaining work and deferred pilot

Completed 2026-11-09: [native group configuration, measurements and decision](NATIVE_GROUPS.md). Groups 8/16/32 were measured with identical prompts and all three strategies, using the supplied email, a list workload and 128 synthetic cases. The 16/32 settings preserve baseline text/maps in all cases but are slower and use more GPU memory. Guarded email medians are 3.936/4.104/4.364 seconds in-process; no HTTP speedup is claimed. Keep eight as the default. Numeric score drift is recorded explicitly. 426 tests pass; full repository lint/format, source types, package build and live loopback checks pass. The owned shared worker is restored.

The next priority is input preflight and clear processing limits. Automatic document chunking remains absent; existing oversize-input preservation behavior is documented in [input limits](INPUT_LIMITS.md). Before the real-message pilot, finish the selected engineering scope and make any retained product limits explicit. Do not treat synthetic passing cases as a completed real-message evaluation. [Project review, priorities and acceptance criteria](IMPROVEMENT_PLAN.md) defines the next work; [current milestone sequence](NEXT_MILESTONE.md) preserves the pilot timing.

## Validation for tasks 1–3

- 356 tests passed, including large-input guards, sync/async retained-text handoff, UI passage-first execution, exact Unicode hunk properties, native question isolation, and existing source-map/rollback contracts.
- Ruff checks/formatting and mypy pass.
- Restarted the owned UI and native worker using the repository launchers so the running application uses these changes.
- Live HTTP checks on a synthetic 64-character message confirmed passage-first word execution with cleanup both enabled and disabled. With cleanup enabled, only the 32 retained characters reached word planning.
- The first three requested tasks are complete. Automatic long-document chunking and the performance experiments above are documented gaps/follow-ups, not completed features.
