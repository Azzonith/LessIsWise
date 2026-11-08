# Next milestone with the current model

Updated 2026-11-09. Keep the installed Decider 4B checkpoint. The user authorized block-first passage selection first and deferred the focused real-message pilot until the engineering improvements are complete and only real-data tuning remains. This replaces the earlier pilot-first proposal.

The subsequent [project review and improvement plan](IMPROVEMENT_PLAN.md) records current priorities, acceptance criteria and work in progress. The saved block-first baseline is commit `a97b2c1` on `origin/main`.

## Outcome to prove

Demonstrate useful passage cleanup on representative support messages, with inspectable source removals and acceptable processing time. There is no target deletion percentage. A detail-dense message can remain almost unchanged. Contact fields are judged against their actual purpose rather than assumed universally necessary.

The existing extraction, source maps, protected ranges, rendering, diff, provider interface and benchmark machinery are reusable. The current guarded email result is a user-approved qualitative reference, not the only acceptable output.

## Authorized work and remaining sequence

1. **Implemented: block-first passage selection.** The optional strategy keeps whole useful blocks and refines mixed/uncertain blocks into guarded smaller spans. Small blocks go directly to existing span scoring. Protections, budgets, final review, diff, source maps and passage-to-word handoff are preserved. On the supplied email it gives identical guarded output in 3.82 versus 4.04 seconds, with 73 versus 82 questions. A separate list workload improved by about 4%. The 128 synthetic cases show no required/exact-fragment misses, but less filler removal than guarded. This is a modest improvement, not a subsecond solution. See [implementation and evidence](BLOCK_FIRST.md).
2. **Completed runtime comparison:** groups 16/32 are slower and use more GPU memory than eight on both measured inputs. All three strategies preserve baseline outputs/maps on 128 synthetic cases; score drift is recorded. The setting is configurable, but the default remains eight. [Native group experiment](NATIVE_GROUPS.md). Input preflight and processing-limit clarity are next in the [improvement plan](IMPROVEMENT_PLAN.md).
3. **Resolve remaining pipeline work before the pilot.** Explicit long-document processing remains an engineering gap, and fine word/pair scoring remains expensive. Choose and finish the intended pilot scope rather than treating undocumented limits or an optional prototype as complete production behavior. The current task does not implement document windows or undertake new model training.
4. **Deferred: focused real-message pilot.** Once engineering work is complete, establish a varied set with reviewed useful content and expendable material. Twenty to thirty messages is a proposed pilot size, not evidence of statistical sufficiency. Include mostly important detail, mixed-topic messages, incidental contacts, action-recipient contacts, lists, quoted material and genuine secondary requests. Reserve unseen messages before real-data tuning. Judge meaningful omissions and readable cleanup, not just substring matches. Evaluate a downstream task against unpruned input and measure net latency/cost, including downstream cache behavior. Human-reviewed usefulness and profitable automatic preprocessing are separate outcomes.

If the focused pipeline earns further work, add explicit long-document processing with section boundaries, surrounding context, cross-section dependency handling, source-map composition and operation budgets. Current question batching does not implement document chunking. Longer or repeatedly reused material may better amortize cleanup cost, but that benefit needs measurement.

## Initial product scope

Use one clearly explained passage-cleaning policy and the existing diff for a focused pilot. Keep optional experimental paths available for development without making them prerequisites for the pilot. Fine word/pair compression has low priority: the recorded sample cost roughly 30 seconds while removing only 36 characters beyond passage cleanup. That is evidence about that sample, not every possible input.

## Continue, narrow or stop

Continue when reviewed outputs save useful effort or the complete downstream workflow shows a measurable benefit, with no recurring important omissions in the pilot. Prefer a simpler pipeline if it performs comparably. Do not require subsecond latency as a universal condition for a reviewed tool, or assume that a multi-second cleanup step benefits a short one-shot model request.

If the focused workflow does not provide a benefit after these comparisons, narrow the use case or stop further investment. Another model search, a fixed compression ratio, and a larger pile of synthetic passing tests do not independently resolve that decision.

The optional block-first control and execution path are implemented. The checkpoint, default strategy and native question-group size remain unchanged. No real messages were collected and no pilot was started.
