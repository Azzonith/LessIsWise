# Next milestone with the current model

Updated 2026-11-29. The current product scope uses Flash v1.3 BF16 isolated with Passages as the default and the entire source in context. Automatic long-document processing is tracked separately.

The subsequent [project review and improvement plan](IMPROVEMENT_PLAN.md) records current priorities, acceptance criteria and work in progress. The saved block-first baseline is commit `a97b2c1` on `origin/main`.

## Outcome to prove

Demonstrate useful passage cleanup on representative support messages, with inspectable source removals and acceptable processing time. There is no target deletion percentage. A detail-dense message can remain almost unchanged. Contact fields are judged against their actual purpose rather than assumed universally necessary.

The existing extraction, source maps, protected ranges, rendering, diff, provider interface and benchmark machinery are reusable. The current guarded email result is a user-approved qualitative reference, not the only acceptable output.

## Authorized work and remaining sequence

1. **Implemented: block-first passage selection.** The optional strategy keeps whole useful blocks and refines mixed/uncertain blocks into guarded smaller spans. Small blocks go directly to existing span scoring. Protections, budgets, final review, diff, source maps and passage-to-word handoff are preserved. On the supplied email it gives identical guarded output in 3.82 versus 4.04 seconds, with 73 versus 82 questions. A separate list workload improved by about 4%. The 128 synthetic cases show no required/exact-fragment misses, but less filler removal than guarded. This is a modest improvement, not a subsecond solution. See [implementation and evidence](BLOCK_FIRST.md).
2. **Completed input-limit reporting.** The Flash UI preserves the original, checks fit before inference, and reports limits for the whole operation and individual stages. [Current input limits](INPUT_LIMITS.md).
3. **Validate the release scope.** Run the Flash regression suite on the selected defaults and verify a clean installation and a live cleanup on the target machine.
4. **Run the focused real-message pilot.** Use a varied set with human-reviewed useful content and expendable material. The proposed first sample is 20–30 messages. Include detail-dense text, multiple topics, contacts needed for actions, lists, quoted material and secondary requests. Reserve unseen messages before tuning. Measure meaningful omissions, readability and review time. For automatic preprocessing, measure downstream correctness and total latency and cost against the unpruned input with the expected cache behavior.

Automatic long-document Passages is a separate improvement. The plan covers section windows, cross-section context, exact source maps and explicit coverage under a shared operation budget. [Long-document acceptance criteria](IMPROVEMENT_PLAN.md#p5--automatically-process-long-documents-in-passages).

## Initial product scope

Use Passages and the existing removal diff for documents that fit with their required checks. Passages → words remains experimental.

## Continue, narrow or stop

Continue when reviewed outputs save useful effort or the complete downstream workflow shows a measurable benefit, with no recurring important omissions in the pilot. Prefer a simpler pipeline if it performs comparably. Do not require subsecond latency as a universal condition for a reviewed tool, or assume that a multi-second cleanup step benefits a short one-shot model request.

If the focused workflow does not provide a benefit after these comparisons, narrow the use case or stop further investment. Another model search, a fixed compression ratio, and a larger pile of synthetic passing tests do not independently resolve that decision.
