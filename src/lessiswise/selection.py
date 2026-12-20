"""One-shot selection for cleanup providers without probability readout."""

import re
from collections.abc import Generator, Mapping
from typing import Any

from .errors import ConfigurationError
from .models import DecisionRequest, Plan, SourceRange, SpanDecision, Unit, merge_ranges
from .passage_selection import PROMPT_VERSION, REVIEW_QUESTION, selection_request
from .passage_spans import SPAN_SEGMENTER, deletion_groups, partition_passages
from .planning import estimate_request
from .policy import _Policy
from .providers.base import ProviderInfo
from .rendering import PassageOutcome, passage_removals, render_deletions, validate_mapping
from .segmentation import fenced_ranges, sentence_ranges


def role_units(
    text: str, protected: tuple[SourceRange, ...], *, fences: tuple[SourceRange, ...] = ()
) -> tuple[Unit, ...]:
    units: list[Unit] = []
    for line in re.finditer(r"[^\r\n]+", text):
        for source in sentence_ranges(text, SourceRange(line.start(), line.end())):
            units.append(
                Unit(
                    f"r{len(units) + 1:05d}",
                    source,
                    len(units),
                    "sentence_or_line",
                    ("caller_protected",)
                    if any(source.start < p.end and p.start < source.end for p in protected)
                    else ("fenced_block",)
                    if any(
                        source.start < fence.end and fence.start < source.end for fence in fences
                    )
                    else (),
                )
            )
    return tuple(units)


def selection_plan(
    text: str, provider: ProviderInfo, policy: _Policy, protected: tuple[SourceRange, ...]
) -> Plan:
    caps = provider.capabilities
    if policy.delete_threshold != 0.55:
        raise ConfigurationError("A custom passage threshold requires a scoring provider.")
    fences = fenced_ranges(text)
    protected = merge_ranges(protected, len(text))
    units = partition_passages(text, role_units(text, protected, fences=fences))
    protected = merge_ranges((*protected, *fences), len(text))
    if not text.strip():
        return Plan(units, protected, (), (), "empty_input")
    candidates = tuple(u for u in units if u.eligible)
    if not candidates or not policy.passage_cleanup:
        return Plan(units, protected, (), (), "no_candidates")
    if len(units) > 512 or len(candidates) + 1 > caps.max_questions:
        return Plan(units, protected, (), (), "passage_candidate_limit")
    request = selection_request(text, candidates, policy, None)
    estimate = estimate_request(provider, request)
    if estimate > min(caps.max_request_tokens, caps.max_context_tokens):
        return Plan(units, protected, (), (), "context_limit")
    return Plan(units, protected, (request,), (estimate,))


def selection_program(
    text: str, plan: Plan, policy: _Policy
) -> Generator[DecisionRequest | tuple[DecisionRequest, ...], Mapping[str, float], PassageOutcome]:
    scores = yield plan.requests[0]
    review = scores[REVIEW_QUESTION] >= 0.5
    selected = {u.id for u in plan.units if u.eligible and scores[u.id + ".remove"] == 1}
    mixed = {u.block for u in plan.units if u.id not in selected}
    decisions = []
    rows: list[dict[str, Any]] = []
    removed = set()
    for u in plan.units:
        drop = not review and u.id in selected and u.block not in mixed
        if drop:
            removed.add(u.id)
        reason = (
            u.protections[0]
            if not u.eligible
            else "protected_review_task"
            if review
            else "model_selected_passage"
            if drop
            else "partial_sentence_requires_verification"
            if u.id in selected
            else "model_kept_passage"
        )
        decisions.append(SpanDecision(u.id, u.source, not drop, reason))
        rows.append(
            dict(
                id=u.id,
                start=u.source.start,
                end=u.source.end,
                removed=drop,
                role="remove" if drop else "keep",
                probabilities={},
                selected=u.id in selected,
                retention_reason=reason if not drop else None,
            )
        )
    groups = deletion_groups(role_units(text, plan.protected_ranges), plan.units, removed)
    cuts = passage_removals(text, tuple(s for s, whole in groups if whole), plan.protected_ranges)
    output, mapping = render_deletions(text, cuts, plan.protected_ranges)
    validate_mapping(text, output, mapping, plan.protected_ranges)
    audit = dict(
        removal_rule="complete_sentence_selection",
        passage_execution=PROMPT_VERSION,
        passage_segmenter=SPAN_SEGMENTER,
        review_task_check=dict(protected_document=review, probability=scores[REVIEW_QUESTION]),
        role_passages=rows,
        scored_questions=len(scores),
        role_stages=[],
        candidates=[],
        candidate_count=0,
        checks=[],
        approved_edits=[],
        final_material_check=None,
        scope_removals=[dict(start=r.start, end=r.end) for r in cuts],
    )
    return tuple(decisions), (output, mapping), audit
