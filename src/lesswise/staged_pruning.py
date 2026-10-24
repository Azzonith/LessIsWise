"""Passage role classification, followed by fresh word edits on retained text."""

import math
import re
from collections.abc import Generator, Mapping
from dataclasses import replace
from typing import Any

from .errors import ConfigurationError, ProviderError, ResponseError
from .models import (
    DecisionRequest,
    Plan,
    Question,
    SourceMapEntry,
    SourceRange,
    SpanDecision,
    Unit,
    merge_ranges,
)
from .policy import CONTACT_DETAILS_RULE, PruningPolicy
from .providers.base import ProviderInfo
from .rendering import identity_map, validate_mapping
from .segmentation import sentence_ranges
from .word_pruning import (
    WordOutcome,
    edit_requests,
    make_word_plan,
    render_deletions,
    word_candidates,
    word_program,
)

STAGED_SEGMENTER = "sentence-line-roles-then-words-v3"
ROLE_NAMES = ("substantive", "preamble", "ancillary", "under_discussion")
ROLE_OPTIONS = (
    "Case information: issue details, facts, identifiers, priority, constraints, history, "
    "or required actions.",
    "A redundant announcement of writing or speaking, whose removal loses no issue detail, "
    "identifier, priority, or action.",
    "A routine notice, disclaimer, greeting, or other ancillary social wording.",
    "Material the source author asks the recipient to assess or rewrite.",
)
ROLE_QUESTION = (
    "What function does the selected passage serve in the source message? Use the whole "
    "message. If removing it loses a unique case detail or identifier, choose case information "
    "even when the sentence begins by announcing communication. Priority and urgency are "
    "case information. A preamble is redundant only when the actual issue or request is "
    "already stated elsewhere. Material requested for assessment or rewriting must be kept "
    "as review material."
)
CONTACT_ROLE_NAME = "redundant_contact"
CONTACT_ROLE_OPTION = (
    "Requester contact details already held in ticket metadata, with no case fact or action."
)
MATERIAL_NAMES = ("not_requested", "preserved", "missing_or_altered")
MATERIAL_OPTIONS = (
    "No assessment or rewriting of supplied wording is requested.",
    "Assessment or rewriting is requested and the supplied material is preserved verbatim.",
    "Assessment or rewriting is requested but the supplied material is missing or altered.",
)
MATERIAL_QUESTION = (
    "Compare the original and edited message. Determine whether the source author asks "
    "the recipient to assess or rewrite supplied text, and whether that material remains "
    "available verbatim in the edited message. Ordinary operational instructions and "
    "generic notices are not requests to assess or rewrite wording. Choose the best description."
)


def material_questions(unit_id: str, policy: PruningPolicy) -> tuple[Question, ...]:
    return tuple(
        Question(
            f"{unit_id}.{name}", unit_id, "information", MATERIAL_QUESTION, MATERIAL_OPTIONS, index
        )
        for index, name in enumerate(MATERIAL_NAMES)
    )


def material_requests(
    text: str, after: str, provider: ProviderInfo, policy: PruningPolicy, goal: str | None
) -> tuple[tuple[DecisionRequest, ...], tuple[int, ...]]:
    return edit_requests(
        text,
        [
            {
                "id": "material_check",
                "after": after,
                "selected": "Final supplied-material check",
                "assessment": "document_review",
            }
        ],
        provider,
        policy,
        goal,
        question_factory=material_questions,
    )


def role_units(text: str, protected: tuple[SourceRange, ...]) -> tuple[Unit, ...]:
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
                    else (),
                )
            )
    return tuple(units)


def role_recipe(policy: PruningPolicy) -> tuple[tuple[str, ...], tuple[str, ...], str]:
    if policy.shared_scoring:
        # Keep the category set fixed. Redundant contacts share the ancillary
        # action instead of creating a fifth competitor in the distribution.
        shared_options: tuple[str, ...] = ROLE_OPTIONS
        instructions = (
            "What function does the selected passage serve in the full source message? "
            "Case information includes unique issue facts, affected systems or accounts, "
            "priority, constraints, history, timing, and required operational actions. "
            "A passage containing any such case information must stay. "
            "A communication announcement is a redundant preamble only when its issue or request "
            "is already stated elsewhere. Material explicitly requested for assessment or "
            "rewriting is review material. Ordinary help requests are case information. "
        )
        if policy.remove_contact_details:
            ancillary = (
                "A routine notice, disclaimer, greeting, ancillary social wording, "
                "or redundant requester contact details already in ticket metadata."
                if policy.remove_boilerplate
                else "Only redundant requester contact details already in ticket metadata."
            )
            shared_options = (
                shared_options[0] + " Excludes routine requester contacts already in metadata.",
                shared_options[1],
                ancillary,
                shared_options[3],
            )
            instructions += (
                "Routine requester contact fields, including email and phone, are already held "
                "in ticket metadata: classify pure reachability information as ancillary, "
                "not as a unique case identifier. Keep contact values when they identify an "
                "affected account, explain a fault, specify an operational recipient, or are "
                "wording under review. Mixed contact-and-issue passages are case information. "
            )
        else:
            instructions += " Requester email and phone values must be retained."
        if not policy.remove_boilerplate:
            instructions += (
                " Boilerplate removal is disabled; retain notices, greetings and preambles."
            )
        else:
            instructions += (
                "Routine reusable notices and greetings are ancillary even when they contain "
                "generic statements or instructions; case-specific instructions must stay. "
            )
        if policy.preserve_tone:
            instructions += " Treat social tone and sentiment as substantive content to keep."
        return ROLE_NAMES, shared_options, instructions
    names: tuple[str, ...] = ROLE_NAMES
    options: tuple[str, ...] = ROLE_OPTIONS
    instructions = ROLE_QUESTION
    if policy.remove_contact_details:
        names += (CONTACT_ROLE_NAME,)
        options = (
            options[0]
            + " Excludes routine requester contact fields duplicated in ticket metadata.",
            *options[1:],
            CONTACT_ROLE_OPTION,
        )
        instructions += " " + CONTACT_DETAILS_RULE
    if policy.preserve_tone:
        instructions += " Treat social tone and sentiment as substantive content to keep."
    return names, options, instructions


def role_questions(unit_id: str, policy: PruningPolicy) -> tuple[Question, ...]:
    if policy.shared_scoring and unit_id == "document_review":
        return (
            Question(
                "document_review.context_required",
                unit_id,
                "information",
                "Does the author explicitly ask the recipient to assess, explain, revise, "
                "or rewrite "
                "wording supplied in the original message? Ordinary operational help requests and "
                "generic footer instructions are not requests to assess supplied wording.",
            ),
        )
    names, options, instructions = role_recipe(policy)
    return tuple(
        Question(
            f"{unit_id}.{role}",
            unit_id,
            "filler"
            if role in ("preamble", "ancillary", CONTACT_ROLE_NAME, "remove")
            else "information",
            f"For the proposed edit with id {unit_id}, {instructions}",
            options,
            index,
        )
        for index, role in enumerate(names)
    )


def removable_roles(policy: PruningPolicy) -> tuple[str, ...]:
    if policy.shared_scoring:
        return (("preamble",) if policy.remove_boilerplate else ()) + (
            ("ancillary",) if policy.remove_boilerplate or policy.remove_contact_details else ()
        )
    return (("preamble", "ancillary") if policy.remove_boilerplate else ()) + (
        (CONTACT_ROLE_NAME,) if policy.remove_contact_details else ()
    )


def initial_role_policy(policy: PruningPolicy) -> PruningPolicy:
    # Keep the established boilerplate prompt/distribution byte-for-byte when
    # contact cleanup is also enabled. Contact decisions run only afterward.
    return (
        replace(policy, remove_contact_details=False)
        if policy.remove_boilerplate and not policy.shared_scoring
        else policy
    )


def role_row(unit: Unit, scores: Mapping[str, float], policy: PruningPolicy) -> dict[str, Any]:
    names, _, _ = role_recipe(policy)
    probabilities = {name: scores[f"{unit.id}.{name}"] for name in names} if unit.eligible else {}
    role = "caller_protected"
    if probabilities:
        if not math.isclose(sum(probabilities.values()), 1, abs_tol=1e-5):
            raise ResponseError("Role probabilities must form one categorical distribution.")
        ordered = sorted(probabilities, key=lambda key: probabilities[key], reverse=True)
        role = ordered[0] if probabilities[ordered[0]] > probabilities[ordered[1]] else "uncertain"
        if role != "uncertain" and probabilities[role] <= policy.delete_threshold:
            role = "uncertain"
    drop = role in removable_roles(policy)
    review = "under_discussion"
    protect_exact = role == review or (
        role == "uncertain"
        and probabilities[review] >= min(probabilities[name] for name in names if name != review)
    )
    return {
        "id": unit.id,
        "start": unit.source.start,
        "end": unit.source.end,
        "role": role,
        "probabilities": probabilities,
        "role_stage": "joint"
        if policy.shared_scoring
        else "contacts"
        if policy.remove_contact_details
        else "boilerplate",
        "removal_probability": max(
            (probabilities.get(name, 0) for name in removable_roles(policy)), default=0
        ),
        "removed": drop,
        "word_editing": "removed_passage"
        if drop
        else "protected_review_material"
        if protect_exact
        else "eligible",
    }


def role_entries(text: str, units: tuple[Unit, ...]) -> list[dict[str, str]]:
    return [
        {
            "id": u.id,
            "after": render_deletions(text, (u.source,))[0],
            "selected": text[u.source.start : u.source.end],
            "assessment": "passage_role_edit",
        }
        for u in units
        if u.eligible
    ]


def passage_removal(
    text: str, source: SourceRange, protected: tuple[SourceRange, ...]
) -> SourceRange:
    """Remove an empty line's separator too, unless the caller protects it."""
    start = max(text.rfind("\n", 0, source.start), text.rfind("\r", 0, source.start)) + 1
    newline = re.search(r"\r\n|\r|\n", text[source.end :])
    end = source.end + newline.start() if newline else len(text)
    after = source.end + newline.end() if newline else len(text)
    if not text[start : source.start].strip() and not text[source.end : end].strip():
        expanded = SourceRange(start, after)
        if not any(expanded.start < p.end and p.start < expanded.end for p in protected):
            return expanded
    elif not text[start : source.start].strip():
        # A removed introduction at the start of a line must not leave its
        # separating spaces before the surviving sentence.
        after = source.end
        while after < len(text) and text[after] in " \t":
            after += 1
        expanded = SourceRange(start, after)
        if not any(expanded.start < p.end and p.start < expanded.end for p in protected):
            return expanded
    return source


def make_staged_plan(
    text: str,
    provider: ProviderInfo,
    policy: PruningPolicy,
    goal: str | None,
    protected_ranges: tuple[SourceRange, ...],
) -> Plan:
    if not provider.capabilities.supports_choice_readout:
        raise ConfigurationError("Staged pruning requires a categorical decision provider.")
    if policy.shared_scoring and not provider.capabilities.supports_shared_scoring:
        raise ConfigurationError("Shared scoring requires the native multi-slot adapter.")
    protected = merge_ranges(protected_ranges, len(text))
    passages = role_units(text, protected)
    units = (
        word_candidates(text, protected, fine_only=True)[0]
        if policy.profile == "word-v1"
        else passages
    )
    if not text.strip():
        return Plan(units, protected, (), (), "empty_input")
    fine_plan = (
        make_word_plan(
            text,
            provider,
            replace(
                policy,
                remove_boilerplate=False,
                remove_contact_details=False,
                shared_scoring=False,
                delete_threshold=policy.word_delete_threshold,
                retain_threshold=policy.word_retain_threshold,
            ),
            goal,
            protected,
            fine_only=True,
        )
        if policy.profile == "word-v1"
        else Plan((), protected, (), (), "no_candidates")
    )
    if fine_plan.skip_reason not in (None, "no_candidates"):
        return replace(fine_plan, units=units)
    if len(passages) > policy.max_word_candidates:
        return Plan(units, protected, (), (), "word_candidate_limit")
    entries = role_entries(text, passages)
    if policy.shared_scoring and entries:
        entries.append(
            {
                "id": "document_review",
                "after": text,
                "selected": "Entire original message",
                "assessment": "passage_role_edit",
            }
        )
    try:
        requests, estimates = edit_requests(
            text,
            entries,
            provider,
            initial_role_policy(policy),
            goal,
            question_factory=role_questions,
        )
        contact_requests, contact_estimates = (
            edit_requests(
                text,
                entries,
                provider,
                replace(policy, remove_boilerplate=False),
                goal,
                question_factory=role_questions,
            )
            if policy.remove_boilerplate
            and policy.remove_contact_details
            and not policy.shared_scoring
            else ((), ())
        )
        final_requests, final_estimates = material_requests(text, text, provider, policy, goal)
    except ConfigurationError as error:
        if str(error) != "word_context_limit":
            raise
        return Plan(units, protected, (), (), "context_limit")
    if not requests and not fine_plan.requests:
        return Plan(units, protected, (), (), "no_candidates")
    # Reserve the uncompressed fine stage, including its review budget. Actual
    # word requests are built only after roles have been decided.
    return Plan(
        units,
        protected,
        requests,
        estimates,
        reserved_requests=len(fine_plan.requests)
        + fine_plan.reserved_requests
        + len(final_requests)
        + len(contact_requests),
        reserved_input_tokens=sum(fine_plan.estimated_input_tokens)
        + fine_plan.reserved_input_tokens
        + sum(final_estimates)
        + sum(contact_estimates),
        reserved_output_tokens=sum(len(r.questions) * 64 for r in fine_plan.requests)
        + fine_plan.reserved_output_tokens
        + sum(len(r.questions) * 64 for r in final_requests)
        + sum(len(r.questions) * 64 for r in contact_requests),
    )


def _project_ranges(
    ranges: tuple[SourceRange, ...], mapping: tuple[SourceMapEntry, ...]
) -> tuple[SourceRange, ...]:
    """Original ranges to coordinates in the retained text."""
    projected = []
    for entry in mapping:
        if entry.source is None:
            continue
        for source in ranges:
            start, end = max(source.start, entry.source.start), min(source.end, entry.source.end)
            if start < end:
                offset = entry.output.start - entry.source.start
                projected.append(SourceRange(start + offset, end + offset))
    return tuple(projected)


def _original_ranges(
    source: SourceRange, mapping: tuple[SourceMapEntry, ...]
) -> tuple[SourceRange, ...]:
    result = []
    for entry in mapping:
        start, end = max(source.start, entry.output.start), min(source.end, entry.output.end)
        if start < end and entry.source is not None:
            offset = entry.source.start - entry.output.start
            result.append(SourceRange(start + offset, end + offset))
    return tuple(result)


def compose_maps(
    outer: tuple[SourceMapEntry, ...], inner: tuple[SourceMapEntry, ...]
) -> tuple[SourceMapEntry, ...]:
    """Compose final→retained and retained→original maps without losing gaps."""
    result = []
    for final in outer:
        if final.source is None:
            result.append(final)
            continue
        for retained in inner:
            start = max(final.source.start, retained.output.start)
            end = min(final.source.end, retained.output.end)
            if start >= end:
                continue
            target = SourceRange(
                final.output.start + start - final.source.start,
                final.output.start + end - final.source.start,
            )
            original = (
                SourceRange(
                    retained.source.start + start - retained.output.start,
                    retained.source.start + end - retained.output.start,
                )
                if retained.source is not None
                else None
            )
            result.append(SourceMapEntry(target, original))
    return tuple(result)


def staged_program(
    text: str,
    plan: Plan,
    provider: ProviderInfo,
    policy: PruningPolicy,
    goal: str | None,
) -> Generator[DecisionRequest, Mapping[str, float], WordOutcome]:
    scores: dict[str, float] = {}
    for request in plan.requests:
        scores.update((yield request))
    passages = role_units(text, plan.protected_ranges)
    first_policy = initial_role_policy(policy)
    names, options, instructions = role_recipe(first_policy)
    rows = [role_row(unit, scores, first_policy) for unit in passages]
    initial_scores = sum(len(request.questions) for request in plan.requests)
    contact_scores = 0
    role_stages = [
        {
            "name": "joint"
            if policy.shared_scoring
            else "contacts"
            if first_policy.remove_contact_details
            else "boilerplate",
            "count": sum(unit.eligible for unit in passages),
            "scores": initial_scores,
            "role_names": names,
            "role_options": options,
            "role_question": instructions,
        }
    ]
    if policy.remove_boilerplate and policy.remove_contact_details and not policy.shared_scoring:
        # Run contact-only decisions on survivors. Never ask a contact decision
        # to reconsider an accepted boilerplate removal or protected review text.
        contact_policy = replace(policy, remove_boilerplate=False)
        retained = tuple(
            unit
            for unit, row in zip(passages, rows, strict=True)
            if unit.eligible and row["word_editing"] == "eligible"
        )
        requests, _ = edit_requests(
            text,
            role_entries(text, retained),
            provider,
            contact_policy,
            goal,
            question_factory=role_questions,
        )
        contact_answers: dict[str, float] = {}
        for request in requests:
            contact_answers.update((yield request))
            contact_scores += len(request.questions)
        contact_rows = {
            unit.id: role_row(unit, contact_answers, contact_policy) for unit in retained
        }
        rows = [
            {**contact_rows[row["id"]], "boilerplate_evaluation": row}
            if row["id"] in contact_rows
            else row
            for row in rows
        ]
        contact_names, contact_options, contact_instructions = role_recipe(contact_policy)
        role_stages.append(
            {
                "name": "contacts",
                "count": len(retained),
                "scores": contact_scores,
                "role_names": contact_names,
                "role_options": contact_options,
                "role_question": contact_instructions,
            }
        )
    removed = [
        passage_removal(text, unit.source, plan.protected_ranges)
        for unit, row in zip(passages, rows, strict=True)
        if row["removed"]
    ]
    exact = [
        unit.source
        for unit, row in zip(passages, rows, strict=True)
        if row["word_editing"] == "protected_review_material"
    ]
    review_probability = (
        scores.get("document_review.context_required") if policy.shared_scoring else None
    )
    review_protected = review_probability is not None and review_probability >= 0.5
    if review_protected:
        # A wording-review task needs its source. This conservative guard uses
        # an additional slot in the existing joint batch, never another pass.
        removed = []
        exact = [SourceRange(0, len(text))]
        rows = [{**row, "removed": False, "word_editing": "protected_review_task"} for row in rows]
    baseline, baseline_map = render_deletions(text, tuple(removed), plan.protected_ranges)
    protected = _project_ranges((*plan.protected_ranges, *exact), baseline_map)
    fine_policy = replace(
        policy,
        remove_boilerplate=False,
        remove_contact_details=False,
        shared_scoring=False,
        delete_threshold=policy.word_delete_threshold,
        retain_threshold=policy.word_retain_threshold,
    )
    if policy.profile == "word-v1":
        fine_plan = make_word_plan(baseline, provider, fine_policy, goal, protected, fine_only=True)
        if fine_plan.skip_reason not in (None, "empty_input", "no_candidates"):
            raise ProviderError(f"word_stage_{fine_plan.skip_reason}", billing_unknown=False)
        fine_decisions, (output, fine_map), fine_audit = yield from word_program(
            baseline, fine_plan, provider, fine_policy, goal, fine_only=True
        )
    else:
        fine_decisions = ()
        output, fine_map = baseline, identity_map(baseline)
        fine_audit = {
            "candidate_count": 0,
            "candidates": [],
            "approved_edits": [],
            "checks": [],
            "scored_questions": 0,
            "validation_limit_reached": False,
        }
    mapping = compose_maps(fine_map, baseline_map)
    final_check: dict[str, Any] | None = None
    final_score_count = 0
    if output and output != text:
        requests, _ = material_requests(text, output, provider, policy, goal)
        answers: dict[str, float] = {}
        for request in requests:
            answers.update((yield request))
            final_score_count += len(request.questions)
        probabilities = {name: answers[f"material_check.{name}"] for name in MATERIAL_NAMES}
        if not math.isclose(sum(probabilities.values()), 1, abs_tol=1e-5):
            raise ResponseError("Material-check probabilities must form one distribution.")
        passed = max(probabilities["not_requested"], probabilities["preserved"]) > 0.5
        final_check = {"passed": passed, "probabilities": probabilities}
        if not passed:
            output, mapping = text, identity_map(text)
    validate_mapping(text, output, mapping, plan.protected_ranges)
    fine_by_original = {}
    for decision in fine_decisions:
        original = _original_ranges(decision.source, baseline_map)
        if len(original) == 1:
            fine_by_original[original[0]] = decision
    kept_sources = [entry.source for entry in mapping if entry.source is not None]
    decisions = []
    for unit in plan.units:
        fine = fine_by_original.get(unit.source)
        keep = any(
            unit.source.start < source.end and source.start < unit.source.end
            for source in kept_sources
        )
        reason = (
            fine.reason
            if fine is not None
            else (
                "model_keep_or_uncertain"
                if keep
                else "shared_policy_passage_removed"
                if policy.shared_scoring
                else "ancillary_passage_removed"
            )
        )
        if (
            fine is None
            and not keep
            and any(
                row["removed"]
                and row["role"] == CONTACT_ROLE_NAME
                and row["start"] < unit.source.end
                and unit.source.start < row["end"]
                for row in rows
            )
        ):
            reason = "redundant_contact_passage_removed"
        if final_check and not final_check["passed"]:
            reason = "material_check_rejected"
        decision_scores = fine.probabilities if fine else ()
        if policy.profile == "model-v1":
            row = next(row for row in rows if row["id"] == unit.id)
            passage_scores = row["probabilities"]
            if passage_scores:
                decision_scores = (
                    ("filler", row["removal_probability"]),
                    (
                        "information",
                        passage_scores.get("substantive", passage_scores.get("retain", 0)),
                    ),
                    (
                        "context_required",
                        passage_scores.get("under_discussion", passage_scores.get("verbatim", 0)),
                    ),
                )
        decisions.append(SpanDecision(unit.id, unit.source, keep, reason, decision_scores))
    candidates = []
    approved: list[dict[str, int]] = []
    for row in fine_audit["candidates"]:
        original = _original_ranges(SourceRange(row["start"], row["end"]), baseline_map)
        if not original:
            continue
        candidates.append(
            {
                **row,
                "start": original[0].start,
                "end": original[-1].end,
                "source_ranges": [{"start": r.start, "end": r.end} for r in original],
            }
        )
    for row in fine_audit["approved_edits"]:
        approved.extend(
            {"start": r.start, "end": r.end}
            for r in _original_ranges(SourceRange(row["start"], row["end"]), baseline_map)
        )
    scope = [{"start": r.start, "end": r.end} for r in removed]
    role_scores = initial_scores + contact_scores
    audit = {
        **fine_audit,
        "strategy": "shared-retention-v2"
        if policy.shared_scoring
        else "sentence-then-words-v2"
        if policy.profile == "word-v1"
        else "sentence-roles-v1",
        "prompt_version": policy.prompt_version,
        "word_count": len(plan.units),
        "role_passages": rows,
        "role_question": instructions,
        "role_names": names,
        "role_options": options,
        "removable_roles": removable_roles(policy),
        "removal_rule": "joint_action"
        if policy.shared_scoring
        else "independent_policy_passes"
        if policy.shared_scoring or (policy.remove_boilerplate and policy.remove_contact_details)
        else "single_role_winner",
        "role_stages": role_stages,
        "review_task_check": {
            "probability": review_probability,
            "protected_document": review_protected,
        }
        if policy.shared_scoring
        else None,
        "role_threshold": policy.delete_threshold,
        "word_thresholds": {
            "delete": policy.word_delete_threshold,
            "retain": policy.word_retain_threshold,
        },
        "final_material_check": final_check,
        "scope_removals": scope,
        "approved_edits": scope + approved,
        "candidates": candidates,
        "model_context_protection": [{"start": r.start, "end": r.end} for r in exact],
        "scored_questions": role_scores + fine_audit["scored_questions"] + final_score_count,
        "stages": {
            "passages": {"count": len(passages), "scores": role_scores},
            "words": {
                "input_chars": len(baseline),
                "candidate_count": fine_audit["candidate_count"],
                "scores": fine_audit["scored_questions"],
            },
        },
    }
    if final_check and not final_check["passed"]:
        audit.update(
            scope_removals=[],
            approved_edits=[],
            role_passages=[{**row, "removed": False} for row in rows],
            candidates=[{**row, "applied": False} for row in candidates],
        )
    return tuple(decisions), (output, mapping), audit
