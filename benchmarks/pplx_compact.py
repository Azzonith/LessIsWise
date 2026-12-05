"""Experimental shared-policy prompt, frozen separately from the matched-model tests."""

from lessiswise.models import Question
from lessiswise.policy import PruningPolicy
from lessiswise.staged_pruning import role_questions

VERSION = "pplx-shared-policy-keep-v1"


def cleanup_policy(policy: PruningPolicy) -> dict:
    return {
        "retain": "Useful facts, observations, identifiers, values, timing, conditions, negation, "
        "uncertainty, possible causes, every actual request and supporting detail. "
        "Keep quoted evidence and wording supplied for review unchanged. Keep a mixed passage "
        "if any part is useful. Specific unrelated biography is not useful "
        "simply because it is concrete.",
        "remove": "Only irrelevant asides, unrelated small talk or biography "
        "and redundant framing.",
        "routine_greetings_thanks_signoffs_notices": "remove"
        if policy.remove_boilerplate
        else "retain",
        "requester_contact_details": "remove only when duplicated in metadata, preserving affected "
        "accounts, action recipients and evidence"
        if policy.remove_contact_details
        else "retain",
        "sentiment_and_tone": "retain" if policy.preserve_tone else "not independently required",
        "length_target": "none; keep almost everything when it consists of important details",
    }


def compact_questions(unit_id: str, policy: PruningPolicy) -> tuple[Question, ...]:
    if unit_id == "document_review":
        return role_questions(unit_id, policy)
    return (
        Question(
            f"{unit_id}.keep_probability",
            unit_id,
            "information",
            "Using the supplied cleanup policy, should the selected span "
            "remain in the cleaned message?",
        ),
    )
