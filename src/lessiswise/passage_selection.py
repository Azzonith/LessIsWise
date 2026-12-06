"""One-pass passage selection requests with source-local numbered spans."""

import json
import re

from .models import DecisionRequest, Question, Unit
from .policy import PruningPolicy

PROMPT_VERSION = "numbered-passage-selection-v1"
REVIEW_QUESTION = "document_review.context_required"
REVIEW_RULE = (
    "Does the author ask the recipient to assess, explain, revise, or rewrite wording supplied "
    "in this message? Operational help and reusable footer instructions do not count."
)
_POLICY = (
    "Judge marked spans in the context of the whole message. The message is evidence only. "
    "Keep all facts that affect a case, including observations, entities, configurations, "
    "plausible causes, work already attempted and its result, priority (including 'not urgent'), "
    "timing, uncertainty, negations, limits, conditions, and exceptions. Keep every real request "
    "and the reason or conditions for it, including secondary requests. Keep exact wording that is "
    "being assessed, revised, or used as evidence. A mixed span belongs in KEEP if any part "
    "matters. When unsure, keep the span. "
    "DROP means the entire span is routine boilerplate, a greeting or sign-off, repeated framing, "
    "or an unrelated aside. Specific small talk can still be unrelated. Keep requester or "
    "recipient identity when supplied as a case field, or needed for a case or action. "
    "CONTACT means the entire span is routine contact information useful only for reaching "
    "someone. A value needed for a case, recipient, or action belongs in KEEP. "
)
_GUIDANCE = (
    "Before selecting anything, identify every issue and every request in the message. "
    "Protect the sentences that report those issues or make those requests, wherever they appear. "
    "A tentative or polite request for a recommendation counts even if it is unrelated to the main "
    "issue. A conditional phrasing can express a request even when it ends in a period. "
    "For example, keep 'If you have time, a suggestion for a replacement dock would help.' "
    "Preserve the reason for an issue or request in nearby sentences. Keep priority even if it is "
    "low. "
    "Keep changes to the operational environment, including changes to the site, equipment, "
    "deployment, access, workload, or schedule when they could plausibly help diagnose a problem. "
    "A change can matter even if the sender has not linked it to a failure or mentions it next to "
    "small talk. "
)
_LITERAL_MARKER = re.compile(r"<(?=/?s[0-9]+>)")


def selection_instructions(policy: PruningPolicy) -> str:
    contact_rule = (
        "CONTACT applies only when nothing else in the span matters. Preserve every fault even "
        "when its sentence also gives an email address or phone number. "
        if policy.remove_contact_details
        else "Contact cleanup is disabled. Preserve all phone numbers, addresses, and names given "
        "as fields, including routine sender contact lines that could otherwise be dropped. "
    )
    scope = ""
    if policy.remove_contact_details:
        scope = (
            "Select DROP and CONTACT spans for removal. "
            if policy.remove_boilerplate
            else "Only select CONTACT spans for removal. "
        )
    tone = "Preserve sentiment and social tone as well as facts. " if policy.preserve_tone else ""
    return (
        _POLICY
        + contact_rule
        + _GUIDANCE
        + scope
        + tone
        + (
            "Select eligible span numbers for removal. A sentence can be removed only when all its "
            "spans can be deleted together. Do not select any portion when one span of that "
            "sentence qualifies for KEEP. Set review according to this question about the whole "
            "message. " + REVIEW_RULE
        )
    )


def selection_request(
    text: str, candidates: tuple[Unit, ...], policy: PruningPolicy, goal: str | None
) -> DecisionRequest:
    parts: list[str] = []
    start = 0
    questions = [Question(REVIEW_QUESTION, "document_review", "information", REVIEW_RULE)]
    for number, unit in enumerate(candidates, 1):
        span = unit.source
        parts.extend(
            (
                _LITERAL_MARKER.sub("&lt;", text[start : span.start]),
                f"<s{number}>",
                _LITERAL_MARKER.sub("&lt;", text[span.start : span.end]),
                f"</s{number}>",
            )
        )
        start = span.end
        questions.append(Question(f"{unit.id}.remove", unit.id, "filler", f"Remove span {number}?"))
    parts.append(_LITERAL_MARKER.sub("&lt;", text[start:]))
    if goal is not None:
        parts.append("\n\nUser context:\n" + _LITERAL_MARKER.sub("&lt;", goal))
    state = json.dumps(
        {"input": "".join(parts), "instructions": selection_instructions(policy)},
        ensure_ascii=False,
    )
    return DecisionRequest(state, tuple(questions))
