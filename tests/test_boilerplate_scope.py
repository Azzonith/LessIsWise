"""Scope/role mechanics with explicit fake labels, not semantic accuracy tests."""

import json
from dataclasses import replace

from test_word_pruning import EditProvider

from lesswise import Pruner, PruningPolicy, SourceRange
from lesswise.models import DecisionResponse, ProviderUsage, Unit
from lesswise.rendering import validate_mapping


class ScopedProvider(EditProvider):
    def __init__(
        self, boilerplate=(), fine_after=(), *, meta_review=False, review_passages=(), contacts=()
    ):
        super().__init__(fine_after)
        self.boilerplate = set(boilerplate)
        self.meta_review = meta_review
        self.review_passages = set(review_passages)
        self.contacts = set(contacts)
        self.capabilities = replace(self.capabilities, supports_choice_readout=True)

    def evaluate(self, request, **kwargs):
        state = json.loads(request.state)
        self.calls.append(state)
        entries = {e["id"]: e for e in state["edits"]}
        answers = {}
        for q in request.questions:
            entry = entries[q.unit_id]
            if (
                q.unit_id.startswith("r")
                and not q.unit_id.startswith("review")
                and (
                    q.name.endswith((".keep", ".remove", ".author_intent"))
                    or q.name.endswith(".redundant_contact")
                    and len(q.options or ()) == 3
                    or q.name.endswith(".information")
                    and q.unit_id.startswith("r")
                )
            ):
                selected = entry["selected"].strip()
                removable = selected in self.boilerplate | self.contacts
                if q.name.endswith(".author_intent"):
                    answers[q.name] = 0.01
                elif q.name.endswith(".information"):
                    answers[q.name] = 0.01 if removable else 0.99
                else:
                    chosen = 2 if selected in self.contacts else 1 if removable else 0
                    answers[q.name] = 0.98 if q.option_index == chosen else 0.01
                continue
            if q.options:
                if q.unit_id.startswith(("e", "review")):
                    chosen = 0 if entry["after"] in self.allowed else 1
                    answers[q.name] = (
                        0.99 if q.option_index == chosen else 0.01 / (len(q.options) - 1)
                    )
                    continue
                role = (
                    3
                    if self.meta_review or entry["selected"].strip() in self.review_passages
                    else 4
                    if len(q.options) == 5 and entry["selected"].strip() in self.contacts
                    else 2
                    if entry["selected"].strip() in self.boilerplate
                    else 0
                )
                if q.unit_id == "material_check":
                    answers[q.name] = 0.98 if q.option_index == 0 else 0.01
                else:
                    answers[q.name] = (
                        1 - 0.01 * (len(q.options) - 1) if q.option_index == role else 0.01
                    )
                continue
            if q.name.endswith(".context_required"):
                reviewed = self.meta_review or entry["selected"].strip() in self.review_passages
                answers[q.name] = 0.9 if reviewed else 0.1
                continue
            safe = (
                entry["selected"].strip() in self.boilerplate
                if entry.get("assessment") == "passage_role"
                else entry["after"] in self.allowed
            )
            yes = safe if q.kind == "filler" else not safe
            answers[q.name] = 0.99 if yes else 0.01
        return DecisionResponse(answers, self.model, ProviderUsage(100, len(request.questions)))


def test_scope_can_remove_a_whole_instruction_bearing_notice():
    text = "Return this notice if it is not intended for you."
    provider = ScopedProvider([text])
    result = Pruner(provider, policy=PruningPolicy.word_pruning(remove_boilerplate=True)).prune(
        text
    )
    assert result.text == "" and result.status == "pruned"
    audit = result.provenance["word_pruning"]
    assert audit["scope_removals"] and not audit["checks"]
    assert all(not d.keep for d in result.decisions)
    assert result.provenance["policy"]["remove_boilerplate"] is True
    validate_mapping(text, result.text, result.source_map)


def test_strict_default_does_not_apply_role_classification():
    text = "Return this notice if it is not intended for you."
    provider = ScopedProvider([text])
    result = Pruner(provider, policy=PruningPolicy.word_pruning()).prune(text)
    assert result.text == text
    assert not result.provenance["word_pruning"]["scope_removals"]


def test_model_detected_text_review_retains_even_misclassified_boilerplate():
    text = "Review this reusable notice and its exact wording."
    provider = ScopedProvider([text], meta_review=True)
    result = Pruner(provider, policy=PruningPolicy.word_pruning(remove_boilerplate=True)).prune(
        text
    )
    assert result.text == text
    audit = result.provenance["word_pruning"]
    assert audit["model_context_protection"] and not audit["scope_removals"]


def test_word_reviews_compare_the_remaining_substantive_baseline():
    text = "Keep this case.\n\nGeneric notice."
    provider = ScopedProvider(
        ["Generic notice."],
        ["Keep case.\n\nGeneric notice.", "Keep case.\n\n"],
    )
    result = Pruner(provider, policy=PruningPolicy.word_pruning(remove_boilerplate=True)).prune(
        text
    )
    assert result.text == "Keep case.\n\n"
    reviews = [c for c in provider.calls if c["edits"][0]["id"].startswith("review")]
    assert reviews and all(c["original"] == "Keep this case.\n\n" for c in reviews)
    assert set(result.provenance["word_pruning"]["checks"][0]["loss_checks"]) == {
        "information",
        "subjects",
        "values",
        "constraints",
        "relations",
    }
    validate_mapping(text, result.text, result.source_map)


def test_explicit_protection_wins_over_boilerplate_role_classification():
    text = "Generic notice."
    provider = ScopedProvider([text])
    protected = SourceRange(0, len(text))
    result = Pruner(provider, policy=PruningPolicy.word_pruning(remove_boilerplate=True)).prune(
        text, protected_ranges=(protected,)
    )
    assert result.text == text and not provider.calls


def test_sentence_scope_requires_all_three_role_votes():
    policy = PruningPolicy.model_driven(remove_boilerplate=True)
    unit = Unit("p", SourceRange(0, 5), 0)
    scores = {"p.filler": 0.9, "p.information": 0.1, "p.context_required": 0.1}
    assert not policy.decide(unit, scores).keep
    assert policy.decide(unit, scores | {"p.context_required": 0.9}).keep
    assert policy.decide(unit, scores | {"p.information": 0.9}).keep
    assert len(policy.questions(unit)) == 3
    assert len(replace(policy, remove_boilerplate=False).questions(unit)) == 2


def test_review_protection_does_not_cover_an_unrelated_sentence_in_the_same_block():
    reviewed = 'Review draft: "Keep this wording."'
    footer = "Generic notice."
    text = reviewed + " " + footer
    provider = ScopedProvider([footer], review_passages=[text, reviewed])
    result = Pruner(provider, policy=PruningPolicy.word_pruning(remove_boilerplate=True)).prune(
        text
    )
    assert result.text == reviewed + " "
    audit = result.provenance["word_pruning"]
    assert len(audit["scope_removals"]) == 1
    assert all(p["end"] <= len(reviewed) for p in audit["model_context_protection"])
    validate_mapping(text, result.text, result.source_map)


def test_role_deletion_ties_are_retained_and_protected_from_fine_edits():
    class UncertainReview(ScopedProvider):
        def evaluate(self, request, **kwargs):
            response = super().evaluate(request, **kwargs)
            return replace(
                response,
                answers={
                    name: (0.8 if name.endswith(".ancillary") else 0.2 / 3)
                    if any(q.name == name and q.options for q in request.questions)
                    else value
                    for name, value in response.answers.items()
                },
            )

    text = "Keep this wording."
    provider = UncertainReview(fine_after=["Keep wording."])
    result = Pruner(
        provider,
        policy=PruningPolicy.word_pruning(
            remove_boilerplate=True, delete_threshold=0.8, retain_threshold=0.2
        ),
    ).prune(text)
    assert result.text == text
    assert result.provenance["word_pruning"]["model_context_protection"]


def test_multiline_fields_do_not_hide_a_separate_notice_from_passage_scoring():
    substantive = "Status OK.\r\nAccount: user@example.test\r\n"
    notice = "Reusable ancillary notice."
    text = substantive + notice
    result = Pruner(
        ScopedProvider([notice]), policy=PruningPolicy.word_pruning(remove_boilerplate=True)
    ).prune(text)
    assert result.text == substantive
    audit = result.provenance["word_pruning"]
    assert any(
        text[row["start"] : row["end"]] == notice and row["removed"]
        for row in audit["role_passages"]
    )
    validate_mapping(text, result.text, result.source_map)
