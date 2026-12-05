"""Fast passage contracts: frozen prompts, conditional veto, budgets and word handoff."""

import asyncio
import json
from dataclasses import replace

import pytest
from test_boilerplate_scope import ScopedProvider

from lessiswise import (
    AsyncPruner,
    ConfigurationError,
    ExecutionLimits,
    Pruner,
    PruningPolicy,
    SourceRange,
)
from lessiswise.keep_scoring import keep_confirmation_questions, keep_score_questions
from lessiswise.passage_spans import partition_passages
from lessiswise.rendering import validate_mapping
from lessiswise.staged_pruning import role_units


class KeepProvider(ScopedProvider):
    def __init__(self, *args, vetoes=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.capabilities = replace(self.capabilities, supports_shared_scoring=True)
        self.vetoes = vetoes or {}
        self.questions = []

    def evaluate(self, request, **kwargs):
        result = super().evaluate(request, **kwargs)
        self.questions.extend(request.questions)
        answers = dict(result.answers)
        entries = {e["id"]: e for e in json.loads(request.state)["edits"]}
        for q in request.questions:
            selected = entries[q.unit_id]["selected"].strip()
            if q.name.endswith(".keep_probability"):
                answers[q.name] = 0.01 if selected in self.boilerplate else 0.99
            if q.name.endswith(".keep_confirmation"):
                answers[q.name] = self.vetoes.get(selected, 0.01)
        return replace(result, answers=answers)


@pytest.mark.parametrize("boilerplate", [False, True])
@pytest.mark.parametrize("tone", [False, True])
def test_fast_prompts_keep_contacts_with_contact_cleanup_off(boilerplate, tone):
    policy = PruningPolicy.model_driven(
        shared_scoring=True,
        passage_strategy="keep-veto",
        remove_boilerplate=boilerplate,
        preserve_tone=tone,
    )
    primary = keep_score_questions("r1", policy)[0]
    assert "Contact details must also remain" in primary.options[0]
    confirmation = keep_confirmation_questions("r1", policy)[0]
    assert "Retain contact details" in confirmation.instructions
    assert ("social tone" in confirmation.instructions) is tone
    assert ("may be removed" in confirmation.instructions) is boilerplate
    assert not confirmation.options


def test_keep_confirmation_directly_allows_routine_contact_removal():
    policy = PruningPolicy.model_driven(
        shared_scoring=True, passage_strategy="keep-veto", remove_contact_details=True
    )
    [confirmation] = keep_confirmation_questions("r1", policy)
    assert "Remove routine contact details" in confirmation.instructions
    assert "action recipients" in confirmation.instructions
    assert "metadata" not in confirmation.instructions
    assert "elsewhere" not in confirmation.instructions


@pytest.mark.parametrize("veto,removed", [(0.49, True), (0.5, False), (0.99, False)])
def test_possible_deletions_need_a_completed_keep_check_below_majority(veto, removed):
    original = "Keep this case.\nGeneric notice."
    provider = KeepProvider(["Generic notice."], vetoes={"Generic notice.": veto})
    policy = PruningPolicy.model_driven(
        shared_scoring=True, passage_strategy="keep-veto", remove_boilerplate=True
    )
    result = Pruner(provider, policy=policy).prune(original)
    assert result.text == ("Keep this case.\n" if removed else original)
    assert [q.name for q in provider.questions if q.name.endswith(".keep_confirmation")] == [
        "r00002.keep_confirmation"
    ]
    audit = result.provenance["word_pruning"]
    assert audit["role_passages"][0]["keep_confirmation"] is None
    assert audit["passage_execution"] == "loss-then-keep-veto-v2"
    validate_mapping(original, result.text, result.source_map)


@pytest.mark.parametrize("asynchronous", [False, True])
def test_fast_word_mode_plans_on_retained_text_and_preserves_original_coordinates(asynchronous):
    original = "🙂 Keep this case.\r\nGeneric notice.\r\nID: AB-42"
    expected = "🙂 Keep case.\r\nID: AB-42"
    protected = (SourceRange(original.index("AB-42"), len(original)),)
    provider = KeepProvider(["Generic notice."], [expected])
    policy = PruningPolicy.word_pruning(
        shared_scoring=True, passage_strategy="keep-veto", remove_boilerplate=True
    )

    async def exercise():
        async with AsyncPruner(provider, policy=policy) as cleaner:
            return await cleaner.prune(original, protected_ranges=protected)

    if asynchronous:
        result = asyncio.run(exercise())
    else:
        result = Pruner(provider, policy=policy).prune(original, protected_ranges=protected)
    assert result.text == expected
    fine_calls = [c for c in provider.calls if c["edits"][0]["id"].startswith(("e", "review"))]
    assert fine_calls and all("Generic notice." not in c["original"] for c in fine_calls)
    validate_mapping(original, result.text, result.source_map, protected)


def test_fast_strategy_requires_native_shared_capabilities_and_reserves_its_guards():
    with pytest.raises(ConfigurationError, match="shared scoring"):
        PruningPolicy.model_driven(passage_strategy="keep-veto")
    provider = KeepProvider(["Generic notice."])
    policy = PruningPolicy.model_driven(
        shared_scoring=True, passage_strategy="keep-veto", remove_boilerplate=True
    )
    result = Pruner(provider, policy=policy, limits=ExecutionLimits(max_provider_requests=1)).prune(
        "Keep this case.\nGeneric notice."
    )
    assert result.status == "skipped" and result.reason == "request_budget"
    assert not provider.calls


def test_guarded_batch_preference_does_not_split_keep_veto_checks():
    class SizedKeepProvider(KeepProvider):
        def estimate_request_tokens(self, request):
            return 100 + 40 * len(request.questions)

    original = "Keep the backup ID.\nGeneric notice.\nRoutine footer."
    policy = PruningPolicy.model_driven(
        shared_scoring=True, passage_strategy="keep-veto", remove_boilerplate=True
    )

    def run(limit):
        provider = SizedKeepProvider(["Generic notice.", "Routine footer."])
        provider.capabilities = replace(
            provider.capabilities, preferred_passage_guard_batch_tokens=limit
        )
        with Pruner(provider, policy=policy) as pruner:
            plan = pruner.plan(original)
            result = pruner.prune(original)
        return plan, result, provider

    plain_plan, plain, plain_provider = run(None)
    capped_plan, capped, capped_provider = run(140)
    confirmations = [q for q in plain_provider.questions if q.name.endswith(".keep_confirmation")]
    assert len(confirmations) == 2
    assert capped_plan.requests == plain_plan.requests
    assert capped_plan.reserved_requests == plain_plan.reserved_requests
    assert capped_provider.calls == plain_provider.calls
    assert capped.text == plain.text == "Keep the backup ID.\n"
    assert capped.source_map == plain.source_map


def test_model_can_veto_a_deletion_that_leaves_an_unresolved_reference():
    text = (
        "My colleague brought a lamp into the study, and I helped her install it, "
        "so the room was unavailable that afternoon."
    )
    antecedent = "My colleague brought a lamp into the study"
    provider = KeepProvider([antecedent], vetoes={antecedent: 0.99})
    policy = PruningPolicy.model_driven(
        shared_scoring=True, passage_strategy="keep-veto", remove_boilerplate=True
    )
    result = Pruner(provider, policy=policy).prune(text)
    assert result.text == text
    [guard] = [q for q in provider.questions if q.name.endswith(".keep_confirmation")]
    assert "unclear reference" in guard.instructions
    edit = next(e for e in provider.calls[-1]["edits"] if e["id"] == guard.unit_id)
    assert edit["parent_passage"] == text
    assert (
        edit["parent_after"]
        == "and I helped her install it, so the room was unavailable that afternoon."
    )


def test_punctuation_grouping_does_not_merge_an_independent_aside():
    text = "We relocated the test bench into another room, and honestly, the artwork looks lovely."
    passages = partition_passages(text, role_units(text, ()))
    assert len(passages) == 2
    assert (
        text[passages[0].source.start : passages[0].source.end]
        == "We relocated the test bench into another room"
    )


def test_faster_mode_can_remove_a_whole_sentence_with_internally_dependent_clauses():
    notice = "If you received this message by mistake, please delete it and notify its sender."
    text = "Keep this case.\n" + notice
    provider = KeepProvider([notice])
    policy = PruningPolicy.model_driven(
        shared_scoring=True, passage_strategy="keep-veto", remove_boilerplate=True
    )
    result = Pruner(provider, policy=policy).prune(text)
    assert result.text == "Keep this case.\n"
    assert len(provider.calls) == 3
    [_, first, second] = result.provenance["word_pruning"]["role_passages"]
    assert first["evaluation_unit_id"] == second["evaluation_unit_id"] == "r00002w"
    guard = next(q for q in provider.questions if q.name == "r00002w.keep_confirmation")
    assert "Inspect every component" in guard.instructions
    validate_mapping(text, result.text, result.source_map)


def test_faster_mode_prefers_the_confirmed_partial_edit_to_whole_sentence_removal():
    observation = "We relocated the test bench to a different room"
    aside = "and frankly the new mural looks wonderful"
    text = f"{observation}, {aside}."
    provider = KeepProvider([text, aside])
    policy = PruningPolicy.model_driven(
        shared_scoring=True, passage_strategy="keep-veto", remove_boilerplate=True
    )
    result = Pruner(provider, policy=policy).prune(text)
    assert result.text == observation + "."
    assert any(q.name == "r00001w.keep_confirmation" for q in provider.questions)
    validate_mapping(text, result.text, result.source_map)
