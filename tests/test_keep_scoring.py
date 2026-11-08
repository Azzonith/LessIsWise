"""Fast passage contracts: frozen prompts, conditional veto, budgets and word handoff."""

import asyncio
import json
from dataclasses import replace

import pytest
from test_boilerplate_scope import ScopedProvider

from benchmarks.keep_loss import keep_loss_questions
from benchmarks.keep_probability import keep_questions
from lesswise import (
    AsyncPruner,
    ConfigurationError,
    ExecutionLimits,
    Pruner,
    PruningPolicy,
    SourceRange,
)
from lesswise.keep_scoring import keep_confirmation_questions, keep_score_questions
from lesswise.passage_spans import partition_passages
from lesswise.rendering import validate_mapping
from lesswise.staged_pruning import role_units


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
@pytest.mark.parametrize("contacts", [False, True])
@pytest.mark.parametrize("tone", [False, True])
def test_fast_prompts_match_the_validated_trial(boilerplate, contacts, tone):
    policy = PruningPolicy.model_driven(
        shared_scoring=True,
        passage_strategy="keep-veto",
        remove_boilerplate=boilerplate,
        remove_contact_details=contacts,
        preserve_tone=tone,
    )
    primary = keep_score_questions("r1", policy)[0]
    reference = keep_loss_questions("r1", policy)[0]
    assert primary == reference
    confirmation = keep_confirmation_questions("r1", policy)[0]
    assert confirmation.instructions == keep_questions("r1", policy)[0].instructions
    assert not confirmation.options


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
    assert audit["passage_execution"] == "loss-then-keep-veto-v1"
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


def test_referential_clauses_stay_with_their_antecedent_and_consequence():
    text = (
        "My colleague brought a lamp into the study, and I helped her install it, "
        "so the room was unavailable that afternoon."
    )
    passages = partition_passages(text, role_units(text, ()), preserve_references=True)
    assert len(passages) == 1 and passages[0].source == SourceRange(0, len(text))


def test_reference_grouping_does_not_merge_an_independent_aside():
    text = "We relocated the test bench into another room, and honestly, the artwork looks lovely."
    passages = partition_passages(text, role_units(text, ()), preserve_references=True)
    assert len(passages) == 2
    assert (
        text[passages[0].source.start : passages[0].source.end]
        == "We relocated the test bench into another room"
    )
