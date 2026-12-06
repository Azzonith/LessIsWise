"""Skipped checks cannot authorize deletion; proposed removals keep both vetoes."""

import asyncio
from dataclasses import replace

import pytest
from test_boilerplate_scope import ScopedProvider

from lessiswise import AsyncPruner, ExecutionLimits, Pruner, PruningPolicy, SourceRange
from lessiswise import staged_pruning as staged


class RecordingProvider(ScopedProvider):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.capabilities = replace(self.capabilities, supports_shared_scoring=True)
        self.asked = []

    def evaluate(self, request, **kwargs):
        self.asked.append(request.questions)
        return super().evaluate(request, **kwargs)


def test_regular_cleanup_keeps_mixed_sentences_and_needs_only_one_pass():
    condition = "If this email reached you in error"
    instruction = condition + ", destroy all copies and inform its sender."
    boilerplate = "This is a routine notice."
    text = f"{boilerplate}\n{instruction}"
    provider = RecordingProvider([boilerplate, condition])
    policy = PruningPolicy.cleanup(passage_strategy="single-pass", remove_boilerplate=True)
    with Pruner(provider, policy=policy, limits=ExecutionLimits(max_provider_requests=1)) as pruner:
        plan = pruner.plan(text)
        result = pruner.prune(text)

    assert plan.reserved_requests == plan.reserved_input_tokens == plan.reserved_output_tokens == 0
    assert result.text == instruction and len(provider.asked) == 1
    assert [decision.reason for decision in result.decisions if decision.keep] == [
        "partial_sentence_requires_verification",
        "model_keep_or_uncertain",
    ]
    assert result.source_map[0].source == SourceRange(len(boilerplate) + 1, len(text))
    assert result.provenance["passage_pruning"]["final_material_check"] is None


def test_regular_cleanup_can_remove_a_complete_sentence_with_multiple_clauses():
    first = "This is a routine notice"
    second = "thank you for your time"
    text = f"{first}, {second}.\nKeep this case."
    provider = RecordingProvider([first, second])
    result = Pruner(
        provider,
        policy=PruningPolicy.cleanup(passage_strategy="single-pass", remove_boilerplate=True),
    ).prune(text)
    assert result.text == "Keep this case." and len(provider.asked) == 1


def test_regular_cleanup_still_honors_document_review():
    text = "Please review the wording of this notice."
    provider = RecordingProvider([text], meta_review=True)
    result = Pruner(
        provider,
        policy=PruningPolicy.cleanup(passage_strategy="single-pass", remove_boilerplate=True),
    ).prune(text)
    assert result.text == text and len(provider.asked) == 1
    assert result.provenance["passage_pruning"]["review_task_check"]["protected_document"]


def test_only_possible_removals_receive_both_preservation_checks():
    text = "Keep this case.\nGeneric notice.\nRetain this ID."
    provider = RecordingProvider(["Generic notice."])
    result = Pruner(
        provider,
        policy=PruningPolicy.model_driven(shared_scoring=True, remove_boilerplate=True),
    ).prune(text)
    assert result.text == "Keep this case.\nRetain this ID."
    assert all(not q.name.endswith((".information", ".author_intent")) for q in provider.asked[0])
    guard_names = {
        q.name
        for batch in provider.asked
        for q in batch
        if q.name.endswith((".information", ".author_intent"))
    }
    assert guard_names == {"r00002.information", "r00002.author_intent"}
    rows = result.provenance["passage_pruning"]["role_passages"]
    assert rows[0]["information_probability"] is None
    assert rows[0]["author_intent_probability"] is None
    assert rows[1]["preservation_checks"] == "checked" and rows[1]["removed"]
    assert "information" not in dict(result.decisions[0].probabilities)


def test_guard_batch_budget_only_changes_preservation_requests_and_their_reservation():
    class SizedProvider(RecordingProvider):
        def estimate_request_tokens(self, request):
            return 100 + 40 * len(request.questions)

    text = "Keep the backup ID.\nGeneric notice.\nRoutine footer."
    policy = PruningPolicy.model_driven(shared_scoring=True, remove_boilerplate=True)

    def run(limit):
        provider = SizedProvider(["Generic notice.", "Routine footer."])
        provider.capabilities = replace(
            provider.capabilities, preferred_passage_guard_batch_tokens=limit
        )
        with Pruner(provider, policy=policy) as pruner:
            plan = pruner.plan(text)
            result = pruner.prune(text)
        return plan, result, provider.asked

    plain_plan, plain, plain_batches = run(None)
    capped_plan, capped, capped_batches = run(180)
    assert plain_plan.requests == capped_plan.requests
    assert capped_plan.reserved_requests > plain_plan.reserved_requests
    assert len(capped_batches) > len(plain_batches)
    assert capped_batches[0] == plain_batches[0]
    assert capped_batches[-1] == plain_batches[-1]
    assert [q for batch in capped_batches[1:-1] for q in batch] == list(plain_batches[1])
    assert capped.text == plain.text == "Keep the backup ID.\n"
    assert capped.source_map == plain.source_map


@pytest.mark.parametrize("review,cleanup", [(True, True), (False, False)])
def test_document_review_or_disabled_cleanup_needs_no_guards(review, cleanup):
    text = "Generic notice."
    provider = RecordingProvider([text], meta_review=review)
    result = Pruner(
        provider,
        policy=PruningPolicy.model_driven(shared_scoring=True, remove_boilerplate=cleanup),
    ).prune(text)
    assert result.text == text and len(provider.asked) == 1
    assert result.provenance["passage_pruning"]["role_stages"][0]["preservation_scores"] == 0


def test_missing_guard_scores_cannot_remove_a_high_removal_role():
    unit = staged.role_units("Generic notice.", ())[0]
    policy = PruningPolicy.model_driven(shared_scoring=True, remove_boilerplate=True)
    row = staged.role_row(
        unit,
        {f"{unit.id}.keep": 0.01, f"{unit.id}.remove": 0.98, f"{unit.id}.redundant_contact": 0.01},
        policy,
    )
    assert not row["removed"] and row["preservation_checks"] == "not_scored"


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("contacts", [False, True])
def test_conditional_and_full_schedules_have_identical_outputs_and_maps(
    monkeypatch, asynchronous, contacts
):
    text = "🙂 Keep this case.\r\nGeneric notice.\r\nID: AB-42"
    expected = "🙂 Keep this case.\r\nID: AB-42"
    policy = PruningPolicy.model_driven(
        shared_scoring=True, remove_boilerplate=True, remove_contact_details=contacts
    )
    protected = (SourceRange(text.index("AB-42"), len(text)),)

    def run():
        provider = RecordingProvider(["Generic notice."], [expected])
        limits = ExecutionLimits(max_provider_requests=128)
        if asynchronous:

            async def exercise():
                async with AsyncPruner(provider, policy=policy, limits=limits) as cleaner:
                    return await cleaner.prune(text, protected_ranges=protected)

            return asyncio.run(exercise())
        with Pruner(provider, policy=policy, limits=limits) as cleaner:
            return cleaner.prune(text, protected_ranges=protected)

    conditional = run()
    monkeypatch.setattr(staged, "classification_questions", staged.role_questions)
    reference = run()
    assert conditional.text == reference.text == expected
    assert conditional.source_map == reference.source_map
    assert (
        conditional.provenance["passage_pruning"]["scope_removals"]
        == reference.provenance["passage_pruning"]["scope_removals"]
    )
