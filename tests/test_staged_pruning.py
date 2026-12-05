"""Stage ordering, budgeting, categorical consistency and coordinate contracts."""

import asyncio
from dataclasses import replace
from decimal import Decimal

import pytest
from test_boilerplate_scope import ScopedProvider
from test_word_pruning import EditProvider

from lessiswise import (
    AsyncPruner,
    ConfigurationError,
    ExecutionLimits,
    PriceSchedule,
    Pruner,
    PruningPolicy,
    SourceRange,
    TargetProfile,
)
from lessiswise.rendering import validate_mapping


def policy():
    return PruningPolicy.word_pruning(remove_boilerplate=True)


def test_plan_contains_only_roles_and_defers_the_retained_text_fine_stage():
    provider = ScopedProvider()
    plan = Pruner(provider, policy=policy()).plan("Keep this case. Generic notice.")
    assert plan.requests and all(q.options for r in plan.requests for q in r.questions)
    assert plan.reserved_requests and plan.reserved_input_tokens and plan.reserved_output_tokens
    assert plan.deferred_stages == ("words",) and plan.estimated_cost_usd is None
    assert not provider.calls


def test_role_distribution_readouts_are_not_split_at_batch_boundaries():
    provider = ScopedProvider()
    provider.capabilities = replace(provider.capabilities, max_questions=4)
    plan = Pruner(provider, policy=policy()).plan("First case. Second case. Third case.")
    assert len(plan.requests) == 3
    for request in plan.requests:
        assert len(request.questions) == 4
        assert len({q.unit_id for q in request.questions}) == 1
        assert {q.option_index for q in request.questions} == {0, 1, 2, 3}


def test_word_scoring_is_rebuilt_after_removal_and_maps_back_to_original():
    text = "🙂 Keep this case.\r\nGeneric notice.\r\nID: AB-42"
    expected = "🙂 Keep case.\r\nID: AB-42"
    provider = ScopedProvider(["Generic notice."], [expected])
    protected = SourceRange(text.index("AB-42"), len(text))
    result = Pruner(provider, policy=policy()).prune(text, protected_ranges=(protected,))
    assert result.text == expected
    role_calls = [
        c for c in provider.calls if c["edits"][0].get("assessment") == "passage_role_edit"
    ]
    fine_calls = [
        c
        for c in provider.calls
        if c not in role_calls and c["edits"][0].get("assessment") != "document_review"
    ]
    assert role_calls and fine_calls
    assert all("Generic notice." not in c["original"] for c in fine_calls)
    assert provider.calls.index(role_calls[-1]) < provider.calls.index(fine_calls[0])
    audit = result.provenance["word_pruning"]
    assert audit["stages"]["words"]["input_chars"] < len(text)
    assert all(not row["id"].startswith("p") for row in audit["candidates"])
    validate_mapping(text, result.text, result.source_map, (protected,))


def test_budget_rejects_before_roles_when_the_final_review_will_not_fit():
    provider = ScopedProvider(["Generic notice."])
    result = Pruner(
        provider, policy=policy(), limits=ExecutionLimits(max_provider_requests=1)
    ).prune("Keep this case. Generic notice.")
    assert result.status == "skipped" and result.reason == "request_budget"
    assert not provider.calls


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("asynchronous", [False, True])
def test_word_planning_and_scoring_only_receive_retained_passage_text(
    monkeypatch, shared, asynchronous
):
    from lessiswise import staged_pruning

    text = "🙂 Keep this case.\nGeneric notice."
    baseline, expected = "🙂 Keep this case.\n", "🙂 Keep case.\n"
    provider = ScopedProvider(["Generic notice."], [expected])
    provider.capabilities = replace(provider.capabilities, supports_shared_scoring=shared)
    planned_texts = []
    make_plan = staged_pruning.make_word_plan

    def retained_plan(value, *args, **kwargs):
        planned_texts.append(value)
        return make_plan(value, *args, **kwargs)

    monkeypatch.setattr(staged_pruning, "make_word_plan", retained_plan)
    selected_policy = PruningPolicy.word_pruning(remove_boilerplate=True, shared_scoring=shared)
    limits = ExecutionLimits(max_provider_requests=16)

    async def run_async():
        async with AsyncPruner(provider, policy=selected_policy, limits=limits) as cleaner:
            assert cleaner.plan(text).deferred_stages == ("words",)
            assert planned_texts == []
            return await cleaner.prune(text)

    if asynchronous:
        result = asyncio.run(run_async())
    else:
        with Pruner(provider, policy=selected_policy, limits=limits) as cleaner:
            assert cleaner.plan(text).deferred_stages == ("words",)
            assert planned_texts == []
            result = cleaner.prune(text)
    assert result.text == expected
    assert planned_texts == [baseline]
    fine_calls = [c for c in provider.calls if c["edits"][0]["id"].startswith(("e", "review"))]
    assert fine_calls and all(c["original"] == baseline for c in fine_calls)
    assert result.provenance["word_pruning"]["stages"]["words"]["input_chars"] == len(baseline)
    validate_mapping(text, result.text, result.source_map)


def test_large_original_defers_fine_limit_until_after_passage_cleanup():
    text, expected = "Keep this case.\nGeneric notice.", "Keep case.\n"
    provider = ScopedProvider(["Generic notice."], [expected])
    cleaner = Pruner(
        provider,
        policy=PruningPolicy.word_pruning(
            remove_boilerplate=True,
            max_word_candidates=5,
        ),
    )
    assert cleaner.plan(text).deferred_stages == ("words",)
    assert not provider.calls
    result = cleaner.prune(text)
    assert result.text == expected
    assert result.provenance["word_pruning"]["skip_reason"] is None
    validate_mapping(text, result.text, result.source_map)


@pytest.mark.parametrize("budget,reason", [(128, "word_candidate_limit"), (2, "request_budget")])
def test_unavailable_fine_stage_keeps_checked_passage_cleanup(budget, reason):
    text = "Keep this case.\n" + ("Another issue.\n" if budget == 128 else "") + "Generic notice."
    expected = text.removesuffix("Generic notice.")
    provider = ScopedProvider(["Generic notice."])
    result = Pruner(
        provider,
        policy=PruningPolicy.word_pruning(remove_boilerplate=True, max_word_candidates=5),
        limits=ExecutionLimits(max_provider_requests=budget),
    ).prune(text)
    audit = result.provenance["word_pruning"]
    assert result.status == "pruned" and result.text == expected
    assert audit["skip_reason"] == reason and not audit["candidates"]
    assert audit["final_material_check"]["passed"]
    assert len(provider.calls) == 2
    validate_mapping(text, result.text, result.source_map)


def test_deferred_stage_has_async_parity():
    async def exercise():
        original, edited = "Keep this case.\nGeneric notice.", "Keep case.\n"
        async with AsyncPruner(
            ScopedProvider(["Generic notice."], [edited]),
            policy=PruningPolicy.word_pruning(remove_boilerplate=True, max_word_candidates=5),
        ) as cleaner:
            result = await cleaner.prune(original)
        assert result.text == edited
        validate_mapping(original, edited, result.source_map)

    asyncio.run(exercise())


def test_deferred_stage_rechecks_estimated_cost_before_fine_inference():
    class PricedStages(ScopedProvider):
        pricing = PriceSchedule(Decimal("1"))

        def estimate_request_tokens(self, request):
            return (
                10_000
                if any(q.unit_id.startswith(("e", "review")) for q in request.questions)
                else 100
            )

    provider = PricedStages(["Generic notice."])
    cleaner = Pruner(
        provider,
        policy=PruningPolicy.word_pruning(remove_boilerplate=True, max_word_candidates=5),
        limits=ExecutionLimits(max_estimated_cost_usd=Decimal("0.01")),
    )
    original = "Keep this case.\nGeneric notice."
    plan = cleaner.plan(original)
    assert plan.deferred_stages == ("words",) and plan.estimated_cost_usd is None
    result = cleaner.prune(original)
    assert result.text == "Keep this case.\n" and len(provider.calls) == 2
    assert result.provenance["word_pruning"]["skip_reason"] == "estimated_cost_limit"
    assert result.cost.pruning_usd <= Decimal("0.01")


def test_provider_without_categorical_readout_is_rejected_offline():
    provider = EditProvider()
    with pytest.raises(ConfigurationError, match="categorical"):
        Pruner(provider, policy=policy()).plan("A message.")
    assert not provider.calls


def test_independent_predicates_cannot_masquerade_as_a_role_distribution():
    class BadDistribution(ScopedProvider):
        def evaluate(self, request, **kwargs):
            response = super().evaluate(request, **kwargs)
            return replace(response, answers={name: 0.9 for name in response.answers})

    text = "Generic notice."
    result = Pruner(BadDistribution([text]), policy=policy()).prune(text)
    assert result.status == "fallback" and result.reason == "invalid_response"
    assert result.text == text


def test_async_staged_parity_and_fine_failure_roll_back_both_stages():
    class BadFineReview(ScopedProvider):
        def evaluate(self, request, **kwargs):
            response = super().evaluate(request, **kwargs)
            if any(q.unit_id.startswith("review") for q in request.questions):
                answers = dict(response.answers)
                answers.pop(next(iter(answers)))
                return replace(response, answers=answers)
            return response

    async def exercise():
        text = "Keep this case.\nGeneric notice."
        expected = "Keep case.\n"
        async with AsyncPruner(
            ScopedProvider(["Generic notice."], [expected]), policy=policy()
        ) as pruner:
            result = await pruner.prune(text)
        assert result.text == expected
        validate_mapping(text, result.text, result.source_map)
        async with AsyncPruner(
            BadFineReview(["Generic notice."], [expected]), policy=policy()
        ) as pruner:
            failed = await pruner.prune(text)
        assert failed.status == "fallback" and failed.text == text
        validate_mapping(text, failed.text, failed.source_map)

    asyncio.run(exercise())


def test_final_material_check_can_reject_a_role_removal_and_keep_the_original():
    class MissingMaterial(ScopedProvider):
        def evaluate(self, request, **kwargs):
            response = super().evaluate(request, **kwargs)
            if any(q.unit_id == "material_check" for q in request.questions):
                return replace(
                    response,
                    answers={
                        q.name: 0.98 if q.option_index == 2 else 0.01 for q in request.questions
                    },
                )
            return response

    text = "Review this notice.\nGeneric notice."
    result = Pruner(MissingMaterial(["Generic notice."]), policy=policy()).prune(text)
    assert result.text == text and result.status == "unchanged"
    audit = result.provenance["word_pruning"]
    assert audit["final_material_check"]["passed"] is False
    assert not audit["scope_removals"] and not audit["approved_edits"]
    assert not any(row["removed"] for row in audit["role_passages"])
    assert all(decision.keep for decision in result.decisions)
    validate_mapping(text, result.text, result.source_map)


def test_uncertainty_between_substantive_and_ancillary_allows_checked_word_edits():
    class ModerateRole(ScopedProvider):
        def evaluate(self, request, **kwargs):
            response = super().evaluate(request, **kwargs)
            if any(len(q.options) == 4 for q in request.questions):
                values = (0.347, 0.608, 0.04, 0.005)
                return replace(
                    response, answers={q.name: values[q.option_index] for q in request.questions}
                )
            return response

    text = "Priority high."
    result = Pruner(ModerateRole(fine_after=["high."]), policy=policy()).prune(text)
    assert result.text == "high."
    row = result.provenance["word_pruning"]["role_passages"][0]
    assert row["role"] == "uncertain" and row["removed"] is False
    assert row["word_editing"] == "eligible"


def test_uncertainty_involving_review_material_keeps_exact_wording():
    class ReviewCompetition(ScopedProvider):
        def evaluate(self, request, **kwargs):
            response = super().evaluate(request, **kwargs)
            if any(len(q.options) == 4 for q in request.questions):
                values = (0.49, 0.03, 0.02, 0.46)
                return replace(
                    response, answers={q.name: values[q.option_index] for q in request.questions}
                )
            return response

    text = "Keep this wording."
    result = Pruner(ReviewCompetition(fine_after=["Keep wording."]), policy=policy()).prune(text)
    assert result.text == text
    row = result.provenance["word_pruning"]["role_passages"][0]
    assert row["role"] == "uncertain" and row["word_editing"] == "protected_review_material"
    assert result.provenance["word_pruning"]["stages"]["words"]["candidate_count"] == 0


def test_removing_a_preamble_does_not_indent_the_surviving_sentence():
    intro = "An ancillary introduction."
    text = intro + "  Keep this case."
    result = Pruner(ScopedProvider([intro]), policy=policy()).prune(text)
    assert result.text == "Keep this case."
    validate_mapping(text, result.text, result.source_map)


@pytest.mark.parametrize("removed_role", ["preamble", "ancillary"])
def test_both_removable_role_types_can_remove_a_whole_passage(removed_role):
    class ForcedRole(ScopedProvider):
        def evaluate(self, request, **kwargs):
            response = super().evaluate(request, **kwargs)
            if any(len(q.options) == 4 for q in request.questions):
                return replace(
                    response,
                    answers={
                        q.name: 0.97 if q.name.endswith("." + removed_role) else 0.01
                        for q in request.questions
                    },
                )
            return response

    text = "A candidate passage."
    result = Pruner(ForcedRole(), policy=policy()).prune(text)
    assert result.text == ""
    assert result.provenance["word_pruning"]["role_passages"][0]["role"] == removed_role


def test_target_token_rollback_clears_staged_role_removal_flags():
    text = "Keep this case.\nGeneric notice."

    class Counter:
        exact = True
        basis = "mechanical-stage-rollback"

        def count(self, value):
            return 1 if value == text else 2

    result = Pruner(
        ScopedProvider(["Generic notice."]),
        policy=policy(),
        target=TargetProfile(Counter(), Decimal(0)),
    ).prune(text)
    assert result.text == text and result.reason == "token_expansion"
    audit = result.provenance["word_pruning"]
    assert audit["output_rolled_back"] and not audit["scope_removals"]
    assert not any(row["removed"] for row in audit["role_passages"])
    validate_mapping(text, result.text, result.source_map)
