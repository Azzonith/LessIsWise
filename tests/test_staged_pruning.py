"""Stage ordering, budgeting, categorical consistency and coordinate contracts."""

from dataclasses import replace
from decimal import Decimal

import pytest
from test_boilerplate_scope import ScopedProvider

from lessiswise import (
    ConfigurationError,
    ExecutionLimits,
    Pruner,
    PruningPolicy,
    TargetProfile,
)
from lessiswise.rendering import validate_mapping


def policy():
    return PruningPolicy.model_driven(remove_boilerplate=True, remove_contact_details=True)


def test_role_distribution_readouts_are_not_split_at_batch_boundaries():
    provider = ScopedProvider()
    provider.capabilities = replace(provider.capabilities, max_questions=5)
    plan = Pruner(provider, policy=policy()).plan("First case. Second case. Third case.")
    assert len(plan.requests) == 3
    for request in plan.requests:
        assert len(request.questions) == 4
        assert len({q.unit_id for q in request.questions}) == 1
        assert {q.option_index for q in request.questions} == {0, 1, 2, 3}


def test_budget_rejects_before_roles_when_the_final_review_will_not_fit():
    provider = ScopedProvider(["Generic notice."])
    result = Pruner(
        provider, policy=policy(), limits=ExecutionLimits(max_provider_requests=1)
    ).prune("Keep this case. Generic notice.")
    assert result.status == "skipped" and result.reason == "request_budget"
    assert not provider.calls


def test_provider_without_categorical_readout_is_rejected_offline():
    provider = ScopedProvider()
    provider.capabilities = replace(provider.capabilities, supports_choice_readout=False)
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
    audit = result.provenance["passage_pruning"]
    assert audit["final_material_check"]["passed"] is False
    assert not audit["scope_removals"] and not audit["approved_edits"]
    assert not any(row["removed"] for row in audit["role_passages"])
    assert all(decision.keep for decision in result.decisions)
    validate_mapping(text, result.text, result.source_map)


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
    assert result.provenance["passage_pruning"]["role_passages"][0]["role"] == removed_role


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
    audit = result.provenance["passage_pruning"]
    assert audit["output_rolled_back"] and not audit["scope_removals"]
    assert not any(row["removed"] for row in audit["role_passages"])
    validate_mapping(text, result.text, result.source_map)
