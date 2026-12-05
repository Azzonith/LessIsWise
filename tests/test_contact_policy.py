"""Contact policy contracts with explicit fake roles, not a model quality evaluation."""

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
from lessiswise.rendering import validate_mapping


class SplitRoleProvider(ScopedProvider):
    """Explicit independent distributions; never infer roles from vocabulary."""

    def __init__(self, values, boilerplate_values=(0.97, 0.01, 0.01, 0.01)):
        super().__init__()
        self.values = values
        self.boilerplate_values = boilerplate_values
        self.question_batches = []

    def evaluate(self, request, **kwargs):
        self.question_batches.append(request.questions)
        response = super().evaluate(request, **kwargs)
        if request.questions[0].unit_id.startswith("r") and request.questions[0].options:
            values = (
                self.values
                if len(request.questions[0].options) == len(self.values)
                else self.boilerplate_values
            )
            return replace(
                response, answers={q.name: values[q.option_index] for q in request.questions}
            )
        return response


@pytest.mark.parametrize("factory", [PruningPolicy.word_pruning, PruningPolicy.model_driven])
def test_contact_cleanup_cannot_reconsider_accepted_boilerplate_removal(factory):
    text = "An ancillary candidate passage."
    provider = SplitRoleProvider(
        (0.12, 0.06, 0.63, 0.02, 0.17), boilerplate_values=(0.1, 0.05, 0.83, 0.02)
    )
    result = Pruner(
        provider, policy=factory(remove_boilerplate=True, remove_contact_details=True)
    ).prune(text)
    assert result.text == ""
    audit = result.provenance["word_pruning"]
    assert audit["removal_rule"] == "independent_policy_passes"
    assert audit["role_passages"][0]["role_stage"] == "boilerplate"
    assert audit["role_stages"][1]["count"] == 0
    assert all(len(q.options) == 4 for batch in provider.question_batches for q in batch)
    validate_mapping(text, result.text, result.source_map)


@pytest.mark.parametrize("factory", [PruningPolicy.word_pruning, PruningPolicy.model_driven])
def test_weak_contact_role_does_not_delete_mixed_content_by_combining_other_roles(factory):
    text = "A mixed candidate passage."
    provider = SplitRoleProvider((0.226, 0.08, 0.016, 0.012, 0.666))
    result = Pruner(
        provider, policy=factory(remove_boilerplate=True, remove_contact_details=True)
    ).prune(text)
    assert result.text == text
    row = result.provenance["word_pruning"]["role_passages"][0]
    assert row["role"] == "uncertain" and not row["removed"]
    assert row["boilerplate_evaluation"]["role"] == "substantive"
    assert row["removal_probability"] == pytest.approx(0.666)


@pytest.mark.parametrize(
    "values",
    [
        (0.27, 0.01, 0.01, 0.01, 0.7),  # Exactly 0.7 is retained.
        (0.65, 0.05, 0.1, 0.15, 0.05),  # Substantive/review mass never helps deletion.
        (0.05, 0.02, 0.12, 0.75, 0.06),  # Review material stays exact.
    ],
)
def test_contact_score_must_individually_clear_the_cutoff(values):
    text = "Keep this candidate passage."
    result = Pruner(
        SplitRoleProvider(values),
        policy=PruningPolicy.word_pruning(
            remove_boilerplate=True,
            remove_contact_details=True,
        ),
    ).prune(text)
    assert result.text == text
    assert not result.provenance["word_pruning"]["scope_removals"]


def test_boilerplate_requests_are_identical_with_contact_cleanup_on_and_off():
    text = "A case passage. A routine notice."
    provider = ScopedProvider()
    base = PruningPolicy.word_pruning(remove_boilerplate=True)
    before = Pruner(provider, policy=base).plan(text)
    after = Pruner(provider, policy=replace(base, remove_contact_details=True)).plan(text)
    assert before.requests == after.requests
    assert after.reserved_requests > before.reserved_requests
    assert after.reserved_input_tokens > before.reserved_input_tokens
    assert after.reserved_output_tokens > before.reserved_output_tokens
    assert not provider.calls


def test_boilerplate_review_protection_prevents_a_later_contact_decision():
    text = "A supplied passage for review."
    provider = SplitRoleProvider(
        (0.01, 0.01, 0.01, 0.01, 0.96), boilerplate_values=(0.01, 0.01, 0.01, 0.97)
    )
    result = Pruner(
        provider,
        policy=PruningPolicy.word_pruning(
            remove_boilerplate=True,
            remove_contact_details=True,
        ),
    ).prune(text)
    assert result.text == text
    assert result.provenance["word_pruning"]["role_stages"][1]["count"] == 0
    assert all(len(q.options) == 4 for batch in provider.question_batches for q in batch)


def test_contact_stage_failure_restores_prior_boilerplate_removals():
    class BrokenContact(ScopedProvider):
        def evaluate(self, request, **kwargs):
            response = super().evaluate(request, **kwargs)
            if len(request.questions[0].options) == 5:
                return replace(response, answers={})
            return response

    text = "Keep this case.\nGeneric notice.\nEmail: reporter@example.test"
    result = Pruner(
        BrokenContact(["Generic notice."]),
        policy=PruningPolicy.word_pruning(
            remove_boilerplate=True,
            remove_contact_details=True,
        ),
    ).prune(text)
    assert result.status == "fallback" and result.text == text
    validate_mapping(text, result.text, result.source_map)


def test_two_policy_stages_have_async_parity_and_reserve_budget_before_inference():
    contact = "Email: reporter@example.test"
    notice = "A routine notice."
    text = f"🙂 Keep case.\r\n{contact}\r\n{notice}"
    policy = PruningPolicy.word_pruning(remove_boilerplate=True, remove_contact_details=True)
    sync_result = Pruner(ScopedProvider([notice], contacts=[contact]), policy=policy).prune(text)

    async def exercise():
        async with AsyncPruner(
            ScopedProvider([notice], contacts=[contact]), policy=policy
        ) as pruner:
            return await pruner.prune(text)

    async_result = asyncio.run(exercise())
    assert async_result.text == sync_result.text == "🙂 Keep case.\r\n"
    assert async_result.source_map == sync_result.source_map
    assert (
        async_result.provenance["word_pruning"]["role_stages"]
        == (sync_result.provenance["word_pruning"]["role_stages"])
    )
    provider = ScopedProvider([notice], contacts=[contact])
    old_plan = Pruner(provider, policy=replace(policy, remove_contact_details=False)).plan(text)
    old_budget = len(old_plan.requests) + old_plan.reserved_requests
    result = Pruner(
        provider, policy=policy, limits=ExecutionLimits(max_provider_requests=old_budget)
    ).prune(text)
    assert result.status == "skipped" and result.reason == "request_budget"
    assert not provider.calls


@pytest.mark.parametrize("boilerplate", [False, True])
def test_contact_removal_is_opt_in_independent_and_preserves_original_offsets(boilerplate):
    contact = "Email: reporter@example.test"
    notice = "A routine notice."
    text = f"🙂 Fault at 12:00.\r\n{contact}\r\n{notice}"
    for enabled in (False, True):
        provider = ScopedProvider([notice], contacts=[contact])
        policy = PruningPolicy.word_pruning(
            remove_boilerplate=boilerplate, remove_contact_details=enabled
        )
        result = Pruner(provider, policy=policy).prune(text)
        assert (contact not in result.text) is enabled
        assert (notice not in result.text) is boilerplate
        assert "🙂 Fault at 12:00." in result.text
        assert result.provenance["policy"]["remove_contact_details"] is enabled
        validate_mapping(text, result.text, result.source_map)
        if enabled:
            audit = result.provenance["word_pruning"]
            row = next(r for r in audit["role_passages"] if r["role"] == "redundant_contact")
            assert row["removed"] and row["word_editing"] == "removed_passage"
            assert text[row["start"] : row["end"]] == contact
            fine = [c for c in provider.calls if c["edits"][0].get("assessment") is None]
            assert all(contact not in call["original"] for call in fine)


def test_contact_role_is_one_atomic_categorical_readout_without_extra_model_prompt():
    provider = ScopedProvider()
    provider.capabilities = replace(provider.capabilities, max_questions=5)
    policy = PruningPolicy.word_pruning(remove_contact_details=True)
    plan = Pruner(provider, policy=policy).plan("Email: reporter@example.test\nFault at noon.")
    assert not provider.calls
    assert len(plan.requests) == 2
    for request in plan.requests:
        assert len(request.questions) == 5
        assert {q.option_index for q in request.questions} == set(range(5))
        assert len({q.unit_id for q in request.questions}) == 1
        assert len({q.instructions for q in request.questions}) == 1
        assert request.questions[-1].name.endswith(".redundant_contact")
    assert policy.delete_threshold == 0.7
    provider.capabilities = replace(provider.capabilities, max_questions=4)
    with pytest.raises(ConfigurationError, match="fit together"):
        Pruner(provider, policy=policy).plan("A passage.")


@pytest.mark.parametrize("review", [False, True])
def test_explicit_protection_and_review_material_override_contact_removal(review):
    text = "Email: reporter@example.test"
    provider = ScopedProvider(contacts=[text], review_passages=[text] if review else [])
    protected = () if review else (SourceRange(0, len(text)),)
    result = Pruner(provider, policy=PruningPolicy.word_pruning(remove_contact_details=True)).prune(
        text, protected_ranges=protected
    )
    assert result.text == text
    validate_mapping(text, result.text, result.source_map, protected)


def test_contact_removal_async_parity_and_wholly_redundant_input():
    text = "Phone: +1 202 555 0148"

    async def exercise():
        async with AsyncPruner(
            ScopedProvider(contacts=[text]),
            policy=PruningPolicy.word_pruning(remove_contact_details=True),
        ) as pruner:
            return await pruner.prune(text)

    result = asyncio.run(exercise())
    assert result.text == "" and result.status == "pruned"
    assert all(d.reason == "redundant_contact_passage_removed" for d in result.decisions)
    validate_mapping(text, result.text, result.source_map)


def test_sentence_contact_policy_uses_shared_roles_and_skips_fine_scoring():
    policy = PruningPolicy.model_driven(remove_contact_details=True)
    provider = ScopedProvider()
    plan = Pruner(provider, policy=policy).plan("Email: reporter@example.test")
    questions = plan.requests[0].questions
    assert len({q.options for q in questions}) == 1
    assert "Remove routine contact details" in questions[0].instructions
    assert any(option.startswith("Routine contact details") for option in questions[0].options)
    assert "metadata" not in questions[0].instructions
    assert policy.delete_threshold == 0.7
    text = "Fault at noon.\nEmail: reporter@example.test"
    result = Pruner(ScopedProvider(contacts=["Email: reporter@example.test"]), policy=policy).prune(
        text
    )
    assert result.text == "Fault at noon.\n"
    assert result.provenance["word_pruning"]["stages"]["words"]["candidate_count"] == 0
    validate_mapping(text, result.text, result.source_map)


@pytest.mark.parametrize("strategy", ["guarded", "keep-veto", "block-first"])
def test_shared_prompts_enable_contact_removal_directly(strategy):
    text = (
        "Please investigate fault P42.\n\n"
        "| Contact | Value |\n| --- | --- |\n| Email | reporter@example.test |"
    )
    provider = ScopedProvider()
    provider.capabilities = replace(provider.capabilities, supports_shared_scoring=True)
    policy = PruningPolicy.model_driven(
        shared_scoring=True, passage_strategy=strategy, remove_boilerplate=True
    )
    for enabled in (False, True):
        selected = replace(policy, remove_contact_details=enabled)
        plan = Pruner(provider, policy=selected).plan(text)
        prompts = " ".join(
            " ".join((q.instructions, *q.options)) for r in plan.requests for q in r.questions
        )
        assert (
            "contact details such as email or phone may also be removed" in prompts
            or "Remove routine contact details" in prompts
        ) is enabled
        assert "metadata" not in prompts
        assert "elsewhere" not in prompts


@pytest.mark.parametrize("factory", [PruningPolicy.word_pruning, PruningPolicy.model_driven])
def test_contact_policy_rolls_back_when_final_material_check_rejects(factory):
    class LostReview(ScopedProvider):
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

    contact = "Email: reporter@example.test"
    text = "Review this signature.\n" + contact
    result = Pruner(
        LostReview(contacts=[contact]), policy=factory(remove_contact_details=True)
    ).prune(text)
    assert result.text == text
    assert result.provenance["word_pruning"]["final_material_check"]["passed"] is False
    assert not any(row["removed"] for row in result.provenance["word_pruning"]["role_passages"])
    validate_mapping(text, result.text, result.source_map)


@pytest.mark.parametrize("value", [1, "true", None])
def test_contact_option_requires_a_boolean(value):
    with pytest.raises(ConfigurationError, match="boolean"):
        PruningPolicy.word_pruning(remove_contact_details=value)


def test_contact_option_requires_a_model_driven_profile():
    with pytest.raises(ConfigurationError, match="model-driven"):
        PruningPolicy(remove_contact_details=True)


def test_cli_contact_flag_plans_offline_with_conservative_role_cutoff(tmp_path, capsys):
    from lessiswise.cli import main

    source = tmp_path / "contact.txt"
    source.write_text("Email: reporter@example.test", encoding="utf-8")
    assert (
        main(
            [
                "plan",
                str(source),
                "--provider",
                "openai",
                "--policy-profile",
                "word-v1",
                "--remove-contact-details",
                "--include-state",
            ]
        )
        == 0
    )
    plan = json.loads(capsys.readouterr().out)
    assert len(plan["requests"][0]["questions"]) == 5
    assert plan["requests"][0]["questions"][-1]["name"].endswith(".redundant_contact")
