"""Mechanical edit/validation contracts; fake scores do not measure model quality."""

import asyncio
import json
from dataclasses import replace
from decimal import Decimal

import pytest

from lessiswise import (
    AsyncPruner,
    ExecutionLimits,
    Pruner,
    PruningPolicy,
    ResponseError,
    SourceRange,
    TargetProfile,
)
from lessiswise.models import DecisionResponse, ProviderCapabilities, ProviderUsage
from lessiswise.providers.shared import format_shared_questions
from lessiswise.rendering import validate_mapping
from lessiswise.word_pruning import (
    make_word_plan,
    make_word_ranking_plan,
    render_deletions,
    word_candidates,
)


class EditProvider:
    name = "fake-edit-scores"
    model = "mechanical-test"
    pricing = None
    capabilities = ProviderCapabilities()

    def __init__(self, allowed=(), *, reject_reviews=False, malformed_review=False):
        self.allowed = set(allowed)
        self.reject_reviews = reject_reviews
        self.malformed_review = malformed_review
        self.calls = []

    def evaluate(self, request, **kwargs):
        state = json.loads(request.state)
        self.calls.append(state)
        edits = {e["id"]: e for e in state["edits"]}
        answers = {}
        for question in request.questions:
            edit = edits[question.unit_id]
            review = question.unit_id.startswith("review")
            safe = edit["after"] in self.allowed and not (review and self.reject_reviews)
            yes = safe if question.kind == "filler" else not safe
            if question.options:
                chosen = 0 if safe else 1
                answers[question.name] = (
                    0.9 if question.option_index == chosen else 0.1 / (len(question.options) - 1)
                )
            else:
                answers[question.name] = 0.9 if yes else 0.1
        if self.malformed_review and any(q.unit_id.startswith("review") for q in request.questions):
            answers.pop(next(iter(answers)))
        return DecisionResponse(answers, self.model, ProviderUsage(100, len(request.questions)))

    async def aevaluate(self, request, **kwargs):
        return self.evaluate(request, **kwargs)


def policy(**kwargs):
    return PruningPolicy.word_pruning(**kwargs)


def test_inside_sentence_deletion_and_exact_unicode_crlf_source_mapping():
    text = "🙂 My application is, unfortunately, not working after version 2.1.\r\n"
    expected = "🙂 My application is not working after version 2.1.\r\n"
    provider = EditProvider([expected])
    result = Pruner(provider, policy=policy()).prune(text)
    assert result.text == expected
    assert result.status == "pruned"
    words = {text[d.source.start : d.source.end]: d for d in result.decisions}
    assert not words["unfortunately"].keep
    assert words["not"].keep and words["2.1"].keep
    audit = result.provenance["word_pruning"]
    assert audit["checks"][0]["passed"]
    assert audit["scored_questions"] == sum(item.output_tokens for item in result.stats.usage)
    assert result.stats.attempts == len(provider.calls)
    assert result.stats.usage[-1].input_tokens == 100
    assert result.provenance["policy"]["profile"] == "word-v1"
    validate_mapping(text, expected, result.source_map)


def test_two_word_span_can_be_removable_when_neither_word_is_independently_removable():
    text, expected = "alpha as such omega.", "alpha omega."
    result = Pruner(EditProvider([expected]), policy=policy()).prune(text)
    assert result.text == expected
    removed = [d for d in result.decisions if not d.keep]
    assert len(removed) == 2
    assert all(dict(d.probabilities)["information"] == 0.9 for d in removed)
    assert len(result.provenance["word_pruning"]["approved_edits"]) == 1


def test_combined_review_rejects_conflicting_individually_safe_deletions():
    text = "alpha beta gamma delta."
    provider = EditProvider(["beta gamma delta.", "alpha beta delta."])
    result = Pruner(provider, policy=policy()).prune(text)
    assert result.text in provider.allowed
    checks = result.provenance["word_pruning"]["checks"]
    assert checks[0]["passed"] is False
    assert any(check["passed"] for check in checks)
    assert len(checks) == 3
    validate_mapping(text, result.text, result.source_map)


def test_rejected_review_never_returns_proposed_edits():
    text = "alpha as such omega."
    result = Pruner(EditProvider(["alpha omega."], reject_reviews=True), policy=policy()).prune(
        text
    )
    assert result.text == text
    assert all(d.keep for d in result.decisions)
    assert not result.provenance["word_pruning"]["approved_edits"]


def test_specific_loss_check_vetoes_a_general_preservation_vote():
    class SubjectLoss(EditProvider):
        def evaluate(self, request, **kwargs):
            response = super().evaluate(request, **kwargs)
            answers = dict(response.answers)
            for name in answers:
                if name.startswith("review") and name.endswith(".subjects"):
                    answers[name] = 0.9
            return replace(response, answers=answers)

    original = "alpha as such omega."
    result = Pruner(SubjectLoss(["alpha omega."]), policy=policy()).prune(original)
    assert result.text == original
    assert result.provenance["word_pruning"]["checks"][0]["loss_checks"]["subjects"] == 0.9


@pytest.mark.parametrize(
    "loss,limit,removed", [(0.2, 0.5, True), (0.5, 0.5, False), (0.2, 0.1, False)]
)
def test_dimension_review_cutoff_is_separate_from_candidate_cutoff(loss, limit, removed):
    class DimensionScore(EditProvider):
        def evaluate(self, request, **kwargs):
            response = super().evaluate(request, **kwargs)
            answers = dict(response.answers)
            for name in answers:
                if name.startswith("review") and name.endswith(".subjects"):
                    answers[name] = loss
            return replace(response, answers=answers)

    original, edited = "alpha as such omega.", "alpha omega."
    result = Pruner(
        DimensionScore([edited]), policy=policy(word_review_loss_threshold=limit)
    ).prune(original)
    assert result.text == (edited if removed else original)


def test_trailing_phrase_proposal_owns_comma_and_respects_punctuation_protection():
    original, expected = "Keep it, optional?", "Keep it?"
    _, edits = word_candidates(original, (), fine_only=True)
    edit = next(e for e in edits if original[e.source.start : e.source.end] == ", optional")
    output, mapping = render_deletions(original, (edit.source,))
    assert output == expected
    validate_mapping(original, output, mapping)
    _, protected = word_candidates(
        original, (SourceRange(original.index(","), original.index(",") + 1),), fine_only=True
    )
    assert edit not in protected


def test_review_limit_retains_unchecked_edits():
    text = "alpha beta gamma delta."
    result = Pruner(
        EditProvider(["beta gamma delta.", "alpha beta delta."]),
        policy=policy(max_validation_rounds=1),
    ).prune(text)
    assert result.text == text
    assert result.provenance["word_pruning"]["validation_limit_reached"] is True


def test_caller_protection_blocks_words_pairs_and_punctuation_expansion():
    text = "My app is, unfortunately, broken."
    protected = SourceRange(text.index(","), text.index(",") + 1)
    provider = EditProvider(["My app is broken."])
    result = Pruner(provider, policy=policy()).prune(text, protected_ranges=(protected,))
    assert result.text == text
    for call in provider.calls:
        assert all(edit["after"] != "My app is broken." for edit in call["edits"])
    validate_mapping(text, result.text, result.source_map, (protected,))


def test_all_words_reach_scoring_without_social_or_constraint_gates():
    text = "Do not delete ACCT-204 or version 2.1."
    pruner = Pruner(EditProvider(), policy=policy())
    plan = pruner.plan(text)
    singles = {
        q.unit_id
        for request in plan.requests
        for q in request.questions
        if q.unit_id.endswith("_1")
    }
    assert len(singles) == len(plan.units)
    words = [text[u.source.start : u.source.end] for u in plan.units]
    assert "ACCT-204" in words and "2.1" in words and "not" in words
    assert not any(u.protections for u in plan.units)


@pytest.mark.parametrize("preferred", [50, 70])
def test_fine_word_batch_preference_keeps_all_readouts_and_review_budget(preferred):
    class CostedProvider(EditProvider):
        capabilities = replace(EditProvider.capabilities, supports_choice_readout=True)

        def estimate_request_tokens(self, request):
            return 30 + 10 * len(request.questions)

    provider = CostedProvider()
    text = "The application still fails."
    baseline = make_word_plan(text, provider, policy(), None, (), fine_only=True)
    provider.capabilities = replace(provider.capabilities, preferred_word_batch_tokens=preferred)
    capped = make_word_plan(text, provider, policy(), None, (), fine_only=True)

    assert capped.skip_reason is None
    assert len(capped.requests) > len(baseline.requests)
    assert all(len(request.questions) == 3 for request in capped.requests)
    assert [q for req in capped.requests for q in req.questions] == [
        q for req in baseline.requests for q in req.questions
    ]
    assert capped.reserved_requests == baseline.reserved_requests
    assert capped.reserved_input_tokens == baseline.reserved_input_tokens


def test_staged_word_ranking_shortlists_then_scores_without_inventing_scores():
    class RankingProvider(EditProvider):
        capabilities = replace(
            EditProvider.capabilities,
            supports_choice_readout=True,
            supports_word_candidate_ranking=True,
        )

        def evaluate(self, request, **kwargs):
            if not request.questions[0].unit_id.startswith("g"):
                return super().evaluate(request, **kwargs)
            self.calls.append(json.loads(request.state))
            return DecisionResponse(
                {q.name: float(q.option_index == 0) for q in request.questions}, self.model
            )

    original = "repeat.\n\n" + " ".join(["repeat"] * 35) + "."
    protected = (SourceRange(0, 6),)
    provider = RankingProvider()
    configured = policy(passage_first=True, on_provider_error="raise")
    result = Pruner(provider, policy=configured).prune(original, protected_ranges=protected)
    audit = result.provenance["word_pruning"]

    assert result.text == original
    assert audit["candidate_ranking"]["proposals"] == 69
    assert audit["candidate_ranking"]["shortlisted"] == audit["candidate_count"] == 12
    planned = make_word_ranking_plan(original, provider, configured, None, protected)
    assert planned is not None
    expected = [
        question.name
        for request in planned.requests
        for question in request.questions
        if 1 <= question.option_index <= 2
    ]
    assert [row["id"] for row in audit["candidates"]] == expected
    assert any(not row.probabilities for row in result.decisions if row.source.start >= 6)
    assert all(row["start"] >= 6 for row in audit["candidates"])
    assert not audit["checks"]
    validate_mapping(original, result.text, result.source_map, protected)


def test_word_ranking_keeps_field_and_abbreviation_candidates_for_model_judgment():
    provider = EditProvider()
    provider.capabilities = replace(
        provider.capabilities, supports_choice_readout=True, supports_word_candidate_ranking=True
    )
    text = (
        "Delayed Replication (DR) and local mirrors (LM) are tracked.\n\n"
        "- Time of last failure: 03:58 UTC\n\n"
        + " ".join(["repeat"] * 36)
        + ". DR starts at 04:00."
    )
    plan = make_word_ranking_plan(text, provider, policy(passage_first=True), None, ())
    assert plan is not None
    assert not plan.protected_ranges
    _, all_edits = word_candidates(text, (), fine_only=True)
    ranked_ids = {q.name for request in plan.requests for q in request.questions}
    assert {edit.id for edit in all_edits} <= ranked_ids
    # Both parts of the same reference are eligible for model scoring.
    selected = {text[edit.source.start : edit.source.end].strip() for edit in all_edits}
    assert {"(DR)", "DR", "failure"} <= selected


@pytest.mark.parametrize("limit", [1, 2])
def test_candidate_budget_skips_entire_input_without_partial_scoring(limit):
    provider = EditProvider()
    result = Pruner(provider, policy=policy(max_word_candidates=limit)).prune("one two three.")
    assert result.status == "skipped"
    assert result.reason == "word_candidate_limit"
    assert not provider.calls


def test_request_budget_reserves_combined_validation_before_any_scoring():
    provider = EditProvider()
    pruner = Pruner(provider, policy=policy(), limits=ExecutionLimits(max_provider_requests=1))
    plan = pruner.plan("alpha beta.")
    assert plan.reserved_requests > 0 and plan.reserved_input_tokens > 0
    assert plan.skip_reason == "request_budget"
    assert pruner.prune("alpha beta.").text == "alpha beta."
    assert not provider.calls


def test_one_question_provider_splits_scoring_and_review_without_missing_questions():
    provider = EditProvider(["alpha omega."])
    provider.capabilities = replace(provider.capabilities, max_questions=1)
    result = Pruner(
        provider, policy=policy(), limits=ExecutionLimits(max_provider_requests=64)
    ).prune("alpha as such omega.")
    assert result.text == "alpha omega."
    assert len(result.stats.usage) == result.provenance["word_pruning"]["scored_questions"]


def test_context_budget_is_checked_before_inference():
    provider = EditProvider()
    provider.capabilities = replace(provider.capabilities, max_context_tokens=300)
    result = Pruner(provider, policy=policy()).prune("Some technical information.")
    assert result.status == "skipped" and result.reason == "context_limit"
    assert not provider.calls


def test_malformed_combined_review_rolls_back_and_strict_mode_raises():
    text = "alpha as such omega."
    result = Pruner(EditProvider(["alpha omega."], malformed_review=True), policy=policy()).prune(
        text
    )
    assert result.status == "fallback" and result.text == text
    with pytest.raises(ResponseError):
        Pruner(
            EditProvider(["alpha omega."], malformed_review=True),
            policy=policy(on_provider_error="raise"),
        ).prune(text)


def test_local_prompts_contain_actual_original_and_edit_instead_of_id_lookup():
    text = "My app is, unfortunately, broken."
    provider = EditProvider()
    provider.capabilities = replace(
        provider.capabilities, supports_shared_scoring=True, supports_choice_readout=True
    )
    plan = make_word_plan(text, provider, policy(shared_scoring=True), None, ())
    questions = []
    for request in plan.requests:
        wire, _ = format_shared_questions(
            request, max_questions=provider.capabilities.max_questions
        )
        assert wire["context"].startswith(f"Original message:\n{text}")
        assert "source_sha256" not in wire["context"] and '"edits"' not in wire["context"]
        questions.extend(q["instructions"] for q in wire["questions"])
    assert any("Before:" in q and "After:" in q and "My app is broken." in q for q in questions)
    assert all("For the proposed edit with id" not in q for q in questions)


def test_generic_decision_questions_explicitly_identify_their_edit():
    plan = Pruner(EditProvider(), policy=policy()).plan("alpha beta.")
    assert all(
        f"edit with id {q.unit_id}," in q.instructions
        for request in plan.requests
        for q in request.questions
    )


def test_async_parity_and_cancellation_during_review():
    async def exercise():
        text = "alpha as such omega."
        async with AsyncPruner(EditProvider(["alpha omega."]), policy=policy()) as pruner:
            assert (await pruner.prune(text)).text == "alpha omega."

        class CancelReview(EditProvider):
            async def aevaluate(self, request, **kwargs):
                if request.questions[0].unit_id.startswith("review"):
                    raise asyncio.CancelledError
                return self.evaluate(request, **kwargs)

        async with AsyncPruner(CancelReview(["alpha omega."]), policy=policy()) as pruner:
            with pytest.raises(asyncio.CancelledError):
                await pruner.prune(text)

    asyncio.run(exercise())


def test_exact_target_counter_can_roll_back_token_expansion():
    text = "alpha as such omega."

    class Counter:
        exact = True
        basis = "mechanical-test-counter"

        def count(self, value):
            return 1 if value == text else 2

    result = Pruner(
        EditProvider(["alpha omega."]),
        policy=policy(),
        target=TargetProfile(Counter(), Decimal(0)),
    ).prune(text)
    assert result.text == text and result.reason == "token_expansion"
    assert all(d.keep for d in result.decisions)
    audit = result.provenance["word_pruning"]
    assert audit["output_rolled_back"] and not audit["approved_edits"]
    assert not any(item["applied"] for item in audit["candidates"])


def test_word_cli_profile_and_limits(tmp_path, monkeypatch, capsys):
    from lessiswise.cli import main

    source = tmp_path / "source.txt"
    source.write_text("alpha as such omega.")
    monkeypatch.setattr("lessiswise.cli._provider", lambda args: EditProvider(["alpha omega."]))
    args = ["prune", str(source), "--provider", "openai", "--policy-profile", "word-v1"]
    assert main([*args, "--max-word-candidates", "20", "--max-validation-rounds", "2"]) == 0
    assert capsys.readouterr().out == "alpha omega."
    assert main([*args, "--max-word-candidates", "0"]) == 2


def test_renderer_does_not_fuse_words_and_preserves_surrounding_punctuation():
    output, mapping = render_deletions("a,b,c", (SourceRange(1, 4),))
    assert output == "a c"
    validate_mapping("a,b,c", output, mapping)
    units, edits = word_candidates("alpha (as such) omega.", ())
    pair = next(e for e in edits if e.id == "e00002_2")
    assert render_deletions("alpha (as such) omega.", (pair.source,))[0] == "alpha omega."
    assert len(units) == 4


def test_quoted_blocks_still_propose_each_sentence_for_model_judgment():
    text = 'Review this: "Alpha beta." Gamma delta.'
    _, edits = word_candidates(text, ())
    passages = {text[e.source.start : e.source.end] for e in edits if e.id.startswith("p")}
    assert passages == {text, 'Review this: "Alpha beta."', "Gamma delta."}
