"""Regression tests for the inline planner, deferred limits and budget selection."""

import asyncio
from dataclasses import replace
from decimal import Decimal

import pytest
from test_inline_pruning import InlineMockProvider, WordCounter

from lessiswise import (
    AsyncPruner,
    ExecutionLimits,
    PriceSchedule,
    ProviderError,
    Pruner,
    PruningPolicy,
    SourceRange,
    TargetProfile,
)
from lessiswise.models import ProviderUsage
from lessiswise.rendering import validate_mapping

WORDS = TargetProfile(WordCounter(), Decimal("1"))
LONG = "\n\n".join(
    prefix + " " + ("Information for this section. " * 42).strip()
    for prefix in ("Alpha", "Beta", "Unrelated")
)


class PricedProvider(InlineMockProvider):
    pricing = PriceSchedule(Decimal("1"))

    def estimate_request_tokens(self, request):
        return 100

    async def aevaluate(self, request, **kwargs):
        return self.evaluate(request, **kwargs)


def run_long(provider, limits, asynchronous=False, **options):
    # Two surviving 169-word paragraphs exceed this target. Uncapped calls
    # finish after the first pass, so exercise actual deferred work here.
    options.setdefault("max_output_tokens", 300)
    policy = PruningPolicy(**options)

    async def run():
        async with AsyncPruner(
            provider, policy=policy, limits=limits, target=TargetProfile(WordCounter())
        ) as pruner:
            return await pruner.prune(LONG, goal="Keep Alpha and Beta")

    if asynchronous:
        return asyncio.run(run())
    with Pruner(
        provider, policy=policy, limits=limits, target=TargetProfile(WordCounter())
    ) as pruner:
        return pruner.prune(LONG, goal="Keep Alpha and Beta")


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize(
    "limit, reason",
    [
        ({"max_estimated_cost_usd": Decimal("0.00015")}, "estimated_cost_limit"),
        ({"max_provider_requests": 1}, "request_budget"),
        ({"max_provider_requests": 2}, "request_budget"),
    ],
)
def test_deferred_wave_is_checked_as_a_whole(asynchronous, limit, reason):
    provider = PricedProvider(drop_phrases=("Unrelated",), max_concurrency=8)
    limits = ExecutionLimits(max_attempts_per_batch=1, **limit)
    result = run_long(provider, limits, asynchronous)
    assert result.stats.attempts == len(provider.requests) == 1
    assert result.cost.pruning_usd == Decimal("0.0001")
    assert result.status == "pruned"
    assert result.text.strip() == LONG.split("\n\n")[0]
    assert result.provenance["budget_pruning"]["budget_met"]
    assert result.provenance["coverage"]["refinement_skip_reason"] == reason
    assert result.provenance["coverage"]["complete"] is False
    assert any(reason in w for w in result.warnings)
    validate_mapping(LONG, result.text, result.source_map)


def test_refinement_accounts_for_verification_and_updates_cost_estimate():
    provider = PricedProvider()
    result = run_long(provider, ExecutionLimits(max_attempts_per_batch=1))
    assert result.stats.attempts > 1
    assert result.cost.estimated_plan_usd == result.cost.pruning_usd
    # One paragraph request, three sentence requests and up to three guard requests.
    provider = PricedProvider()
    result = run_long(provider, ExecutionLimits(max_provider_requests=4), thorough=True)
    assert result.stats.attempts == 1
    assert result.provenance["coverage"]["refinement_skip_reason"] == "request_budget"
    assert result.text.strip() == LONG.split("\n\n")[0]
    assert result.provenance["budget_pruning"]["budget_met"]


@pytest.mark.parametrize("asynchronous", [False, True])
def test_deferred_provider_failure_still_rolls_back(asynchronous):
    class Failing(PricedProvider):
        def evaluate(self, request, **kwargs):
            if self.requests:
                raise ProviderError("unavailable")
            return super().evaluate(request, **kwargs)

    result = run_long(Failing(drop_phrases=("Unrelated",)), ExecutionLimits(), asynchronous)
    assert result.status == "fallback" and result.reason == "unavailable"
    assert result.text == LONG


def test_deadline_before_refinement_keeps_validated_paragraphs(monkeypatch):
    from types import SimpleNamespace

    now = 0.0
    monkeypatch.setattr("lessiswise.engine.time", SimpleNamespace(monotonic=lambda: now))

    class SlowPlanner(PricedProvider):
        def estimate_request_tokens(self, request):
            nonlocal now
            if self.requests:
                now = 2.0
            return 100

    result = run_long(SlowPlanner(drop_phrases=("Unrelated",)), ExecutionLimits(deadline_seconds=1))
    assert result.stats.attempts == 1
    assert "Unrelated" not in result.text
    assert result.provenance["coverage"]["refinement_skip_reason"] == "deadline"


@pytest.mark.parametrize("asynchronous", [False, True])
def test_guard_wave_rechecks_actual_usage_before_spending(asynchronous):
    class Underestimated(PricedProvider):
        def estimate_request_tokens(self, request):
            return 60

    # The estimate reserves 60 + 60. The first call actually used 100.
    limits = ExecutionLimits(max_attempts_per_batch=1, max_estimated_cost_usd=Decimal("0.00015"))
    result = run_long(
        Underestimated(drop_phrases=("Unrelated",)),
        limits,
        asynchronous,
        thorough=True,
        max_output_tokens=10,
    )
    assert result.text == LONG and result.stats.attempts == 1
    assert result.provenance["coverage"]["verification_skip_reason"] == "estimated_cost_limit"
    assert result.provenance["budget_pruning"]["budget_met"] is False
    assert result.decisions[-1].reason == "verification_skipped"


def test_missing_usage_does_not_double_count_reserved_verification():
    class Unreported(PricedProvider):
        def evaluate(self, request, **kwargs):
            return replace(super().evaluate(request, **kwargs), usage=ProviderUsage())

    limits = ExecutionLimits(max_attempts_per_batch=1, max_estimated_cost_usd=Decimal("0.0002"))
    result = run_long(Unreported(drop_phrases=("Unrelated",)), limits, thorough=True)
    assert result.stats.attempts == 2
    assert result.cost.pruning_usd is None
    assert result.cost.estimated_plan_usd == Decimal("0.0002")
    assert "Unrelated" not in result.text
    assert result.provenance["coverage"]["refinement_skip_reason"] == "estimated_cost_limit"


def test_missing_usage_does_not_discard_previous_reported_spend():
    class Partial(PricedProvider):
        def evaluate(self, request, **kwargs):
            response = super().evaluate(request, **kwargs)
            usage = ProviderUsage() if len(self.requests) == 1 else ProviderUsage(input_tokens=250)
            return replace(response, usage=usage)

    # Estimated 100 + actual 250 for verification + 400 reserved for refinement.
    limits = ExecutionLimits(max_attempts_per_batch=1, max_estimated_cost_usd=Decimal("0.00071"))
    result = run_long(Partial(drop_phrases=("Unrelated",)), limits, thorough=True)
    assert result.stats.attempts == 2
    assert result.cost.pruning_usd is None
    assert result.provenance["coverage"]["refinement_skip_reason"] == "estimated_cost_limit"


def test_oversized_verification_request_keeps_unverified_proposals():
    class OversizedGuard(PricedProvider):
        def estimate_request_tokens(self, request):
            return 500 if request.questions[0].name.endswith(".information") else 100

    provider = OversizedGuard(drop_phrases=("Unrelated",), max_context_tokens=200)
    result = run_long(provider, ExecutionLimits(), thorough=True)
    assert result.stats.attempts == 1
    assert result.text == LONG
    assert result.provenance["coverage"]["verification_skip_reason"] == "context_limit"


def test_classifier_does_not_exceed_question_limit_for_one_span():
    provider = PricedProvider(max_questions=3)  # Three choices plus a review check need four.
    with Pruner(provider, policy=PruningPolicy()) as pruner:
        result = pruner.prune("Hello!")
    assert result.status == "skipped" and result.reason == "context_limit"
    assert result.text == "Hello!" and not provider.requests


def test_review_veto_disables_refinement_and_budget_cuts():
    provider = PricedProvider(review_windows={0}, drop_phrases=("Unrelated",))
    with Pruner(provider, policy=PruningPolicy(), target=TargetProfile(WordCounter())) as pruner:
        result = pruner.prune(LONG, max_output_tokens=1)
    assert result.text == LONG and result.stats.attempts == len(provider.requests)
    assert all(d.keep and d.reason == "protected_review_task" for d in result.decisions)
    assert result.provenance["budget_pruning"]["budget_status"] == "exceeded"


def test_verified_paragraph_veto_is_inherited_by_refinement():
    provider = PricedProvider(drop_phrases=("Unrelated",), info_veto=("Unrelated",))
    with Pruner(
        provider, policy=PruningPolicy(thorough=True), target=TargetProfile(WordCounter())
    ) as p:
        result = p.prune(LONG, goal="Keep evidence", max_output_tokens=180)
    assert LONG.split("\n\n")[-1] in result.text
    assert result.decisions[-1].reason == "concrete_information"
    assert result.provenance["budget_pruning"]["budget_status"] == "met"
    assert result.provenance["coverage"]["stage2_windows"] > 0
    validate_mapping(LONG, result.text, result.source_map)


def test_skipped_protected_input_still_reports_exceeded_budget():
    with Pruner(InlineMockProvider(), policy=PruningPolicy(), target=WORDS) as p:
        result = p.prune("Must keep.", protected_ranges=(SourceRange(0, 10),), max_output_tokens=1)
    assert result.status == "skipped" and result.stats.attempts == 0
    assert result.provenance["budget_pruning"]["budget_status"] == "exceeded"
    assert result.provenance["budget_pruning"]["extra_spans_dropped"] == 0


def test_token_expansion_reports_the_rolled_back_text():
    text = "Hello! Server R6 failed."

    class Counter(WordCounter):
        def count(self, value):
            return 1 if value == text else 2

    with Pruner(
        InlineMockProvider(drop_phrases=("Hello",)),
        policy=PruningPolicy(),
        target=TargetProfile(Counter()),
    ) as p:
        result = p.prune(text, max_output_tokens=2)
    assert result.text == text and result.reason == "token_expansion"
    budget = result.provenance["budget_pruning"]
    assert budget["achieved_tokens"] == 1
    assert budget == result.provenance["passage_pruning"]["budget_pruning"]


@pytest.mark.parametrize(
    "guard, reason", [("info_veto", "concrete_information"), ("intent_veto", "author_intent")]
)
def test_budget_never_reverses_preservation_veto(guard, reason):
    fact = "We moved the rack yesterday."
    text = "Keep the first sentence. " + fact + "\n\n" + ("Server R6 failed. " * 16) + "\n\nEnd."
    provider = InlineMockProvider(
        keep_scores={"Keep the first": 0.99, "moved the rack": 0.01}, **{guard: ("moved",)}
    )
    policy = PruningPolicy(
        thorough=True,
        remove_boilerplate=True,
        window_chars=256,
    )
    with Pruner(provider, policy=policy, target=WORDS) as pruner:
        result = pruner.prune(text, max_output_tokens=2)
    assert fact in result.text
    kept = next(d for d in result.decisions if text[d.source.start : d.source.end] == fact)
    assert kept.keep and kept.reason == reason
    assert result.provenance["budget_pruning"]["budget_met"] is False
    validate_mapping(text, result.text, result.source_map)


def test_backfill_recovers_shorter_spans_without_restoring_semantic_deletions():
    text = (
        "Greeting.\nCritical record.\nTwo words.\nThree words.\nFour words.\n"
        + "Very long qualifier "
        + " ".join(["detail"] * 18)
        + "."
    )
    provider = InlineMockProvider(
        drop_phrases=("Greeting",),
        keep_scores={"Critical": 0.99, "Two": 0.58, "Three": 0.59, "Four": 0.6, "Very": 0.61},
    )
    with Pruner(provider, policy=PruningPolicy(), target=WORDS) as pruner:
        result = pruner.prune(text, goal="Keep evidence", max_output_tokens=8)
    assert result.text.strip() == "Critical record.\nTwo words.\nThree words.\nFour words."
    audit = result.provenance["budget_pruning"]
    assert audit["achieved_tokens"] == result.stats.output_tokens == 8
    assert audit["extra_spans_dropped"] == 1
    assert [d.keep for d in result.decisions] == [False, True, True, True, True, False]
    assert result.decisions[0].reason == "irrelevant_to_goal"
    assert result.decisions[-1].reason == "budget_ranked_removal"
    validate_mapping(text, result.text, result.source_map)


def test_default_cleanup_matches_http_and_allows_explicit_opt_out():
    from lessiswise.api import PruneRequest

    text = "Hello! Server R6 failed."
    assert PruningPolicy() == PruneRequest(text=text).policy()
    with Pruner(InlineMockProvider(drop_phrases=("Hello",)), policy=PruningPolicy()) as p:
        assert p.prune(text).text == "Server R6 failed."
        result = p.prune(text, policy=PruningPolicy(remove_boilerplate=False))
        assert result.text == text and result.stats.attempts == 0


def test_initial_window_layout_is_reused_and_plan_stays_redacted(monkeypatch):
    from lessiswise import inline_pruning

    original = inline_pruning._build_windows
    built = []

    def record(text, *args):
        built.append(text)
        return original(text, *args)

    monkeypatch.setattr(inline_pruning, "_build_windows", record)
    text = "\r\n\r\n".join(f"Device {i} ok." for i in range(220))
    protected = (SourceRange(1, 5),)
    with Pruner(InlineMockProvider(), policy=PruningPolicy()) as p:
        plan = p.plan(text, goal="Find errors", protected_ranges=protected)
        assert "Device" not in str(plan.to_dict())
        assert "Device" in str(plan.to_dict(include_state=True))
        names = [q.name for req in plan.requests for q in req.questions if q.name.endswith(".keep")]
        assert names == [f"{u.id}.keep" for u in plan.units if u.eligible]
        built.clear()
        result = p.prune(text, goal="Find errors", protected_ranges=protected)
        assert result.text == text and result.provenance["coverage"]["complete"]
        assert len(built) == 1
