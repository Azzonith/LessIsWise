import asyncio
from dataclasses import replace
from decimal import Decimal

import pytest
from hypothesis import given
from hypothesis import strategies as st

from lessiswise import (
    AsyncPruner,
    ConfigurationError,
    ExecutionLimits,
    PriceSchedule,
    Pruner,
    PruningPolicy,
    SourceRange,
    Status,
    TargetProfile,
    ValidationError,
)
from lessiswise.errors import ProviderError, ResponseError
from lessiswise.models import (
    DecisionResponse,
    ProviderCapabilities,
    ProviderUsage,
    text_hash,
)
from lessiswise.providers import FixtureProvider
from lessiswise.rendering import render, validate_mapping
from lessiswise.segmentation import segment

TEXT = (
    "Hello, nice to meet you and how are you doing this morning? "
    "My name is George and I have my application broken, please help"
)


def fixture(text=TEXT, scores=None):
    return FixtureProvider(
        {"s00001.filler": 1.0, "s00001.information": 0.0} if scores is None else scores,
        source_sha256=text_hash(text),
    )


def test_original_example_and_source_provenance():
    result = Pruner(fixture()).prune(TEXT)
    assert result.text == "My name is George and I have my application broken, please help"
    assert result.status == Status.PRUNED
    assert result.stats.input_tokens is None
    assert result.cost.pruning_usd == Decimal(0)
    validate_mapping(TEXT, result.text, result.source_map)
    assert result.source_map[0].source.start == TEXT.index("My name")


def test_uncertainty_preserves_input():
    result = Pruner(
        fixture(
            scores={
                "s00001.filler": 0.8,
                "s00001.information": 0.01,
            }
        )
    ).prune(TEXT)
    assert result.text == TEXT
    assert result.status == Status.UNCHANGED


def test_explicit_task_mode_and_goal_requirement():
    text = "Bananas are yellow. The application crashes."
    scores = {"s00001.information": 0.0, "s00001.relevance": 0.0}
    pruner = Pruner(fixture(text, scores))
    assert pruner.prune(text, goal="Diagnose application failure").text == text
    result = pruner.prune(
        text,
        goal="Diagnose application failure",
        policy=PruningPolicy.task_focused(),
    )
    assert result.text == "The application crashes."
    with pytest.raises(ConfigurationError, match="requires a goal"):
        pruner.prune(text, policy=PruningPolicy.task_focused())


def test_explicit_range_overrides_model_and_validates_offsets():
    text = "Hello! My name is George."
    protected = SourceRange(0, 3)
    result = Pruner(fixture(text)).prune(text, protected_ranges=(protected,))
    assert result.text == text
    assert "caller_protected" in result.decisions[0].reason
    with pytest.raises(ValidationError):
        Pruner(fixture(text)).prune(text, protected_ranges=(SourceRange(0, 999),))
    with pytest.raises(ValidationError):
        SourceRange(True, 3)


def test_whitespace_protection_survives_all_candidate_deletion():
    text = "Hello!\n\nGoodbye!"
    scores = {
        "s00001.filler": 1,
        "s00001.information": 0,
        "s00002.filler": 1,
        "s00002.information": 0,
    }
    protected = (SourceRange(6, 8),)
    result = Pruner(fixture(text, scores)).prune(text, protected_ranges=protected)
    assert result.text == "\n\n"
    validate_mapping(text, result.text, result.source_map, protected)


@pytest.mark.parametrize(
    "text",
    [
        "```python\r\nprint('Hello!')\r\n```\r\n",
        "```\nAn unfinished fence. Another sentence.",
        "- First item.\n- Second item.",
        '{"example": "Hello. Goodbye."}',
        "> Hello. Another quoted sentence.",
        'The user said "Hello. Goodbye."',
        "    print('Hello.')\n    print('World.')",
    ],
)
def test_structural_protection(text):
    result = Pruner(fixture(text)).prune(text)
    assert result.text == text
    assert result.stats.attempts == 0


@pytest.mark.parametrize(
    "text",
    [
        "Do not restart production until the backup completes.",
        "The server fails. That is the one to investigate.",
    ],
)
def test_constraints_and_references_reach_the_model(text):
    scores = {
        q: 1.0 for unit in segment(text) for q in (f"{unit.id}.filler", f"{unit.id}.information")
    }
    pruner = Pruner(fixture(text, scores))
    plan = pruner.plan(text)
    assert all(unit.eligible for unit in plan.units)
    assert all(
        "antecedent or qualification" in q.instructions for r in plan.requests for q in r.questions
    )
    result = pruner.prune(text)
    assert result.text == text
    assert result.stats.attempts == 1


def test_abbreviations_decimals_and_unicode_offsets():
    text = "Dr. George paid 3.14 euros. Hello! Žluťoučký 🐍 works."
    units = segment(text)
    assert [text[u.source.start : u.source.end] for u in units] == [
        "Dr. George paid 3.14 euros.",
        "Hello!",
        "Žluťoučký 🐍 works.",
    ]
    result = Pruner(
        fixture(
            text,
            {
                "s00002.filler": 1,
                "s00002.information": 0,
            },
        )
    ).prune(text)
    assert result.text == "Dr. George paid 3.14 euros.\nŽluťoučký 🐍 works."
    assert result.source_map[1].source is None


@given(st.text())
def test_unchanged_replay_is_exact_for_arbitrary_unicode(text):
    result = Pruner(fixture(text, {})).prune(text)
    assert result.text == text
    validate_mapping(text, result.text, result.source_map)


@given(
    st.lists(st.text(min_size=1, max_size=15), min_size=1, max_size=8),
    st.lists(st.booleans(), min_size=8, max_size=8),
)
def test_random_span_selection_preserves_source_mapping(parts, keep):
    text = "\n\n".join(parts)
    retained = []
    position = 0
    for part, selected in zip(parts, keep, strict=False):
        if selected:
            retained.append(SourceRange(position, position + len(part)))
        position += len(part) + 2
    output, mapping = render(text, tuple(retained))
    validate_mapping(text, output, mapping)
    assert len(output) <= len(text)


def test_empty_input_never_contacts_provider():
    result = Pruner(fixture(" \r\n", {})).prune(" \r\n")
    assert result.text == " \r\n"
    assert result.status == Status.SKIPPED
    assert result.stats.attempts == 0


def test_source_bound_fixture_cannot_silently_apply_to_another_document():
    result = Pruner(fixture()).prune("A different document.")
    assert result.status == Status.FALLBACK
    assert result.reason == "invalid_response"


class ScriptedProvider:
    name = "script"
    model = "script-v1"
    pricing = PriceSchedule(Decimal(1))
    capabilities = ProviderCapabilities(max_questions=2)

    def __init__(self, events):
        self.events = iter(events)
        self.calls = 0

    def evaluate(self, request, **kwargs):
        self.calls += 1
        event = next(self.events)
        if isinstance(event, BaseException):
            raise event
        answers = {q.name: (1.0 if q.kind == "filler" else 0.0) for q in request.questions}
        if callable(event):
            return event(request, answers)
        return DecisionResponse(answers, self.model, ProviderUsage(100, 0))

    async def aevaluate(self, request, **kwargs):
        return self.evaluate(request, **kwargs)


def test_failure_in_later_batch_keeps_original_and_reports_prior_cost():
    provider = ScriptedProvider([None, ProviderError("server_failure")])
    result = Pruner(provider).prune("Hello! The application failed.")
    assert result.text == "Hello! The application failed."
    assert result.status == Status.FALLBACK
    assert result.stats.attempts == 2
    assert result.cost.known_pruning_usd == Decimal("0.0001")
    assert result.cost.pruning_usd is None


@pytest.mark.parametrize(
    "bad",
    [
        lambda request, answers: DecisionResponse({}, "test", ProviderUsage(10, 0)),
        lambda request, answers: DecisionResponse(
            {**answers, next(iter(answers)): float("nan")},
            "test",
            ProviderUsage(10, 0),
        ),
        lambda request, answers: DecisionResponse(
            {**answers, next(iter(answers)): True},
            "test",
            ProviderUsage(10, 0),
        ),
    ],
)
def test_malformed_or_incomplete_decisions_keep_original(bad):
    result = Pruner(ScriptedProvider([bad])).prune("Hello!")
    assert result.status == Status.FALLBACK
    assert result.text == "Hello!"
    assert result.cost.pruning_usd == Decimal("0.00001")


def test_strict_mode_raises_response_errors():
    provider = ScriptedProvider([lambda r, a: DecisionResponse({}, "bad")])
    with pytest.raises(ResponseError):
        Pruner(provider, policy=PruningPolicy.preserve_facts(on_provider_error="raise")).prune(
            "Hi!"
        )


def test_retry_and_outbound_request_budget():
    provider = ScriptedProvider([ProviderError("rate_limit", retryable=True), None])
    result = Pruner(provider).prune("Hello!")
    assert result.text == ""
    assert provider.calls == 2
    assert not result.cost.complete
    provider = ScriptedProvider([ProviderError("rate_limit", retryable=True)])
    result = Pruner(provider, limits=ExecutionLimits(max_provider_requests=1)).prune("Hello!")
    assert provider.calls == 1
    assert result.reason == "request_budget"


def test_planning_is_network_free_and_enforces_context_and_request_limits():
    provider = ScriptedProvider([])
    provider.capabilities = replace(provider.capabilities, max_context_tokens=10)
    plan = Pruner(provider).plan("A rather long document.")
    assert plan.skip_reason == "context_limit"
    assert provider.calls == 0
    provider.capabilities = ProviderCapabilities(max_questions=1)
    result = Pruner(provider, limits=ExecutionLimits(max_provider_requests=1)).prune("Hello!")
    assert result.reason == "request_budget"
    assert result.stats.attempts == 0


def test_cost_limit_requires_prices_and_skips_before_execution():
    provider = fixture()
    provider.pricing = None
    result = Pruner(provider, limits=ExecutionLimits(max_estimated_cost_usd=Decimal(1))).prune(TEXT)
    assert result.reason == "pricing_required_for_cost_limit"
    assert result.stats.attempts == 0


class PathologicalCounter:
    basis = "explicit-test-counter"
    exact = True

    def count(self, text):
        return 1 if text == TEXT else 99


def test_exact_target_token_expansion_returns_original():
    result = Pruner(
        fixture(),
        target=TargetProfile(PathologicalCounter(), Decimal(1)),
    ).prune(TEXT)
    assert result.text == TEXT
    assert result.reason == "token_expansion"
    assert result.status == Status.FALLBACK


def test_async_parity_and_sync_use_inside_an_existing_event_loop():
    async def exercise():
        async with AsyncPruner(fixture()) as pruner:
            asynchronous = await pruner.prune(TEXT)
        synchronous = Pruner(fixture()).prune(TEXT)
        assert asynchronous.text == synchronous.text
        assert asynchronous.decisions == synchronous.decisions
        assert asynchronous.source_map == synchronous.source_map

    asyncio.run(exercise())


def test_async_cancellation_is_not_converted_to_fallback():
    async def exercise():
        pruner = AsyncPruner(ScriptedProvider([asyncio.CancelledError()]))
        with pytest.raises(asyncio.CancelledError):
            await pruner.prune("Hello!")

    asyncio.run(exercise())


def test_async_deadline_returns_original():
    class SlowProvider(ScriptedProvider):
        async def aevaluate(self, request, **kwargs):
            await asyncio.sleep(1)

    async def exercise():
        result = await AsyncPruner(
            SlowProvider([]),
            limits=ExecutionLimits(deadline_seconds=0.01),
        ).prune("Hello!")
        assert result.text == "Hello!"
        assert result.reason == "deadline"
        assert result.stats.attempts == 1
        assert not result.cost.complete

    asyncio.run(exercise())


@pytest.mark.parametrize("value", [float("nan"), -0.5, 1.01])
def test_invalid_threshold_configuration_is_rejected(value):
    with pytest.raises(ConfigurationError):
        PruningPolicy(delete_threshold=value)


def test_pruner_cannot_be_reused_after_context_exit():
    with Pruner(fixture()) as pruner:
        pruner.prune(TEXT)
    with pytest.raises(ConfigurationError, match="closed"):
        pruner.prune(TEXT)
