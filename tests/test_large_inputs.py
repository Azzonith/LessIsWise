"""Oversized documents are rejected intact; only question batches are split."""

import json

import httpx
import pytest

from benchmarks.legacy import NativeSlotsProvider
from benchmarks.legacy.native_slots import NativeSlots
from lessiswise import ConfigurationError, Pruner, PruningPolicy
from lessiswise.errors import ValidationError
from lessiswise.web import WebApplication


def test_shared_batches_keep_the_complete_document_and_fit_planned_limits():
    provider = NativeSlotsProvider(context_size=32768, max_questions=16)
    text = "Record failed.\n" * 10
    plan = Pruner(provider, policy=PruningPolicy.model_driven(shared_scoring=True)).plan(text)
    assert plan.skip_reason is None and len(plan.requests) > 1
    for request, estimate in zip(plan.requests, plan.estimated_input_tokens, strict=True):
        assert json.loads(request.state)["original"] == text
        assert len(request.questions) <= 16
        assert provider.payload(request)["context"] == "Original message:\n" + text
        assert estimate <= provider.capabilities.max_request_tokens
    provider.close()


@pytest.mark.parametrize(
    "text,context_size,reason",
    [
        ("detail " * 1000, 1024, "context_limit"),
        ("Record failed.\n" * 513, 32768, "word_candidate_limit"),
    ],
)
def test_oversized_passage_input_is_skipped_intact_without_provider_access(
    text, context_size, reason
):
    def unexpected_request(request):
        pytest.fail("An oversized offline plan must not contact the worker.")

    with httpx.Client(transport=httpx.MockTransport(unexpected_request)) as client:
        provider = NativeSlotsProvider(context_size=context_size, client=client)
        result = Pruner(provider, policy=PruningPolicy.model_driven(shared_scoring=True)).prune(
            text
        )
    assert result.status == "skipped" and result.reason == reason
    assert result.text == text and result.stats.attempts == 0
    assert len(result.source_map) == 1
    assert result.source_map[0].source.end == len(text)


def test_native_exact_token_guard_rejects_before_touching_the_runtime():
    engine = NativeSlots.__new__(NativeSlots)
    engine.max_slots = 8
    engine.tokenize = lambda value: list(value.encode())
    questions = [{"instructions": "Keep?", "options": ["no", "yes"], "temperature": 1}]
    prefix = "Context:\nsource"
    suffix = "\n\nQuestion: Keep?\nOptions:\n(A) no\n(B) yes\nAnswer: ("
    engine.context_size = len((prefix + suffix).encode()) - 1
    # No DLL, memory, or batch exists: overflow must fail before any native work.
    with pytest.raises(ConfigurationError, match="not truncated"):
        engine.score("source", questions)


def test_web_character_limit_precedes_provider_creation():
    def unexpected_provider():
        pytest.fail("Oversized web input must be rejected before provider creation.")

    with pytest.raises(ValidationError, match="100,000"):
        WebApplication(unexpected_provider).clean("x" * 100_001)
