"""Oversized documents are rejected intact; only question batches are split."""

import json
from dataclasses import replace

import pytest
from test_boilerplate_scope import ScopedProvider

from lessiswise import Pruner, PruningPolicy
from lessiswise.errors import ValidationError
from lessiswise.providers.shared import format_shared_questions
from lessiswise.web import WebApplication


def test_shared_batches_keep_the_complete_document_and_fit_planned_limits():
    provider = ScopedProvider()
    provider.capabilities = replace(
        provider.capabilities, max_questions=16, supports_shared_scoring=True
    )
    text = "Record failed.\n" * 10
    plan = Pruner(provider, policy=PruningPolicy.model_driven(shared_scoring=True)).plan(text)
    assert plan.skip_reason is None and len(plan.requests) > 1
    for request, estimate in zip(plan.requests, plan.estimated_input_tokens, strict=True):
        assert json.loads(request.state)["original"] == text
        assert len(request.questions) <= 16
        wire, _ = format_shared_questions(request, max_questions=16)
        assert wire["context"] == "Original message:\n" + text
        assert estimate <= provider.capabilities.max_request_tokens


@pytest.mark.parametrize(
    "text,context_size,reason",
    [
        ("detail " * 1000, 1024, "context_limit"),
        ("Record failed.\n" * 513, 32768, "passage_candidate_limit"),
    ],
)
def test_oversized_passage_input_is_skipped_intact_without_provider_access(
    text, context_size, reason
):
    class UnavailableProvider(ScopedProvider):
        def evaluate(self, *args, **kwargs):
            pytest.fail("An oversized offline plan must not reach the provider.")

    provider = UnavailableProvider()
    provider.capabilities = replace(
        provider.capabilities,
        max_context_tokens=context_size,
        max_request_tokens=context_size,
        supports_shared_scoring=True,
    )
    result = Pruner(provider, policy=PruningPolicy.model_driven(shared_scoring=True)).prune(text)
    assert result.status == "skipped" and result.reason == reason
    assert result.text == text and result.stats.attempts == 0
    assert len(result.source_map) == 1
    assert result.source_map[0].source.end == len(text)


def test_web_character_limit_precedes_provider_creation():
    def unexpected_provider():
        pytest.fail("Oversized web input must be rejected before provider creation.")

    with pytest.raises(ValidationError, match="100,000"):
        WebApplication(unexpected_provider).clean("x" * 100_001)
