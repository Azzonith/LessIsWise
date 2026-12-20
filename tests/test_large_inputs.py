"""Oversized documents are rejected intact; only question batches are split."""

import pytest
from test_inline_pruning import InlineMockProvider

from lessiswise import Pruner
from lessiswise.errors import ValidationError
from lessiswise.web import WebApplication


def test_oversized_atomic_input_is_skipped_before_provider_access():
    provider = InlineMockProvider(max_context_tokens=4096)
    text = "x" * 20000
    result = Pruner(provider).prune(text)
    assert result.text == text and not provider.requests
    assert result.status == "skipped" and result.reason == "context_limit"


def test_web_character_limit_precedes_provider_creation():
    def unexpected_provider():
        pytest.fail("Oversized web input must be rejected before provider creation.")

    with pytest.raises(ValidationError, match="100,000"):
        WebApplication(unexpected_provider).clean("x" * 100_001)
