"""Providers are explicit; importing adapters never contacts a service."""

from .fixture import FixtureProvider
from .openai_decisions import OpenAIDecisionsProvider
from .openai_passages import OpenAIPassageProvider
from .perplexity_decisions import PerplexityDecisionsProvider

__all__ = [
    "FixtureProvider",
    "OpenAIDecisionsProvider",
    "OpenAIPassageProvider",
    "PerplexityDecisionsProvider",
]
