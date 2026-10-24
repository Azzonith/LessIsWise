"""Providers are explicit; importing adapters never contacts a service."""

import json
from pathlib import Path
from typing import Any

from ..errors import ConfigurationError
from .fixture import FixtureProvider
from .jev import JevProvider
from .llama_cpp import LlamaCppProvider
from .native import NativeSlotsProvider
from .openai_decisions import OpenAIDecisionsProvider


def local_provider_from_profile(path: str | Path, **kwargs: Any) -> LlamaCppProvider:
    try:
        backend = json.loads(Path(path).read_text(encoding="utf-8"))["server"].get("backend")
    except OSError, ValueError, TypeError, KeyError, AttributeError:
        raise ConfigurationError("Invalid local model profile.") from None
    if backend not in (None, "native-slots-v1"):
        raise ConfigurationError("Unknown local inference backend.")
    provider = NativeSlotsProvider if backend == "native-slots-v1" else LlamaCppProvider
    return provider.from_profile(path, **kwargs)


__all__ = [
    "FixtureProvider",
    "JevProvider",
    "LlamaCppProvider",
    "NativeSlotsProvider",
    "OpenAIDecisionsProvider",
    "local_provider_from_profile",
]
