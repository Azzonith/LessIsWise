"""Optional tools for reproducing historical local-model benchmarks."""

import json
from pathlib import Path
from typing import Any

from lessiswise.errors import ConfigurationError

from .llama_cpp import LlamaCppProvider
from .native import NativeSlotsProvider


def local_provider_from_profile(path: str | Path, **kwargs: Any) -> LlamaCppProvider:
    try:
        backend = json.loads(Path(path).read_text(encoding="utf-8"))["server"].get("backend")
    except OSError, ValueError, TypeError, KeyError, AttributeError:
        raise ConfigurationError("Invalid benchmark model profile.") from None
    if backend not in (None, "native-slots-v1"):
        raise ConfigurationError("Unknown benchmark inference backend.")
    provider = NativeSlotsProvider if backend == "native-slots-v1" else LlamaCppProvider
    return provider.from_profile(path, **kwargs)
