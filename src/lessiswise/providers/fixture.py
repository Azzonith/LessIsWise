"""Explicit offline replay. Fixture scores are not model predictions."""

import json
import math
from collections.abc import Mapping
from decimal import Decimal
from pathlib import Path
from typing import Self

from ..errors import ConfigurationError
from ..models import (
    DecisionRequest,
    DecisionResponse,
    PriceSchedule,
    ProviderCapabilities,
    ProviderUsage,
)


class FixtureProvider:
    name = "fixture"
    model = "fixture-v1"
    pricing = PriceSchedule(Decimal(0))
    capabilities = ProviderCapabilities(supports_choice_readout=True, supports_shared_scoring=True)

    def __init__(self, scores: Mapping[str, float], *, source_sha256: str) -> None:
        if len(source_sha256) != 64 or any(c not in "0123456789abcdef" for c in source_sha256):
            raise ConfigurationError("A fixture requires a lowercase SHA-256 source hash.")
        for name, value in scores.items():
            if (
                not isinstance(name, str)
                or type(value) not in (int, float)
                or not math.isfinite(value)
                or not 0 <= value <= 1
            ):
                raise ConfigurationError("Fixture scores must be named probabilities.")
        self.scores = dict(scores)
        self.source_sha256 = source_sha256

    @classmethod
    def from_file(cls, path: str | Path) -> Self:
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            if not isinstance(data, dict) or data.get("schema_version") != 1:
                raise ValueError
            scores = data["scores"]
            source_hash = data["source_sha256"]
            if not isinstance(scores, dict) or not isinstance(source_hash, str):
                raise ValueError
            return cls(scores, source_sha256=source_hash)
        except (ValueError, KeyError, TypeError):
            raise ConfigurationError("Invalid fixture file; expected schema version 1.") from None

    def evaluate(
        self,
        request: DecisionRequest,
        *,
        timeout: float,
        max_response_bytes: int,
    ) -> DecisionResponse:
        # Default to retaining a unit unless the fixture specifies a removal score.
        answers = {}
        for question in request.questions:
            default = 0.0
            if question.name.endswith(".keep"):
                default = max(
                    0.0,
                    1.0
                    - sum(
                        self.scores.get(f"{question.unit_id}.{choice}", 0.0)
                        for choice in question.options
                        if choice != "keep"
                    ),
                )
            elif question.name.endswith((".information", ".author_intent")):
                default = 1.0
            answers[question.name] = self.scores.get(question.name, default)
        return DecisionResponse(answers, self.model, ProviderUsage(0, 0))

    async def aevaluate(
        self,
        request: DecisionRequest,
        *,
        timeout: float,
        max_response_bytes: int,
    ) -> DecisionResponse:
        return self.evaluate(request, timeout=timeout, max_response_bytes=max_response_bytes)
