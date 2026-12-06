"""Perplexity Cloud Decisions API wire adapter (`POST /v1/decisions`)."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from importlib.util import find_spec
from typing import Any, Self

from ..errors import ConfigurationError, ResponseError
from ..models import (
    DecisionRequest,
    DecisionResponse,
    ProviderCapabilities,
    ProviderUsage,
    Question,
)
from .remote import RemoteProvider, probability
from .shared import format_shared_questions

DEFAULT_PERPLEXITY_DECIDER_MODEL = "pplx-decider-flash-latest"


def _readout_groups(request: DecisionRequest) -> dict[str, list[Question]]:
    groups: dict[str | tuple[str, str, tuple[str, ...]], list[Question]] = {}
    for question in request.questions:
        key = (
            (question.unit_id, question.instructions, question.options)
            if question.options
            else question.name
        )
        groups.setdefault(key, []).append(question)
    return {group[0].name: group for group in groups.values()}


class PerplexityDecisionsProvider(RemoteProvider):
    """Remote provider for Perplexity's hosted Decisions API.

    Defaults to ``pplx-decider-flash-latest`` (the 4B Flash model) at
    ``https://api.perplexity.ai/v1/decisions`` using ``PERPLEXITY_API_KEY``.
    Also supports ``pplx-decider-flash-v1.3``, ``pplx-decider-latest``, and
    ``pplx-decider-v1.3``.
    """

    name = "perplexity"
    environment_key = "PERPLEXITY_API_KEY"
    default_url = "https://api.perplexity.ai/v1/decisions"
    dependency_extra = "perplexity"
    # Perplexity Decisions supports 256K input tokens and up to 10 req/s per org.
    capabilities = ProviderCapabilities(
        200_000,
        200_000,
        256,
        supports_choice_readout=True,
        supports_shared_scoring=True,
        supports_word_candidate_ranking=True,
        max_concurrency=8,
    )

    def __init__(
        self,
        *,
        model: str = DEFAULT_PERPLEXITY_DECIDER_MODEL,
        **kwargs: Any,
    ) -> None:
        super().__init__(model=model, **kwargs)

    @classmethod
    def from_env(
        cls,
        *,
        model: str = DEFAULT_PERPLEXITY_DECIDER_MODEL,
        **kwargs: Any,
    ) -> Self:
        return super().from_env(model=model, **kwargs)

    def check(self, *, timeout: float) -> dict[str, Any]:
        del timeout
        self._headers()
        if find_spec("httpx") is None:
            raise ConfigurationError("Install lessiswise[remote] for Perplexity Decisions.")
        return {"model": self.model}

    def validate_policy_profile(self, profile: str) -> None:
        if profile not in ("model-v1", "word-v1"):
            raise ConfigurationError("The selected pruning profile is specific to a local model.")

    def _request_parts(
        self, request: DecisionRequest
    ) -> tuple[str, dict[str, tuple[str, list[Question]]]]:
        if not request.shared_edit_context:
            return request.state, {
                name: (group[0].instructions, group)
                for name, group in _readout_groups(request).items()
            }
        wire, readouts = format_shared_questions(
            request, max_questions=self.capabilities.max_questions
        )
        by_slot: dict[int, list[Question]] = {}
        for question, (_, slot, _) in zip(request.questions, readouts, strict=True):
            by_slot.setdefault(slot, []).append(question)
        return wire["context"], {
            group[0].name: (wire["questions"][slot]["instructions"], group)
            for slot, group in by_slot.items()
        }

    def estimate_request_tokens(self, request: DecisionRequest) -> int:
        from ..planning import estimated_tokens

        framing = self.capabilities.framing_tokens
        return estimated_tokens(json.dumps(self.payload(request), ensure_ascii=False)) + framing

    def payload(self, request: DecisionRequest) -> dict[str, Any]:
        context, groups = self._request_parts(request)
        questions: dict[str, dict[str, Any]] = {}
        for name, (instructions, group) in groups.items():
            question = group[0]
            if question.options:
                questions[name] = {
                    "type": "choice",
                    "instructions": instructions,
                    "criteria": dict.fromkeys(question.options),
                }
            else:
                questions[name] = {
                    "type": "noul",
                    "instructions": instructions,
                }
        return {"model": self.model, "state": context, "questions": questions}

    def parse(
        self,
        data: dict[str, Any],
        usage: ProviderUsage,
        request: DecisionRequest | None = None,
    ) -> DecisionResponse:
        raw = data.get("answers")
        if not isinstance(raw, dict):
            raise ResponseError("Invalid Perplexity Decisions response envelope.")
        if "model" in data:
            model = data["model"]
            if not isinstance(model, str) or not model.strip():
                raise ResponseError("Invalid Perplexity Decisions model field.")
        else:
            model = self.model
        groups = self._request_parts(request)[1] if request is not None else None
        if groups is not None and raw.keys() != groups.keys():
            raise ResponseError("Perplexity Decisions returned incomplete or unexpected answers.")
        answers: dict[str, float] = {}
        for name, answer in raw.items():
            if not isinstance(name, str) or not isinstance(answer, dict):
                raise ResponseError("Invalid Perplexity Decisions answer.")
            group = groups[name][1] if groups is not None else []
            if group and group[0].options:
                if answer.get("type") != "choice":
                    raise ResponseError("Expected a Perplexity Decisions choice answer.")
                options = group[0].options
                scores = _choice_scores(answer.get("probabilities"), options)
                for question in group:
                    assert question.option_index is not None
                    answers[question.name] = scores[options[question.option_index]]
            else:
                if answer.get("type") != "noul":
                    raise ResponseError("Expected a Perplexity Decisions noul answer.")
                answers[name] = probability(answer.get("noul"))
        if groups is not None and usage.decision_slots is None:
            usage = replace(usage, decision_slots=len(groups))
        return DecisionResponse(answers, model, usage)


def _choice_scores(raw: Any, options: tuple[str, ...]) -> dict[str, float]:
    if not isinstance(raw, dict):
        raise ResponseError("Invalid Perplexity Decisions choice distribution.")
    scores: dict[str, float] = {}
    for value, score in raw.items():
        if not isinstance(value, str) or value not in options:
            raise ResponseError("Invalid Perplexity Decisions choice option.")
        scores[value] = probability(score)
    if len(scores) != len(options) or not math.isclose(sum(scores.values()), 1, abs_tol=1e-4):
        raise ResponseError("Incomplete or unnormalized Perplexity Decisions choice distribution.")
    return scores
