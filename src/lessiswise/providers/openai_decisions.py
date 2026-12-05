"""OpenAI Decisions wire adapter."""

import math
from importlib.util import find_spec
from typing import Any

from ..errors import ConfigurationError, ResponseError
from ..models import (
    DecisionRequest,
    DecisionResponse,
    ProviderCapabilities,
    ProviderUsage,
    Question,
)
from .remote import RemoteProvider, probability


def _readout_groups(request: DecisionRequest) -> dict[str, list[Question]]:
    groups: dict[str | tuple[str, str, tuple[str, ...]], list[Question]] = {}
    for question in request.questions:
        # Several named scores can come from the same categorical distribution.
        key = (
            (question.unit_id, question.instructions, question.options)
            if question.options
            else question.name
        )
        groups.setdefault(key, []).append(question)
    return {group[0].name: group for group in groups.values()}


class OpenAIDecisionsProvider(RemoteProvider):
    name = "openai"
    environment_key = "OPENAI_API_KEY"
    default_url = "https://api.openai.com/v1/decisions"
    # Conservative local token budget; 400 questions is the documented API limit.
    capabilities = ProviderCapabilities(32_000, 32_000, 400, supports_choice_readout=True)

    def __init__(self, *, model: str = "gpt-6-luna", **kwargs: Any) -> None:
        if model != "gpt-6-luna":
            raise ConfigurationError("This Decisions adapter currently supports gpt-6-luna.")
        super().__init__(model=model, **kwargs)

    def check(self, *, timeout: float) -> dict[str, Any]:
        """Check local configuration without issuing an API request."""
        self._headers()
        if find_spec("httpx") is None:
            raise ConfigurationError("Install lessiswise[remote] for OpenAI Decisions.")
        return {"model": self.model}

    def validate_policy_profile(self, profile: str) -> None:
        if profile not in ("model-v1", "word-v1"):
            raise ConfigurationError("The selected pruning profile is specific to a local model.")

    def payload(self, request: DecisionRequest) -> dict[str, Any]:
        questions = []
        for name, group in _readout_groups(request).items():
            question = group[0]
            wire: dict[str, Any] = {
                "name": name,
                "instructions": question.instructions,
                "type": "choice" if question.options else "predicate",
            }
            if question.options:
                wire["choices"] = [{"value": option} for option in question.options]
            questions.append(wire)
        return {"model": self.model, "input": request.state, "questions": questions}

    def parse(
        self, data: dict[str, Any], usage: ProviderUsage, request: DecisionRequest | None = None
    ) -> DecisionResponse:
        raw = data.get("answers")
        model = data.get("model")
        if not isinstance(raw, list) or not isinstance(model, str) or not model:
            raise ResponseError("Invalid OpenAI Decisions response envelope.")
        groups = _readout_groups(request) if request is not None else None
        seen: set[str] = set()
        answers: dict[str, float] = {}
        for answer in raw:
            if not isinstance(answer, dict):
                raise ResponseError("Invalid OpenAI Decisions answer.")
            name = answer.get("name")
            if (
                not isinstance(name, str)
                or name in seen
                or (groups is not None and name not in groups)
            ):
                raise ResponseError("Invalid or duplicate Decisions answer name.")
            seen.add(name)
            group = groups[name] if groups is not None else []
            if group and group[0].options:
                if answer.get("type") != "choice":
                    raise ResponseError("Expected an OpenAI Decisions choice answer.")
                options = group[0].options
                scores = _choice_scores(answer.get("probabilities"), options)
                for question in group:
                    assert question.option_index is not None
                    answers[question.name] = scores[options[question.option_index]]
            else:
                if answer.get("type") != "predicate":
                    raise ResponseError("Expected an OpenAI Decisions predicate answer.")
                answers[name] = probability(answer.get("probability"))
        if groups is not None and seen != groups.keys():
            raise ResponseError("OpenAI Decisions returned incomplete answers.")
        return DecisionResponse(answers, model, usage)


def _choice_scores(raw: Any, options: tuple[str, ...]) -> dict[str, float]:
    if not isinstance(raw, list):
        raise ResponseError("Invalid OpenAI Decisions choice distribution.")
    scores: dict[str, float] = {}
    for item in raw:
        value = item.get("value") if isinstance(item, dict) else None
        if not isinstance(value, str) or value not in options or value in scores:
            raise ResponseError("Invalid or duplicate OpenAI Decisions choice value.")
        scores[value] = probability(item.get("probability"))
    if len(scores) != len(options) or not math.isclose(sum(scores.values()), 1, abs_tol=1e-5):
        raise ResponseError("Incomplete or unnormalized OpenAI Decisions choice distribution.")
    return scores
