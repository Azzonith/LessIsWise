"""OpenAI Decisions wire adapter."""

from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING, Any

from ..errors import ConfigurationError, ResponseError
from ..models import (
    DecisionRequest,
    DecisionResponse,
    ProviderCapabilities,
    ProviderUsage,
    Question,
)
from ._openai import OpenAIProvider
from .remote import probability
from .shared import format_shared_questions

if TYPE_CHECKING:
    from contextlib import AbstractAsyncContextManager, AbstractContextManager

    from openai import APIResponse, AsyncAPIResponse
    from openai.types import DecisionCreateParams
    from openai.types.decision_create_params import Question as SDKQuestion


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


class OpenAIDecisionsProvider(OpenAIProvider):
    endpoint = "decisions"
    default_url = "https://api.openai.com/v1/decisions"
    # Conservative local token budget; 400 questions is the documented API limit.
    capabilities = ProviderCapabilities(
        32_000,
        32_000,
        400,
        supports_choice_readout=True,
        supports_shared_scoring=True,
        supports_word_candidate_ranking=True,
    )

    def _stream_response(
        self, request: DecisionRequest, timeout: float
    ) -> AbstractContextManager[APIResponse[Any]]:
        return self._openai_client().decisions.with_streaming_response.create(
            **self.payload(request), timeout=timeout
        )

    def _astream_response(
        self, request: DecisionRequest, timeout: float
    ) -> AbstractAsyncContextManager[AsyncAPIResponse[Any]]:
        return self._async_openai_client().decisions.with_streaming_response.create(
            **self.payload(request), timeout=timeout
        )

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
        from ..planning import estimated_tokens, request_tokens

        framing = self.capabilities.framing_tokens
        if not request.shared_edit_context:
            return request_tokens(request, framing)
        return estimated_tokens(json.dumps(self.payload(request), ensure_ascii=False)) + framing

    def payload(self, request: DecisionRequest) -> DecisionCreateParams:
        context, groups = self._request_parts(request)
        questions: list[SDKQuestion] = []
        for name, (instructions, group) in groups.items():
            question = group[0]
            if question.options:
                questions.append(
                    {
                        "name": name,
                        "instructions": instructions,
                        "type": "choice",
                        "choices": [{"value": option} for option in question.options],
                    }
                )
            else:
                questions.append({"name": name, "instructions": instructions, "type": "predicate"})
        return {"model": self.model, "input": context, "questions": questions}

    def parse(
        self, data: dict[str, Any], usage: ProviderUsage, request: DecisionRequest | None = None
    ) -> DecisionResponse:
        raw = data.get("answers")
        model = data.get("model")
        if not isinstance(raw, list) or not isinstance(model, str) or not model:
            raise ResponseError("Invalid OpenAI Decisions response envelope.")
        groups = self._request_parts(request)[1] if request is not None else None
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
            group = groups[name][1] if groups is not None else []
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
