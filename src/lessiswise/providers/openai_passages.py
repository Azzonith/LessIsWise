"""OpenAI Responses adapter for selecting the passage IDs that can be removed."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from ..errors import ConfigurationError, ResponseError
from ..models import DecisionRequest, DecisionResponse, ProviderCapabilities, ProviderUsage
from ..passage_selection import REVIEW_QUESTION
from ._openai import OpenAIProvider
from .remote import _unique_object

if TYPE_CHECKING:
    from contextlib import AbstractAsyncContextManager, AbstractContextManager

    from openai import APIResponse, AsyncAPIResponse
    from openai.types.responses.response_create_params import ResponseCreateParamsNonStreaming


class OpenAIPassageProvider(OpenAIProvider):
    """Select whole passages for cleanup without a goal, verification or token target."""

    endpoint = "responses"
    default_url = "https://api.openai.com/v1/responses"
    capabilities = ProviderCapabilities(
        128_000,
        128_000,
        513,
        supports_shared_scoring=True,
        supports_passage_selection=True,
    )

    def payload(self, request: DecisionRequest) -> ResponseCreateParamsNonStreaming:
        if not request.questions or request.questions[0].name != REVIEW_QUESTION:
            raise ConfigurationError("This adapter expects a numbered passage selection request.")
        state = json.loads(request.state)
        return {
            "model": self.model,
            "input": state["input"],
            "instructions": state["instructions"],
            "reasoning": {"effort": "none"},
            "temperature": 0,
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "passage_selection",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "properties": {
                            "review": {"type": "boolean"},
                            "remove": {"type": "array", "items": {"type": "integer"}},
                        },
                        "required": ["review", "remove"],
                        "additionalProperties": False,
                    },
                }
            },
            "max_output_tokens": min(2200, 64 * len(request.questions)),
            "store": False,
            "prompt_cache_options": {"mode": "explicit"},
        }

    def estimate_request_tokens(self, request: DecisionRequest) -> int:
        from ..planning import estimated_tokens

        body = json.dumps(self.payload(request), ensure_ascii=False)
        return estimated_tokens(body) + self.capabilities.framing_tokens

    def _stream_response(
        self, request: DecisionRequest, timeout: float
    ) -> AbstractContextManager[APIResponse[Any]]:
        return self._openai_client().responses.with_streaming_response.create(
            **self.payload(request), timeout=timeout
        )

    def _astream_response(
        self, request: DecisionRequest, timeout: float
    ) -> AbstractAsyncContextManager[AsyncAPIResponse[Any]]:
        return self._async_openai_client().responses.with_streaming_response.create(
            **self.payload(request), timeout=timeout
        )

    def parse(
        self, data: dict[str, Any], usage: ProviderUsage, request: DecisionRequest | None = None
    ) -> DecisionResponse:
        model, output = data.get("model"), data.get("output")
        if (
            request is None
            or data.get("status") != "completed"
            or not isinstance(model, str)
            or not model
            or not isinstance(output, list)
            or len(output) != 1
        ):
            raise ResponseError("OpenAI did not complete passage selection.")
        message = output[0]
        content = message.get("content") if isinstance(message, dict) else None
        if (
            not isinstance(content, list)
            or message.get("type") != "message"
            or message.get("role") != "assistant"
            or message.get("status") != "completed"
            or len(content) != 1
            or not isinstance(content[0], dict)
            or content[0].get("type") != "output_text"
            or not isinstance(content[0].get("text"), str)
        ):
            raise ResponseError("Invalid OpenAI passage selection message.")
        selection = json.loads(content[0]["text"], object_pairs_hook=_unique_object)
        if (
            not isinstance(selection, dict)
            or set(selection) != {"review", "remove"}
            or type(selection["review"]) is not bool
            or not isinstance(selection["remove"], list)
            or any(
                type(number) is not int or not 1 <= number < len(request.questions)
                for number in selection["remove"]
            )
        ):
            raise ResponseError("OpenAI returned invalid passage selections.")
        selected = set(selection["remove"])
        answers = {REVIEW_QUESTION: float(selection["review"])}
        answers.update(
            (question.name, float(number in selected))
            for number, question in enumerate(request.questions[1:], 1)
        )
        return DecisionResponse(answers, model, usage)
