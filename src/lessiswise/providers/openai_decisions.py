"""OpenAI Decisions wire adapter."""

from __future__ import annotations

import asyncio
import json
import math
import time
from collections.abc import Iterator
from contextlib import contextmanager
from importlib.util import find_spec
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from ..errors import ConfigurationError, ProviderError, ResponseError
from ..models import (
    DecisionRequest,
    DecisionResponse,
    ProviderCapabilities,
    ProviderUsage,
    Question,
)
from .remote import BoundedResponseBody, RemoteProvider, probability
from .shared import format_shared_questions

if TYPE_CHECKING:
    import httpx2
    from openai import AsyncOpenAI, OpenAI
    from openai.types import DecisionCreateParams
    from openai.types.decision_create_params import Question as SDKQuestion


def _check_response_status(response: httpx2.Response) -> None:
    # Check status at the headers so the SDK never buffers a rejected response body.
    RemoteProvider._check_status(response.status_code, response.headers.get("retry-after"))


async def _acheck_response_status(response: httpx2.Response) -> None:
    _check_response_status(response)


@contextmanager
def _sdk_errors() -> Iterator[None]:
    import httpx2
    from openai import APIConnectionError, APIStatusError, APITimeoutError

    try:
        yield
    except APIStatusError as error:
        try:
            _check_response_status(error.response)
        except ProviderError as failure:
            raise failure from None
        raise ProviderError("transport_error", retryable=True) from None
    except APITimeoutError, httpx2.TimeoutException, TimeoutError:
        raise ProviderError("request_timeout", retryable=True) from None
    except httpx2.InvalidURL:
        raise ConfigurationError("Invalid provider endpoint URL.") from None
    except APIConnectionError, httpx2.HTTPError:
        raise ProviderError("transport_error", retryable=True) from None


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
    capabilities = ProviderCapabilities(
        32_000,
        32_000,
        400,
        supports_choice_readout=True,
        supports_shared_scoring=True,
        preferred_word_batch_tokens=8192,
        supports_word_candidate_ranking=True,
        preferred_passage_guard_batch_tokens=8192,
    )

    def __init__(self, *, model: str = "gpt-6-luna", **kwargs: Any) -> None:
        if model != "gpt-6-luna":
            raise ConfigurationError("This Decisions adapter currently supports gpt-6-luna.")
        super().__init__(model=model, **kwargs)
        parsed = urlsplit(self.url)
        self._sdk_base_url = (
            self.url.removesuffix("/decisions") + "/"
            if parsed.path.endswith("/decisions")
            and not parsed.query
            and self.url.endswith("/decisions")
            else None
        )
        self._sdk_client: OpenAI | None = None
        self._sdk_async_client: AsyncOpenAI | None = None

    def check(self, *, timeout: float) -> dict[str, Any]:
        """Check local configuration without issuing an API request."""
        self._headers()
        dependency = "openai" if self._sdk_base_url and self._owns_client else "httpx"
        if find_spec(dependency) is None:
            raise ConfigurationError("Install lessiswise[remote] for OpenAI Decisions.")
        return {"model": self.model}

    def _openai_client(self) -> OpenAI:
        if self._sdk_client is None:
            self._headers()
            try:
                from openai import DefaultHttpxClient, OpenAI
            except ImportError:
                raise ConfigurationError(
                    "Install lessiswise[remote] for OpenAI Decisions."
                ) from None
            self._sdk_client = OpenAI(
                api_key=self.api_key,
                base_url=self._sdk_base_url,
                max_retries=0,
                http_client=DefaultHttpxClient(
                    follow_redirects=False,
                    trust_env=False,
                    event_hooks={"response": [_check_response_status]},
                ),
            )
        return self._sdk_client

    def _async_openai_client(self) -> AsyncOpenAI:
        if self._sdk_async_client is None:
            self._headers()
            try:
                from openai import AsyncOpenAI, DefaultAsyncHttpxClient
            except ImportError:
                raise ConfigurationError(
                    "Install lessiswise[remote] for OpenAI Decisions."
                ) from None
            self._sdk_async_client = AsyncOpenAI(
                api_key=self.api_key,
                base_url=self._sdk_base_url,
                max_retries=0,
                http_client=DefaultAsyncHttpxClient(
                    follow_redirects=False,
                    trust_env=False,
                    event_hooks={"response": [_acheck_response_status]},
                ),
            )
        return self._sdk_async_client

    def evaluate(
        self, request: DecisionRequest, *, timeout: float, max_response_bytes: int
    ) -> DecisionResponse:
        if self._sdk_base_url is None or not self._owns_client:
            return super().evaluate(request, timeout=timeout, max_response_bytes=max_response_bytes)
        client = self._openai_client()
        body = BoundedResponseBody(max_response_bytes, deadline=time.monotonic() + timeout)
        with (
            _sdk_errors(),
            client.decisions.with_streaming_response.create(
                **self.payload(request), timeout=timeout
            ) as response,
        ):
            for chunk in response.iter_bytes():
                body.append(chunk)
            return self._decode(body.finish(), response.request_id, request)

    async def aevaluate(
        self, request: DecisionRequest, *, timeout: float, max_response_bytes: int
    ) -> DecisionResponse:
        if self._sdk_base_url is None or not self._owns_async_client:
            return await super().aevaluate(
                request, timeout=timeout, max_response_bytes=max_response_bytes
            )
        client = self._async_openai_client()
        body = BoundedResponseBody(max_response_bytes)
        with _sdk_errors():
            async with (
                asyncio.timeout(timeout),
                client.decisions.with_streaming_response.create(
                    **self.payload(request), timeout=timeout
                ) as response,
            ):
                async for chunk in response.iter_bytes():
                    body.append(chunk)
                return self._decode(body.finish(), response.request_id, request)

    def close(self) -> None:
        super().close()
        if self._sdk_client is not None:
            self._sdk_client.close()
            self._sdk_client = None

    async def aclose(self) -> None:
        await super().aclose()
        if self._sdk_async_client is not None:
            await self._sdk_async_client.close()
            self._sdk_async_client = None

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
