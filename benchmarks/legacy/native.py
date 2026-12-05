"""Shared source prefix and isolated exact option readouts via a loopback worker."""

import asyncio
import json
import math
import time
from typing import Any

from lessiswise.errors import ConfigurationError, ProviderError, ResponseError
from lessiswise.models import DecisionRequest, DecisionResponse, ProviderCapabilities, ProviderUsage
from lessiswise.providers.remote import probability
from lessiswise.providers.shared import format_shared_questions

from .llama_cpp import LlamaCppProvider


class NativeSlotsProvider(LlamaCppProvider):
    name = "local-shared"
    default_url = "http://127.0.0.1:8090"

    def __init__(self, *, max_questions: int = 256, **kwargs: Any) -> None:
        kwargs.setdefault("model", "liw-decider-4b-shared")
        kwargs.setdefault("base_url", self.default_url)
        kwargs.setdefault("temperature", 2.795)
        kwargs.setdefault("choice_temperature", 2.098)
        super().__init__(max_questions=min(max_questions, 64), **kwargs)
        if type(max_questions) is not int or not 1 <= max_questions <= 256:
            raise ConfigurationError("Native shared question limit must be 1..256.")
        self.url = self.base_url + "/score"
        self.capabilities = ProviderCapabilities(
            self.capabilities.max_context_tokens,
            self.capabilities.max_context_tokens,
            max_questions,
            supports_choice_readout=True,
            supports_shared_scoring=True,
        )

    def _check_props(self, body: bytes) -> dict[str, Any]:
        result = super()._check_props(body)
        data = self._json(body)
        if (
            data.get("backend") != "native-slots-isolated-b11669"
            or data.get("max_slots", 0) < self.capabilities.max_questions
        ):
            raise ResponseError("Native worker does not support the configured slot protocol.")
        return result | {"backend": "native-slots-isolated-b11669"}

    def _wire(self, request: DecisionRequest) -> tuple[dict[str, Any], list[tuple[str, int, int]]]:
        wire, readouts = format_shared_questions(
            request,
            max_questions=self.capabilities.max_questions,
            temperature=self.temperature,
            choice_temperature=self.choice_temperature,
        )
        return {"model": self.model, **wire}, readouts

    def payload(self, request: DecisionRequest) -> dict[str, Any]:
        return self._wire(request)[0]

    def estimate_request_tokens(self, request: DecisionRequest) -> int:
        wire = self.payload(request)
        return math.ceil(len(json.dumps(wire, ensure_ascii=False).encode()) / 2) + 256

    def _parse_shared(self, body: bytes, request: DecisionRequest) -> DecisionResponse:
        data = self._json(body)
        wire, readouts = self._wire(request)
        if not isinstance(data, dict) or data.get("model") != self.model:
            raise ResponseError("Shared worker returned a different model.")
        answers, usage = data.get("answers"), data.get("usage")
        expected = {q["id"] for q in wire["questions"]}
        if not isinstance(answers, dict) or set(answers) != expected or not isinstance(usage, dict):
            raise ResponseError("Shared worker returned unusable slot answers.")
        vectors = []
        for q in wire["questions"]:
            values = answers[q["id"]]
            if not isinstance(values, list) or len(values) != len(q["options"]):
                raise ResponseError("Shared option distribution has an invalid shape.")
            values = [probability(v) for v in values]
            if not math.isclose(sum(values), 1, abs_tol=1e-5):
                raise ResponseError("Shared option probabilities are not normalized.")
            vectors.append(values)
        if (
            type(usage.get("input_tokens")) is not int
            or usage["input_tokens"] < 0
            or any(
                type(usage.get(key)) is not int
                for key in ("output_tokens", "model_evaluations", "decision_slots")
            )
            or usage.get("output_tokens") != 0
            or not 2 <= usage.get("model_evaluations", 0) <= len(vectors) + 1
            or usage.get("decision_slots") != len(vectors)
        ):
            raise ResponseError("Shared worker returned invalid usage.")
        return DecisionResponse(
            {name: vectors[slot][index] for name, slot, index in readouts},
            self.model,
            ProviderUsage(
                usage["input_tokens"],
                0,
                model_evaluations=usage["model_evaluations"],
                decision_slots=len(vectors),
            ),
        )

    def evaluate(
        self, request: DecisionRequest, *, timeout: float, max_response_bytes: int
    ) -> DecisionResponse:
        started = time.monotonic()
        self.check(timeout=timeout, max_response_bytes=max_response_bytes)
        body, _ = self._request(
            "POST",
            self.url,
            self.payload(request),
            max(0.001, timeout - (time.monotonic() - started)),
            max_response_bytes,
        )
        return self._parse_shared(body, request)

    async def aevaluate(
        self, request: DecisionRequest, *, timeout: float, max_response_bytes: int
    ) -> DecisionResponse:
        try:
            async with asyncio.timeout(timeout):
                await self.acheck(timeout=timeout, max_response_bytes=max_response_bytes)
                body, _ = await self._arequest(
                    "POST", self.url, self.payload(request), timeout, max_response_bytes
                )
                return self._parse_shared(body, request)
        except TimeoutError:
            raise ProviderError("request_timeout", retryable=True) from None
