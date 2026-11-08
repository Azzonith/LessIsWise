"""Shared source prefix and isolated exact option readouts via a loopback worker."""

import asyncio
import json
import math
import time
from typing import Any

from ..errors import ConfigurationError, ProviderError, ResponseError
from ..models import DecisionRequest, DecisionResponse, ProviderCapabilities, ProviderUsage
from .llama_cpp import LlamaCppProvider
from .remote import probability


def compact_edit(original: str, edited: str) -> dict[str, Any]:
    """One exact replacement hunk; no approximate diff or inferred deletion."""
    # Prefix/suffix comparisons run in C rather than scanning every character
    # in Python for every growing request estimate. The resulting hunk is exact.
    start, high = 0, min(len(original), len(edited))
    while start < high:
        middle = (start + high + 1) // 2
        if original[:middle] == edited[:middle]:
            start = middle
        else:
            high = middle - 1
    tail, high = 0, min(len(original), len(edited)) - start
    while tail < high:
        middle = (tail + high + 1) // 2
        if original[-middle:] == edited[-middle:]:
            tail = middle
        else:
            high = middle - 1
    end = len(original) - tail
    replacement = edited[start : len(edited) - tail if tail else len(edited)]
    assert original[:start] + replacement + original[end:] == edited
    return {"start": start, "end": end, "deleted": original[start:end], "replacement": replacement}


def edit_excerpt(original: str, edit: dict[str, Any]) -> tuple[str, str]:
    """Exact containing lines before/after a hunk, including multi-line edits."""
    start, end = edit["start"], edit["end"]
    left = original.rfind("\n", 0, start) + 1
    right = original.find("\n", end)
    if right < 0:
        right = len(original)
    return (
        original[left:right],
        original[left:start] + edit["replacement"] + original[end:right],
    )


class NativeSlotsProvider(LlamaCppProvider):
    name = "local-shared"
    default_url = "http://127.0.0.1:8090"

    def __init__(self, *, max_questions: int = 256, **kwargs: Any) -> None:
        kwargs.setdefault("model", "lesswise-decider-4b-shared")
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
        if not 1 <= len(request.questions) <= self.capabilities.max_questions:
            raise ConfigurationError("Shared request exceeds the configured question batch size.")
        state = self._json(request.state.encode())
        if not isinstance(state, dict) or not isinstance(state.get("original"), str):
            raise ConfigurationError(
                "Shared scoring requires an indexed original and proposed edits."
            )
        edits = state.get("edits")
        if not isinstance(edits, list):
            raise ConfigurationError("Shared proposed edits are missing.")
        index = {}
        for entry in edits:
            if (
                not isinstance(entry, dict)
                or not isinstance(entry.get("id"), str)
                or entry["id"] in index
                or not isinstance(entry.get("after"), str)
                or not isinstance(entry.get("parent_passage", ""), str)
            ):
                raise ConfigurationError("Invalid shared proposed edit.")
            index[entry["id"]] = {
                "id": entry["id"],
                "selected": entry.get("selected", ""),
                "after": entry["after"],
                "parent_passage": entry.get("parent_passage", ""),
            }
        stripped = [
            q.instructions.removeprefix(f"For the proposed edit with id {q.unit_id}, ")
            for q in request.questions
        ]
        # Keep the source readable and the actual policy in each question.
        # Passage decisions need no collection of hypothetical deleted documents.
        context = "Original message:\n" + state["original"]
        passage_roles = all(entry.get("assessment") == "passage_role_edit" for entry in edits)
        if not passage_roles:
            if len(edits) == 1:
                context += "\n\nEdited message:\n" + edits[0]["after"]
        if state.get("goal") is not None:
            context += "\n\nUser context:\n" + str(state["goal"])
        slots: list[dict[str, Any]] = []
        readouts = []
        seen = {}
        for q, instructions in zip(request.questions, stripped, strict=True):
            if q.unit_id not in index:
                raise ConfigurationError("A shared question references an unknown edit.")
            options = q.options or ("no", "yes")
            key = (q.unit_id, instructions, options)
            if key not in seen:
                seen[key] = len(slots)
                local_edit = ""
                if not passage_roles and len(edits) > 1:
                    before, after = edit_excerpt(
                        state["original"],
                        compact_edit(state["original"], index[q.unit_id]["after"]),
                    )
                    local_edit = (
                        "\nExact local edit, independently applied to the original. "
                        "All text outside this excerpt stays unchanged.\nBefore: "
                        + json.dumps(before, ensure_ascii=False)
                        + "\nAfter: "
                        + json.dumps(after, ensure_ascii=False)
                    )
                slot_instructions = instructions
                if index[q.unit_id]["parent_passage"]:
                    slot_instructions += "\nEnclosing passage: " + json.dumps(
                        index[q.unit_id]["parent_passage"], ensure_ascii=False
                    )
                slot_instructions += "\nSelected span: " + json.dumps(
                    index[q.unit_id]["selected"], ensure_ascii=False
                )
                slots.append(
                    {
                        "id": f"slot{len(slots)}",
                        "instructions": slot_instructions + local_edit,
                        "options": list(options),
                        "temperature": self.choice_temperature if q.options else self.temperature,
                    }
                )
            option_index = q.option_index if q.options else 1
            assert option_index is not None
            readouts.append((q.name, seen[key], option_index))
        return {"model": self.model, "context": context, "questions": slots}, readouts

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
