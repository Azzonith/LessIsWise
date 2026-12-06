"""Local Flash runtime and adapter shared with the benchmark harness."""

import json
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from functools import lru_cache
from importlib import import_module
from pathlib import Path
from typing import Any, Protocol, Self

from ..errors import ConfigurationError
from ..models import (
    DecisionRequest,
    DecisionResponse,
    ProviderCapabilities,
    ProviderUsage,
    Question,
)
from .shared import format_shared_questions


class FlashEngine(Protocol):
    last_profile: dict[str, Any]

    def score_joint(
        self, context: str, questions: list[dict[str, Any]]
    ) -> tuple[list[list[float]], int]: ...


class FlashScoringProvider[Engine: FlashEngine]:
    name: str
    model: str
    pricing = None
    capabilities = ProviderCapabilities(
        32768, 32768, 256, supports_choice_readout=True, supports_shared_scoring=True
    )

    def __init__(self, native: Engine, *, shared_policy: dict[str, Any] | None = None) -> None:
        self.native = native
        self.calls: list[dict[str, Any]] = []
        self.shared_policy = shared_policy

    def wire(self, request: DecisionRequest) -> tuple[dict[str, Any], list[tuple[str, int, int]]]:
        if request.shared_edit_context or _is_legacy_shared_state(request.state):
            wire, readouts = format_shared_questions(
                request, max_questions=self.capabilities.max_questions
            )
            categorical = {
                slot
                for question, (_, slot, _) in zip(request.questions, readouts, strict=True)
                if question.options
            }
            for index, question in enumerate(wire["questions"]):
                question["categorical"] = index in categorical
            if self.shared_policy is not None and any(
                q.instructions.startswith("Using the supplied cleanup policy,")
                for q in request.questions
            ):
                wire["context"] = (
                    "Cleanup policy (use this policy to judge retention):\n"
                    + json.dumps(self.shared_policy, ensure_ascii=False)
                    + "\n\n"
                    + wire["context"]
                )
            return wire, readouts
        if not 1 <= len(request.questions) <= self.capabilities.max_questions:
            raise ConfigurationError("Shared request exceeds the configured question batch size.")
        slots: list[dict[str, Any]] = []
        direct_readouts: list[tuple[str, int, int]] = []
        seen: dict[tuple[str, str, tuple[str, ...]], int] = {}
        for question in request.questions:
            options = question.options or ("no", "yes")
            key = (question.unit_id, question.instructions, options)
            if key not in seen:
                seen[key] = len(slots)
                slots.append(
                    {
                        "id": f"slot{len(slots)}",
                        "instructions": question.instructions,
                        "options": list(options),
                        "categorical": bool(question.options),
                        "temperature": None,
                    }
                )
            option_index = question.option_index if question.options else 1
            assert option_index is not None
            direct_readouts.append((question.name, seen[key], option_index))
        return {"context": request.state, "questions": slots}, direct_readouts

    def evaluate(
        self, request: DecisionRequest, *, timeout: float, max_response_bytes: int
    ) -> DecisionResponse:
        wire, readouts = self.wire(request)
        vectors, tokens = self.native.score_joint(wire["context"], wire["questions"])
        self.calls.append(dict(self.native.last_profile))
        return DecisionResponse(
            {name: vectors[slot][index] for name, slot, index in readouts},
            self.model,
            ProviderUsage(
                tokens,
                0,
                model_evaluations=self.native.last_profile["decode_calls"],
                decision_slots=len(vectors),
            ),
        )


class FlashV13Isolated:
    """Use Perplexity's attention mask and recurrent state forks for every scoring round."""

    @classmethod
    def from_checkpoint(cls, checkpoint: Path, *, device: str = "cuda") -> Self:
        """Load the BF16 checkpoint and its source into a GPU process."""
        if not (checkpoint / "model.safetensors.index.json").is_file():
            raise ConfigurationError("Choose the Flash v1.3 checkpoint directory.")
        if not (checkpoint / "source/src/pplx_decider").is_dir():
            raise ConfigurationError("Install the upstream model code in the Flash checkpoint.")
        try:
            return cls(checkpoint=checkpoint, device=device, fast="fused")
        except ImportError:
            raise ConfigurationError(
                "Install the Flash v1.3 GPU runtime in the server's Python environment."
            ) from None

    def __init__(self, *, checkpoint: Path, device: str = "cuda", fast: str | None = None) -> None:
        torch = import_module("torch")
        selected_device = torch.device(device)
        if selected_device.type == "cuda" and selected_device.index is not None:
            torch.cuda.set_device(selected_device)
        sys.path.insert(0, str(checkpoint / "source/src"))
        try:
            upstream = import_module("pplx_decider")
        finally:
            sys.path.pop(0)

        self.length_error = upstream.LengthError
        self.decider = upstream.Decider.from_pretrained(
            checkpoint,
            device=device,
            mode="isolated",
            fast=upstream.FastOptions(compile="layer" if fast == "compiled" else None)
            if fast
            else False,
            locate=False,
        )
        if fast == "fused":
            from ._flash_conv import isolated_depthwise_conv

            self.set_convolution(isolated_depthwise_conv)
        self.quantization = "BF16"
        self.last_profile: dict[str, Any] = {}

    @property
    def model(self) -> str:
        return f"pplx-decider-flash-v1.3-{self.quantization}-isolated"

    def set_convolution(self, operation: Callable[..., Any]) -> None:
        packed = import_module("pplx_decider.fast")._PACK

        def convolution(values: Any, weights: Any, _positions: Any) -> Any:
            return operation(values, weights, packed["iso"]["prev"])

        self.decider.fast.conv = convolution

    @staticmethod
    def question(instructions: str, options: tuple[str, ...] | None) -> dict[str, Any]:
        if options is None:
            return {"instructions": instructions, "type": "noul"}
        return {"instructions": instructions, "type": "choice", "criteria": dict.fromkeys(options)}

    @classmethod
    def request(cls, context: str, questions: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "state": context,
            "questions": {
                str(index): cls.question(
                    q["instructions"], tuple(q["options"]) if q["categorical"] else None
                )
                for index, q in enumerate(questions)
            },
        }

    def estimate_tokens(self, context: str, questions: list[dict[str, Any]]) -> int:
        try:
            chunks = self.decider.encoder.plan(
                self.request(context, questions), self.decider.max_length, "isolated"
            )
        except self.length_error as error:
            raise ConfigurationError("Flash v1.3 question exceeds the isolated context.") from error
        return sum(chunk.length for chunk in chunks)

    @contextmanager
    def trace_batches(self) -> Iterator[list[dict[str, Any]]]:
        """Measure forwards while this caller has exclusive use of the Flash engine."""
        torch = import_module("torch")
        runner = self.decider.fast
        device = self.decider.device
        batches: list[dict[str, Any]] = []
        forward = runner.forward

        def traced(chunks: list[Any]) -> Any:
            started = time.perf_counter()
            result = forward(chunks)
            # The publisher's forward copies its logits back to the CPU before returning.
            batches.append(
                {
                    "seconds": time.perf_counter() - started,
                    "sequence_tokens": [chunk.length for chunk in chunks],
                    "state_tokens": [chunk.segments[0] for chunk in chunks],
                    "allocated_bytes": torch.cuda.memory_allocated(device),
                    "reserved_bytes": torch.cuda.memory_reserved(device),
                }
            )
            return result

        runner.forward = traced
        try:
            yield batches
        finally:
            runner.forward = forward

    def score_joint(
        self, context: str, questions: list[dict[str, Any]]
    ) -> tuple[list[list[float]], int]:
        started = time.perf_counter()
        try:
            result = self.decider.decide(self.request(context, questions))
        except self.length_error as error:
            raise ConfigurationError("Flash v1.3 question exceeds the isolated context.") from error
        vectors = []
        for index, question in enumerate(questions):
            answer = result["answers"][str(index)]
            if question["categorical"]:
                vectors.append([answer["probabilities"][option] for option in question["options"]])
            else:
                probability = answer["noul"]
                vectors.append([1 - probability, probability])
        tokens: int = result["usage"]["input_tokens"]
        self.last_profile = {
            "seconds": time.perf_counter() - started,
            "input_tokens": tokens,
            "decision_slots": len(questions),
            "decode_calls": result["usage"]["sequences"],
            "question_grouping": "isolated-shared-state",
        }
        return vectors, tokens

    def close(self) -> None:
        self.decider = None


class FlashV13IsolatedProvider(FlashScoringProvider[FlashV13Isolated]):
    name = "pplx-flash-isolated"

    def __init__(
        self, native: FlashV13Isolated, *, shared_policy: dict[str, Any] | None = None
    ) -> None:
        self.model = native.model
        super().__init__(native, shared_policy=shared_policy)
        if (limit := native.decider.max_length) is not None:
            self.capabilities = replace(
                self.capabilities,
                max_context_tokens=min(limit, self.capabilities.max_context_tokens),
                max_request_tokens=min(limit, self.capabilities.max_request_tokens),
            )
        self._trace_timings = False
        encoder = native.decider.encoder

        @lru_cache(maxsize=8)
        def context_tokens(context: str) -> int:
            return len(encoder.context({"state": context}).input_ids)

        @lru_cache(maxsize=512)
        def question_tokens(instructions: str, options: tuple[str, ...] | None) -> int:
            return len(encoder.question_ids(native.question(instructions, options)))

        self._context_tokens = context_tokens
        self._question_tokens = question_tokens

    @classmethod
    def for_cleanup(
        cls,
        native: FlashV13Isolated,
        *,
        guard_batch_tokens: int | None = 8192,
        word_batch_tokens: int | None = 8192,
    ) -> Self:
        provider = cls(native)
        provider.capabilities = replace(
            provider.capabilities,
            preferred_passage_guard_batch_tokens=guard_batch_tokens,
            preferred_word_batch_tokens=word_batch_tokens,
            supports_word_candidate_ranking=True,
        )
        return provider

    def enable_timings(self) -> None:
        self._trace_timings = True

    def set_guard_batch_tokens(self, tokens: int) -> None:
        self.capabilities = replace(self.capabilities, preferred_passage_guard_batch_tokens=tokens)

    def timings(self) -> list[dict[str, Any]]:
        return self.calls

    def evaluate(
        self, request: DecisionRequest, *, timeout: float, max_response_bytes: int
    ) -> DecisionResponse:
        if not self._trace_timings:
            return super().evaluate(request, timeout=timeout, max_response_bytes=max_response_bytes)
        with self.native.trace_batches() as batches:
            response = super().evaluate(
                request, timeout=timeout, max_response_bytes=max_response_bytes
            )
        self.calls[-1]["batches"] = batches
        self.calls[-1]["readouts_by_stage"] = dict(Counter(_phase(q) for q in request.questions))
        return response

    def estimate_request_tokens(self, request: DecisionRequest) -> int:
        wire, _ = self.wire(request)
        context, questions = wire["context"], wire["questions"]
        # Protocol v4 tokenizes state and questions independently before joining them.
        context_length = self._context_tokens(context)
        question_lengths = [
            self._question_tokens(
                q["instructions"], tuple(q["options"]) if q["categorical"] else None
            )
            for q in questions
        ]
        total = context_length + sum(question_lengths)
        limit = self.native.decider.max_length
        if (
            limit is not None
            and total > limit
            and context_length + max(question_lengths, default=0) <= limit
        ):
            # The publisher's splitting policy repeats the state in every resulting sequence.
            return self.native.estimate_tokens(context, questions)
        return total

    def close(self) -> None:
        self._context_tokens.cache_clear()
        self._question_tokens.cache_clear()


def _is_legacy_shared_state(state: str) -> bool:
    if not state.startswith("{"):
        return False
    try:
        parsed = json.loads(state)
    except ValueError:
        return False
    return (
        isinstance(parsed, dict)
        and isinstance(parsed.get("original"), str)
        and isinstance(parsed.get("edits"), list)
    )


def _phase(question: Question) -> str:
    unit = question.unit_id
    if unit == "material_check":
        return "final_review"
    if unit.startswith("review"):
        return "word_review"
    if unit.startswith("g"):
        return "word_ranking"
    if unit.startswith("e"):
        return "word_scoring"
    if question.name.rsplit(".", 1)[-1] in ("information", "author_intent", "keep_confirmation"):
        return "passage_preservation"
    return "passage_classification"
