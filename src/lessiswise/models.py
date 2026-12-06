"""Immutable records shared by the engine and provider integrations."""

from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields, is_dataclass
from decimal import Decimal
from enum import StrEnum
from hashlib import sha256
from typing import Any, Literal

from .errors import ConfigurationError, ResponseError, ValidationError

type Mode = Literal["preserve_facts", "task_focused"]
type PredicateKind = Literal["filler", "information", "relevance"]


def text_hash(text: str) -> str:
    return sha256(text.encode("utf-8", errors="surrogatepass")).hexdigest()


@dataclass(frozen=True, slots=True, order=True)
class SourceRange:
    start: int
    end: int

    def __post_init__(self) -> None:
        if type(self.start) is not int or type(self.end) is not int:
            raise ValidationError("Source offsets must be integers.")
        if self.start < 0 or self.end <= self.start:
            raise ValidationError("A source range must satisfy 0 <= start < end.")


def merge_ranges(ranges: tuple[SourceRange, ...], length: int) -> tuple[SourceRange, ...]:
    merged: list[SourceRange] = []
    for item in sorted(ranges):
        if item.end > length:
            raise ValidationError("A protected range extends past the input.")
        if merged and item.start <= merged[-1].end:
            merged[-1] = SourceRange(merged[-1].start, max(item.end, merged[-1].end))
        else:
            merged.append(item)
    return tuple(merged)


@dataclass(frozen=True, slots=True)
class Unit:
    id: str
    source: SourceRange
    block: int
    kind: str = "sentence"
    protections: tuple[str, ...] = ()

    @property
    def eligible(self) -> bool:
        return not self.protections


@dataclass(frozen=True, slots=True)
class Question:
    name: str
    unit_id: str
    kind: PredicateKind
    instructions: str
    options: tuple[str, ...] = ()
    option_index: int | None = None

    def __post_init__(self) -> None:
        if self.options:
            if (
                not 2 <= len(self.options) <= 26
                or any(not isinstance(v, str) or not v.strip() for v in self.options)
                or len(set(self.options)) != len(self.options)
                or type(self.option_index) is not int
                or not 0 <= self.option_index < len(self.options)
            ):
                raise ConfigurationError("Invalid categorical decision readout.")
        elif self.option_index is not None:
            raise ConfigurationError("A categorical readout requires options.")


@dataclass(frozen=True, slots=True)
class DecisionRequest:
    state: str
    questions: tuple[Question, ...]
    shared_edit_context: bool = False


@dataclass(frozen=True, slots=True)
class ProviderCapabilities:
    max_request_tokens: int = 64_000
    max_context_tokens: int = 32_000
    max_questions: int = 400
    framing_tokens: int = 256
    supports_choice_readout: bool = False
    supports_shared_scoring: bool = False
    # An individual edit may still use the normal request and context limits.
    preferred_word_batch_tokens: int | None = None
    supports_word_candidate_ranking: bool = False
    supports_passage_selection: bool = False
    preferred_passage_guard_batch_tokens: int | None = None
    max_concurrency: int = 1

    def __post_init__(self) -> None:
        if (
            type(self.supports_choice_readout) is not bool
            or type(self.supports_shared_scoring) is not bool
            or type(self.supports_word_candidate_ranking) is not bool
            or type(self.supports_passage_selection) is not bool
        ):
            raise ConfigurationError("Invalid categorical provider capability.")
        if self.supports_word_candidate_ranking and not self.supports_choice_readout:
            raise ConfigurationError("Word candidate ranking needs categorical readouts.")
        for name, value in asdict(self).items():
            if name in (
                "supports_choice_readout",
                "supports_shared_scoring",
                "supports_word_candidate_ranking",
                "supports_passage_selection",
            ):
                continue
            if (
                name in ("preferred_word_batch_tokens", "preferred_passage_guard_batch_tokens")
                and value is None
            ):
                continue
            if type(value) is not int or value < (0 if name == "framing_tokens" else 1):
                raise ConfigurationError(f"Invalid provider capability: {name}.")


@dataclass(frozen=True, slots=True)
class ProviderUsage:
    input_tokens: int | None = None
    output_tokens: int | None = None
    cached_tokens: int = 0
    cache_write_tokens: int = 0
    request_id: str | None = None
    model_evaluations: int | None = None
    decision_slots: int | None = None

    def __post_init__(self) -> None:
        for value in (self.model_evaluations, self.decision_slots):
            if value is not None and (type(value) is not int or value < 0):
                raise ResponseError("Invalid provider evaluation usage.")
        for name in ("input_tokens", "output_tokens", "cached_tokens", "cache_write_tokens"):
            value = getattr(self, name)
            if value is None and name in ("input_tokens", "output_tokens"):
                continue
            if type(value) is not int or value < 0:
                raise ResponseError("Invalid provider token usage.")
        if self.input_tokens is not None and (
            self.cached_tokens + self.cache_write_tokens > self.input_tokens
        ):
            raise ResponseError("Provider cache categories exceed input usage.")


@dataclass(frozen=True, slots=True)
class DecisionResponse:
    answers: Mapping[str, float]
    model: str
    usage: ProviderUsage = ProviderUsage()


@dataclass(frozen=True, slots=True)
class PriceSchedule:
    input_per_million: Decimal
    output_per_million: Decimal = Decimal("0")
    cached_input_per_million: Decimal | None = None
    cache_write_per_million: Decimal | None = None
    as_of: str = ""

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if field.name != "as_of" and value is not None:
                if not isinstance(value, Decimal) or not value.is_finite() or value < 0:
                    raise ConfigurationError("Prices must be finite, nonnegative Decimal values.")


@dataclass(frozen=True, slots=True)
class ExecutionLimits:
    max_provider_requests: int = 16
    max_attempts_per_batch: int = 2
    timeout_seconds: float = 20.0
    deadline_seconds: float = 60.0
    max_response_bytes: int = 2_000_000
    max_estimated_cost_usd: Decimal | None = None

    def __post_init__(self) -> None:
        import math

        for name in ("max_provider_requests", "max_attempts_per_batch", "max_response_bytes"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ConfigurationError(f"{name} must be a positive integer.")
        for value in (self.timeout_seconds, self.deadline_seconds):
            if not math.isfinite(value) or value <= 0:
                raise ConfigurationError("Timeouts must be positive and finite.")
        if self.max_estimated_cost_usd is not None:
            if (
                not isinstance(self.max_estimated_cost_usd, Decimal)
                or not self.max_estimated_cost_usd.is_finite()
                or self.max_estimated_cost_usd < 0
            ):
                raise ConfigurationError("Estimated cost limit must be a nonnegative Decimal.")


class Status(StrEnum):
    PRUNED = "pruned"
    UNCHANGED = "unchanged"
    SKIPPED = "skipped"
    FALLBACK = "fallback"


@dataclass(frozen=True, slots=True)
class SpanDecision:
    unit_id: str
    source: SourceRange
    keep: bool
    reason: str
    probabilities: tuple[tuple[str, float], ...] = ()


@dataclass(frozen=True, slots=True)
class SourceMapEntry:
    output: SourceRange
    source: SourceRange | None


@dataclass(frozen=True, slots=True)
class Plan:
    units: tuple[Unit, ...]
    protected_ranges: tuple[SourceRange, ...]
    requests: tuple[DecisionRequest, ...]
    estimated_input_tokens: tuple[int, ...]
    skip_reason: str | None = None
    estimated_cost_usd: Decimal | None = None
    estimate_basis: str = "heuristic_utf8_bytes_divided_by_2_plus_framing"
    reserved_requests: int = 0
    reserved_input_tokens: int = 0
    reserved_output_tokens: int = 0
    deferred_stages: tuple[str, ...] = ()

    def to_dict(self, *, include_state: bool = False) -> dict[str, Any]:
        result: dict[str, Any] = to_jsonable(self)
        if not include_state:
            for request in result["requests"]:
                del request["state"]
        return result


@dataclass(frozen=True, slots=True)
class PruneStats:
    input_chars: int
    output_chars: int
    input_tokens: int | None
    output_tokens: int | None
    token_basis: str
    attempts: int
    elapsed_seconds: float
    provider_seconds: float
    usage: tuple[ProviderUsage, ...]

    @property
    def character_reduction(self) -> float:
        return 1 - self.output_chars / self.input_chars if self.input_chars else 0.0

    @property
    def token_reduction(self) -> float | None:
        if self.input_tokens is None or self.output_tokens is None:
            return None
        return 1 - self.output_tokens / self.input_tokens if self.input_tokens else 0.0


@dataclass(frozen=True, slots=True)
class CostReport:
    pruning_usd: Decimal | None
    known_pruning_usd: Decimal
    complete: bool
    estimated_net_input_saving_usd: Decimal | None = None
    estimated_plan_usd: Decimal | None = None


@dataclass(frozen=True, slots=True)
class PruneResult:
    text: str
    status: Status
    reason: str
    decisions: tuple[SpanDecision, ...]
    source_map: tuple[SourceMapEntry, ...]
    stats: PruneStats
    cost: CostReport
    provenance: Mapping[str, Any]
    warnings: tuple[str, ...] = ()

    def to_dict(self, *, include_text: bool = True) -> dict[str, Any]:
        result: dict[str, Any] = to_jsonable(self)
        result["stats"]["character_reduction"] = self.stats.character_reduction
        result["stats"]["token_reduction"] = self.stats.token_reduction
        if not include_text:
            del result["text"]
        return result


def to_jsonable(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return {field.name: to_jsonable(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, Mapping):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, StrEnum):
        return value.value
    return value
