"""Explicit target-token and Decimal price accounting."""

from dataclasses import dataclass
from decimal import Decimal
from importlib import import_module
from typing import Protocol

from .errors import ConfigurationError, ValidationError
from .models import PriceSchedule, ProviderUsage

_MILLION = Decimal(1_000_000)


class TokenCounter(Protocol):
    basis: str
    exact: bool

    def count(self, text: str) -> int: ...


@dataclass(frozen=True, slots=True)
class TargetProfile:
    counter: TokenCounter
    input_per_million: Decimal | None = None
    scenario: str = "uncached"

    def __post_init__(self) -> None:
        if self.input_per_million is not None and (
            not isinstance(self.input_per_million, Decimal)
            or not self.input_per_million.is_finite()
            or self.input_per_million < 0
        ):
            raise ConfigurationError("Target input price must be a nonnegative Decimal.")


class TiktokenCounter:
    """Exact for an explicitly selected encoding; no model-name guessing."""

    exact = True

    def __init__(self, encoding: str) -> None:
        try:
            tiktoken = import_module("tiktoken")
        except ImportError:
            raise ConfigurationError("Install lessiswise[tokens] for tiktoken support.") from None
        try:
            self._encoding = tiktoken.get_encoding(encoding)
        except ValueError:
            raise ConfigurationError("Unknown tiktoken encoding.") from None
        self.basis = f"tiktoken:{encoding}"

    def count(self, text: str) -> int:
        return len(self._encoding.encode(text, disallowed_special=()))


def count_tokens(counter: TokenCounter, text: str) -> int:
    count = counter.count(text)
    if type(count) is not int or count < 0:
        raise ValidationError("A token counter must return a nonnegative integer.")
    return count


def usage_cost(usage: ProviderUsage, prices: PriceSchedule | None) -> Decimal | None:
    if prices is None or usage.input_tokens is None:
        return None
    ordinary = usage.input_tokens - usage.cached_tokens - usage.cache_write_tokens
    if ordinary < 0:
        return None
    total = ordinary * prices.input_per_million
    for count, rate in (
        (usage.cached_tokens, prices.cached_input_per_million),
        (usage.cache_write_tokens, prices.cache_write_per_million),
    ):
        if count and rate is None:
            return None
        total += count * (rate or Decimal(0))
    if usage.output_tokens is None and prices.output_per_million:
        return None
    total += (usage.output_tokens or 0) * prices.output_per_million
    return total / _MILLION
