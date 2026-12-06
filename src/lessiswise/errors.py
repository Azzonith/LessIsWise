"""Typed errors that never include source text or credentials."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .models import ProviderUsage


class LessIsWiseError(Exception):
    """Base class for public errors."""


class ConfigurationError(LessIsWiseError, ValueError):
    """Invalid configuration; no provider call should be attempted."""


class ValidationError(LessIsWiseError, ValueError):
    """Invalid caller input."""


class InvariantError(LessIsWiseError):
    """A proposed edit failed structural validation."""


class ResponseError(LessIsWiseError):
    """A provider response did not satisfy the decision contract."""

    usage: ProviderUsage | None = None


class ProviderError(LessIsWiseError):
    """Transport failure with retry metadata, but no response body."""

    def __init__(
        self,
        code: str,
        *,
        retryable: bool = False,
        retry_after: float | None = None,
        billing_unknown: bool = True,
        usage: ProviderUsage | None = None,
    ) -> None:
        super().__init__(code)
        self.code = code
        self.retryable = retryable
        self.retry_after = retry_after
        self.billing_unknown = billing_unknown
        self.usage = usage
