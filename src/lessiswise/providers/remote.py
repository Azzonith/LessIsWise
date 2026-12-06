"""Shared bounded HTTP transport; HTTPX is loaded only during execution."""

from __future__ import annotations

import asyncio
import json
import math
import os
import time
from collections.abc import Mapping
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import TYPE_CHECKING, Any, Self
from urllib.parse import urlsplit

from ..errors import ConfigurationError, ProviderError, ResponseError
from ..models import DecisionRequest, DecisionResponse, PriceSchedule, ProviderUsage

if TYPE_CHECKING:
    import httpx


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _integer(value: Any, *, optional: bool = False) -> int | None:
    if value is None and optional:
        return None
    if type(value) is not int or value < 0:
        raise ResponseError("Invalid provider token usage.")
    return int(value)


def parse_usage(data: dict[str, Any], request_id: str | None) -> ProviderUsage:
    usage = data.get("usage")
    if usage is None:
        return ProviderUsage(request_id=request_id)
    if not isinstance(usage, dict):
        raise ResponseError("Invalid provider usage object.")
    details = usage.get("input_tokens_details") or {}
    if not isinstance(details, dict):
        raise ResponseError("Invalid provider usage details.")
    result = ProviderUsage(
        input_tokens=_integer(usage.get("input_tokens"), optional=True),
        output_tokens=_integer(usage.get("output_tokens"), optional=True),
        cached_tokens=_integer(details.get("cached_tokens", 0)) or 0,
        cache_write_tokens=_integer(details.get("cache_write_tokens", 0)) or 0,
        request_id=request_id,
    )
    if result.input_tokens is not None and (
        result.cached_tokens + result.cache_write_tokens > result.input_tokens
    ):
        raise ResponseError("Provider cache categories exceed total input usage.")
    return result


def probability(value: Any) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ResponseError("Provider returned an invalid probability.")
    return float(value)


class BoundedResponseBody:
    def __init__(self, max_bytes: int, *, deadline: float | None = None) -> None:
        self._data = bytearray()
        self._max_bytes = max_bytes
        self._deadline = deadline

    def append(self, chunk: bytes) -> None:
        if len(self._data) + len(chunk) > self._max_bytes:
            raise ProviderError("response_size_limit")
        if self._deadline is not None and time.monotonic() > self._deadline:
            raise ProviderError("request_timeout", retryable=True)
        self._data.extend(chunk)

    def finish(self) -> bytes:
        return bytes(self._data)


class RemoteProvider:
    name: str
    environment_key: str
    default_url: str
    dependency_extra = "remote"

    def __init__(
        self,
        *,
        model: str,
        api_key: str | None = None,
        url: str | None = None,
        pricing: PriceSchedule | None = None,
        client: httpx.Client | None = None,
        async_client: httpx.AsyncClient | None = None,
    ) -> None:
        if not model.strip():
            raise ConfigurationError("A provider model must be specified.")
        self.model = model
        self.api_key = api_key
        self.url = url or self.default_url
        try:
            parsed = urlsplit(self.url)
            _ = parsed.port
        except ValueError:
            raise ConfigurationError("Invalid provider endpoint URL.") from None
        local_http = parsed.scheme == "http" and parsed.hostname in {
            "localhost",
            "127.0.0.1",
            "::1",
        }
        if (
            not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.fragment
            or not (parsed.scheme == "https" or local_http)
        ):
            raise ConfigurationError("Remote provider URLs must use HTTPS.")
        self.pricing = pricing
        self._client = client
        self._async_client = async_client
        self._owns_client = client is None
        self._owns_async_client = async_client is None

    @classmethod
    def from_env(cls, *, model: str, **kwargs: Any) -> Self:
        key = os.environ.get(cls.environment_key)
        if not key or not key.strip():
            raise ConfigurationError(f"Set {cls.environment_key} or pass an explicit API key.")
        return cls(model=model, api_key=key, **kwargs)

    def payload(self, request: DecisionRequest) -> Mapping[str, Any]:
        raise NotImplementedError

    def parse(
        self, data: dict[str, Any], usage: ProviderUsage, request: DecisionRequest | None = None
    ) -> DecisionResponse:
        raise NotImplementedError

    def _headers(self) -> dict[str, str]:
        if not self.api_key or not self.api_key.strip():
            raise ConfigurationError(f"Missing {self.environment_key}.")
        return {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}

    @staticmethod
    def _check_status(status: int, retry_after: str | None) -> None:
        if 200 <= status < 300:
            return
        delay = None
        if retry_after:
            try:
                delay = float(retry_after)
            except ValueError:
                try:
                    date = parsedate_to_datetime(retry_after)
                    if date.tzinfo is None:
                        date = date.replace(tzinfo=UTC)
                    delay = (date - datetime.now(UTC)).total_seconds()
                except (ValueError, TypeError, OverflowError):
                    pass
        if delay is not None and (not math.isfinite(delay) or delay < 0):
            delay = None
        raise ProviderError(
            f"http_{status}",
            retryable=status in (408, 429, 500, 502, 503, 504),
            retry_after=delay,
            billing_unknown=status >= 500 or status == 408,
        )

    def _decode(
        self, body: bytes, request_id: str | None, request: DecisionRequest
    ) -> DecisionResponse:
        usage: ProviderUsage | None = None
        try:
            data = json.loads(body, object_pairs_hook=_unique_object)
            if not isinstance(data, dict):
                raise ValueError
            usage = parse_usage(data, request_id)
            return self.parse(data, usage, request)
        except ResponseError as error:
            error.usage = usage
            raise
        except (ValueError, TypeError, KeyError, OverflowError):
            malformed = ResponseError("Malformed provider JSON response.")
            malformed.usage = usage
            raise malformed from None

    def evaluate(
        self,
        request: DecisionRequest,
        *,
        timeout: float,
        max_response_bytes: int,
    ) -> DecisionResponse:
        body, request_id = self._request(
            "POST", self.url, self.payload(request), timeout, max_response_bytes
        )
        return self._decode(body, request_id, request)

    def _request(
        self,
        method: str,
        url: str,
        payload: Mapping[str, Any] | None,
        timeout: float,
        max_response_bytes: int,
    ) -> tuple[bytes, str | None]:
        """Bound transport reads for both inference and local server inspection."""
        headers = self._headers()
        try:
            import httpx
        except ImportError:
            raise ConfigurationError(
                f"Install lessiswise[{self.dependency_extra}] for this provider."
            ) from None
        if self._client is None:
            self._client = httpx.Client(follow_redirects=False, trust_env=False)
        deadline = time.monotonic() + timeout
        try:
            with self._client.stream(
                method,
                url,
                json=payload,
                headers=headers,
                timeout=timeout,
                follow_redirects=False,
            ) as response:
                self._check_status(response.status_code, response.headers.get("retry-after"))
                body = BoundedResponseBody(max_response_bytes, deadline=deadline)
                for chunk in response.iter_bytes():
                    body.append(chunk)
                return body.finish(), response.headers.get("x-request-id")
        except httpx.InvalidURL:
            raise ConfigurationError("Invalid provider endpoint URL.") from None
        except httpx.TimeoutException:
            raise ProviderError("request_timeout", retryable=True) from None
        except httpx.HTTPError:
            raise ProviderError("transport_error", retryable=True) from None

    async def aevaluate(
        self,
        request: DecisionRequest,
        *,
        timeout: float,
        max_response_bytes: int,
    ) -> DecisionResponse:
        body, request_id = await self._arequest(
            "POST", self.url, self.payload(request), timeout, max_response_bytes
        )
        return self._decode(body, request_id, request)

    async def _arequest(
        self,
        method: str,
        url: str,
        payload: Mapping[str, Any] | None,
        timeout: float,
        max_response_bytes: int,
    ) -> tuple[bytes, str | None]:
        headers = self._headers()
        try:
            import httpx
        except ImportError:
            raise ConfigurationError(
                f"Install lessiswise[{self.dependency_extra}] for this provider."
            ) from None
        if self._async_client is None:
            self._async_client = httpx.AsyncClient(follow_redirects=False, trust_env=False)
        try:
            async with asyncio.timeout(timeout):
                async with self._async_client.stream(
                    method,
                    url,
                    json=payload,
                    headers=headers,
                    timeout=timeout,
                    follow_redirects=False,
                ) as response:
                    self._check_status(response.status_code, response.headers.get("retry-after"))
                    body = BoundedResponseBody(max_response_bytes)
                    async for chunk in response.aiter_bytes():
                        body.append(chunk)
                    return body.finish(), response.headers.get("x-request-id")
        except httpx.InvalidURL:
            raise ConfigurationError("Invalid provider endpoint URL.") from None
        except (httpx.TimeoutException, TimeoutError):
            raise ProviderError("request_timeout", retryable=True) from None
        except httpx.HTTPError:
            raise ProviderError("transport_error", retryable=True) from None

    def close(self) -> None:
        if self._owns_client and self._client is not None:
            self._client.close()
            self._client = None

    async def aclose(self) -> None:
        if self._owns_async_client and self._async_client is not None:
            await self._async_client.aclose()
            self._async_client = None
