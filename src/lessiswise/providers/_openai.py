"""SDK setup and bounded transport support shared by the OpenAI adapters."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Iterator
from contextlib import AbstractAsyncContextManager, AbstractContextManager, contextmanager
from importlib.util import find_spec
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from ..errors import ConfigurationError, ProviderError
from ..models import DecisionRequest, DecisionResponse
from .remote import BoundedResponseBody, RemoteProvider

if TYPE_CHECKING:
    import httpx2
    from openai import APIResponse, AsyncAPIResponse, AsyncOpenAI, OpenAI


def _check_response_status(response: httpx2.Response) -> None:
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
    except APITimeoutError:
        raise ProviderError("request_timeout", retryable=True) from None
    except httpx2.InvalidURL:
        raise ConfigurationError("Invalid provider endpoint URL.") from None
    except APIConnectionError:
        raise ProviderError("transport_error", retryable=True) from None


class OpenAIProvider(RemoteProvider):
    name = "openai"
    environment_key = "OPENAI_API_KEY"
    endpoint: str

    def __init__(self, *, model: str = "gpt-6-luna", **kwargs: Any) -> None:
        if model != "gpt-6-luna":
            raise ConfigurationError("This OpenAI adapter currently supports gpt-6-luna.")
        super().__init__(model=model, **kwargs)
        parsed = urlsplit(self.url)
        suffix = "/" + self.endpoint
        self._sdk_base_url = (
            self.url.removesuffix(suffix) + "/"
            if parsed.path.endswith(suffix) and not parsed.query and self.url.endswith(suffix)
            else None
        )
        self._sdk_client: OpenAI | None = None
        self._sdk_async_client: AsyncOpenAI | None = None

    def check(self, *, timeout: float) -> dict[str, Any]:
        self._headers()
        dependency = "openai" if self._sdk_base_url and self._owns_client else "httpx"
        if find_spec(dependency) is None:
            raise ConfigurationError("Install lessiswise[remote] for OpenAI.")
        return {"model": self.model}

    def _openai_client(self) -> OpenAI:
        if self._sdk_client is None:
            self._headers()
            from openai import DefaultHttpxClient, OpenAI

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
            from openai import AsyncOpenAI, DefaultAsyncHttpxClient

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

    def _stream_response(
        self, request: DecisionRequest, timeout: float
    ) -> AbstractContextManager[APIResponse[Any]]:
        raise NotImplementedError

    def _astream_response(
        self, request: DecisionRequest, timeout: float
    ) -> AbstractAsyncContextManager[AsyncAPIResponse[Any]]:
        raise NotImplementedError

    def evaluate(
        self, request: DecisionRequest, *, timeout: float, max_response_bytes: int
    ) -> DecisionResponse:
        if self._sdk_base_url is None or not self._owns_client:
            return super().evaluate(request, timeout=timeout, max_response_bytes=max_response_bytes)
        body = BoundedResponseBody(max_response_bytes, deadline=time.monotonic() + timeout)
        with _sdk_errors(), self._stream_response(request, timeout) as response:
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
        body = BoundedResponseBody(max_response_bytes)
        with _sdk_errors():
            async with (
                asyncio.timeout(timeout),
                self._astream_response(request, timeout) as response,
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
