"""The automated suite is offline, even if credentials exist in the shell."""

import httpx
import pytest


@pytest.fixture(autouse=True)
def block_live_http(monkeypatch):
    def blocked(*args, **kwargs):
        raise AssertionError("Live HTTP is disabled in the offline test suite.")

    async def ablocked(*args, **kwargs):
        raise AssertionError("Live HTTP is disabled in the offline test suite.")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", blocked)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", ablocked)
