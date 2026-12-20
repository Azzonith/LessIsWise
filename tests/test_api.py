"""Contract and worker lifecycle checks for the external pruning API."""

import asyncio
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import httpx2
import pytest
from fastapi.testclient import TestClient
from prometheus_client.parser import text_string_to_metric_families
from test_openai_passages import passage_response

from lessiswise import Pruner
from lessiswise.api import MAX_REQUEST_BYTES, create_app
from lessiswise.cli import main
from lessiswise.models import text_hash
from lessiswise.providers import FixtureProvider
from lessiswise.providers.flash import FlashV13Isolated, FlashV13IsolatedProvider
from lessiswise.web import WebApplication


def metric(scrape: str, name: str, **labels: str) -> float:
    for family in text_string_to_metric_families(scrape):
        for sample in family.samples:
            if sample.name == name and sample.labels == labels:
                return sample.value
    pytest.fail(f"Missing sample {name} with labels {labels}")


@pytest.fixture
def decisions(monkeypatch):
    seen = []

    async def respond(transport, request):
        assert request.headers["authorization"] == "Bearer upstream-key"
        wire = json.loads(request.content)
        seen.append(wire)
        if request.url == "https://api.openai.com/v1/responses":
            remove = [1] if wire["input"].startswith("<s1>Hello!</s1>") else []
            return httpx2.Response(200, json=passage_response(wire["model"], remove))
        assert request.url == "https://api.openai.com/v1/decisions"
        answers = []
        for item in wire["questions"]:
            name = item["name"]
            answer = {"type": item["type"], "name": name}
            if item["type"] == "choice":
                option = int(
                    name.endswith(".keep")
                    and "<s1>Hello!</s1>" in wire["input"]
                    and item["instructions"] == "Classify <s1>."
                )
                answer["probabilities"] = [
                    {"value": choice["value"], "probability": float(index == option)}
                    for index, choice in enumerate(item["choices"])
                ]
            else:
                answer["probability"] = 0.0
            answers.append(answer)
        return httpx2.Response(
            200,
            json={
                "model": wire["model"],
                "answers": answers,
                "usage": {"input_tokens": 25, "output_tokens": 3},
            },
        )

    monkeypatch.setenv("OPENAI_API_KEY", "upstream-key")
    monkeypatch.setattr(httpx2.AsyncHTTPTransport, "handle_async_request", respond)
    return seen


def test_openai_prune_auth_openapi_and_source_map(decisions):
    app = create_app(backend="openai", api_token="caller-key")
    source = "Hello! 🧪 The VPN drops after five minutes."
    retained = source.index("🧪")
    payload = {
        "text": source,
        "protected_ranges": [{"start": retained, "end": len(source)}],
    }

    with TestClient(app) as client:
        assert client.get("/metrics").status_code == 404
        assert client.get("/healthz").json() == {
            "status": "ready",
            "backend": "openai",
            "model": "gpt-6-luna",
        }
        openapi = client.get("/openapi.json").json()["paths"]["/v1/prune"]["post"]
        assert openapi["security"] == [{"HTTPBearer": []}]
        assert openapi["responses"]["422"]["content"]["application/json"]["schema"] == {
            "$ref": "#/components/schemas/ErrorResponse"
        }
        denied = client.post("/v1/prune", json=payload)
        assert denied.status_code == 401
        assert denied.headers["www-authenticate"] == "Bearer"
        assert not decisions
        response = client.post(
            "/v1/prune", json=payload, headers={"Authorization": "Bearer caller-key"}
        )

    assert response.status_code == 200
    result = response.json()
    assert result["status"] == "pruned"
    assert result["backend"] == "openai"
    assert result["text"] == source[retained:]
    assert result["source_map"] == [
        {
            "source": {"start": retained, "end": len(source)},
            "output": {"start": 0, "end": len(source) - retained},
        }
    ]
    assert result["stats"]["usage"][0]["input_tokens"] == 25
    assert "decisions" not in result
    assert len(decisions) == 1
    assert decisions[0]["text"]["format"]["name"] == "passage_selection"
    assert decisions[0]["input"] == "<s1>Hello!</s1> " + source[retained:]


def test_thorough_pruning_runs_both_guard_stages(decisions):
    with TestClient(create_app(backend="openai")) as client:
        response = client.post(
            "/v1/prune", json={"text": "Hello! The VPN drops.", "thorough": True}
        )

    assert response.status_code == 200 and response.json()["text"] == "The VPN drops."
    assert len(decisions) == 2
    assert {q["name"].split(".")[-1] for q in decisions[1]["questions"]} == {
        "information",
        "author_intent",
    }


@pytest.mark.parametrize(
    "payload",
    [
        {"text": "  "},
        {"text": "private source", "mode": "unknown"},
        {"text": "private source", "remove_contact_details": "true"},
        {"text": "private source", "protected_ranges": [{"start": 2, "end": 99}]},
        {"text": "private source", "backend": "flash"},
        {"text": "private source", "include_decisions": "yes"},
        {"text": "private source", "thorough": "yes"},
    ],
)
def test_invalid_requests_are_rejected_without_leaking_input(decisions, payload):
    with TestClient(create_app(backend="openai")) as client:
        response = client.post("/v1/prune", json=payload)
    assert response.status_code == 422
    assert response.json() == {"detail": "Invalid pruning request."}
    assert not decisions


def test_request_body_limit_applies_to_streamed_json(decisions):
    with TestClient(create_app(backend="openai")) as client:
        non_json = client.post("/v1/prune", content="plain text")
        oversized = client.post(
            "/v1/prune",
            content=iter((b'{"text":"', b"x" * MAX_REQUEST_BYTES, b'"}')),
            headers={"Content-Type": "application/json"},
        )
    assert non_json.status_code == 415
    assert oversized.status_code == 413
    assert not decisions


@pytest.mark.parametrize("thorough", [False, True])
def test_include_decisions_returns_audit_without_additional_inference(decisions, thorough):
    source = "Hello!"
    payload = {"text": source, "thorough": thorough}
    with TestClient(create_app(backend="openai")) as client:
        plain = client.post("/v1/prune", json=payload)
        assert plain.status_code == 200 and "decisions" not in plain.json()
        plain_calls = list(decisions)
        response = client.post("/v1/prune", json=payload | {"include_decisions": True})
    assert response.status_code == 200
    audit = response.json()["decisions"]
    assert len(audit) == 1 and decisions == plain_calls * 2
    assert audit[0]["source"] == {"start": 0, "end": len(source)}
    assert audit[0]["keep"] is False
    assert audit[0]["reason"]
    probabilities = (
        {
            "keep": 0,
            "drop": 1,
            "contact": 0,
            "filler": 1.0,
            "information": 0.0,
            "author_intent": 0.0,
        }
        if thorough
        else {}
    )
    assert audit[0]["probabilities"] == probabilities


def test_openai_failure_returns_fallback_even_with_a_200_api_response(decisions, monkeypatch):
    async def denied(transport, request):
        return httpx2.Response(403)

    monkeypatch.setattr(httpx2.AsyncHTTPTransport, "handle_async_request", denied)
    source = "Hello! The VPN connection drops after five minutes."
    with TestClient(create_app(backend="openai")) as client:
        response = client.post("/v1/prune", json={"text": source})
    assert response.status_code == 200
    assert response.json()["text"] == source
    assert response.json()["status"] == "fallback"
    assert response.json()["reason"] == "http_403"


def test_metrics_counts_pruning_outcomes_usage_and_http_status(decisions, monkeypatch):
    async def denied(transport, request):
        return httpx2.Response(403)

    app = create_app(
        backend="openai", api_token="caller-key", metrics=True, metrics_token="scraper-key"
    )
    caller = {"Authorization": "Bearer caller-key"}
    scraper = {"Authorization": "Bearer scraper-key"}
    source = "Hello! Synthetic input for the monitoring regression."
    with TestClient(app) as client:
        assert client.get("/metrics").status_code == 401
        assert client.get("/metrics", headers=caller).status_code == 401
        assert client.post("/v1/prune", json={"text": source}, headers=scraper).status_code == 401
        success = client.post("/v1/prune", json={"text": source}, headers=caller)
        assert success.json()["status"] == "pruned"
        skipped = client.post(
            "/v1/prune",
            json={"text": source, "protected_ranges": [{"start": 0, "end": len(source)}]},
            headers=caller,
        )
        assert skipped.json()["status"] == "skipped"
        monkeypatch.setattr(httpx2.AsyncHTTPTransport, "handle_async_request", denied)
        fallback = client.post("/v1/prune", json={"text": source}, headers=caller)
        assert fallback.status_code == 200 and fallback.json()["status"] == "fallback"
        scrape = client.get("/metrics", headers=scraper)

    assert scrape.status_code == 200
    assert scrape.headers["content-type"].startswith("text/plain")
    assert scrape.headers["cache-control"] == "no-store"
    assert source not in scrape.text
    assert all(value not in scrape.text for value in ("caller-key", "scraper-key", "upstream-key"))
    for outcome in ("pruned", "skipped", "fallback"):
        assert (
            metric(
                scrape.text,
                "lessiswise_prune_requests_total",
                backend="openai",
                mode="unified",
                outcome=outcome,
            )
            == 1
        )
    assert (
        metric(scrape.text, "lessiswise_prune_http_requests_total", backend="openai", status="200")
        == 3
    )
    assert (
        metric(scrape.text, "lessiswise_prune_http_requests_total", backend="openai", status="401")
        == 1
    )
    assert (
        metric(
            scrape.text, "lessiswise_prune_duration_seconds_count", backend="openai", status="200"
        )
        == 3
    )
    assert metric(scrape.text, "lessiswise_provider_attempts_total", backend="openai") == 2
    assert (
        metric(scrape.text, "lessiswise_provider_tokens_total", backend="openai", direction="input")
        == 25
    )
    assert (
        metric(
            scrape.text, "lessiswise_provider_tokens_total", backend="openai", direction="output"
        )
        == 3
    )
    assert metric(scrape.text, "lessiswise_active_requests", backend="openai") == 0


def test_openai_allows_overlapping_requests_up_to_capacity(decisions, monkeypatch):
    respond = httpx2.AsyncHTTPTransport.handle_async_request
    active = 0
    started = threading.Event()
    release = threading.Event()

    async def hold(transport, request):
        nonlocal active
        active += 1
        if active == 2:
            started.set()
        try:
            assert await asyncio.to_thread(release.wait, 5)
            return await respond(transport, request)
        finally:
            active -= 1

    monkeypatch.setattr(httpx2.AsyncHTTPTransport, "handle_async_request", hold)
    with (
        TestClient(create_app(backend="openai", max_in_flight=2)) as client,
        ThreadPoolExecutor(max_workers=2) as callers,
    ):
        requests = [
            callers.submit(client.post, "/v1/prune", json={"text": f"Message {i}."})
            for i in range(2)
        ]
        try:
            assert started.wait(timeout=5)
            assert client.post("/v1/prune", json={"text": "Extra message."}).status_code == 503
        finally:
            release.set()
        assert [response.result(timeout=5).status_code for response in requests] == [200, 200]


def test_flash_worker_loads_once_and_rejects_excess_work(monkeypatch):
    events = []
    started = threading.Event()
    release = threading.Event()
    source = "Hello! The VPN drops."
    fixture = FixtureProvider({}, source_sha256=text_hash(source))
    result = Pruner(fixture).prune(source)
    fixture.capabilities = replace(fixture.capabilities, supports_shared_scoring=True)

    def close():
        events.append(("close", threading.get_ident()))

    def load(checkpoint, *, device):
        assert checkpoint == Path("checkpoint")
        assert device == "cuda:1"
        events.append(("load", threading.get_ident()))
        return SimpleNamespace(model="flash-test", close=close)

    def run(pruner, text, **kwargs):
        assert text == source
        assert not hasattr(kwargs.get("policy", pruner.policy), "granularity")
        events.append(("run", threading.get_ident()))
        started.set()
        assert release.wait(timeout=5)
        return result

    monkeypatch.setattr(FlashV13Isolated, "from_checkpoint", load)
    monkeypatch.setattr(FlashV13IsolatedProvider, "for_cleanup", lambda runtime, **_: fixture)
    monkeypatch.setattr(Pruner, "prune", run)
    monkeypatch.setattr(
        "lessiswise.web.flash_application",
        lambda *_: WebApplication(
            models={"flash-v1.3": ("Flash", lambda: fixture)}, default_model="flash-v1.3"
        ),
    )
    app = create_app(
        backend="flash",
        checkpoint=Path("checkpoint"),
        device="cuda:1",
        max_in_flight=2,
        demo_port=8088,
        metrics=True,
    )
    with (
        TestClient(app, base_url="http://127.0.0.1:8088") as client,
        ThreadPoolExecutor(max_workers=2) as callers,
    ):
        assert client.get("/").status_code == 200
        assert client.get("/openapi.json").status_code == 200
        assert client.get("/healthz", headers={"Host": "another.example"}).status_code == 403
        first = callers.submit(client.post, "/v1/prune", json={"text": source})
        try:
            assert started.wait(timeout=5)
            assert client.get("/healthz").json()["model"] == "flash-test"
            second = callers.submit(client.post, "/v1/prune", json={"text": source})
            for _ in range(100):
                scrape = client.get("/metrics").text
                if metric(scrape, "lessiswise_queued_requests", backend="flash") == 1:
                    break
                time.sleep(0.01)
            assert metric(scrape, "lessiswise_queued_requests", backend="flash") == 1
            assert metric(scrape, "lessiswise_active_requests", backend="flash") == 1
            refused = client.post("/v1/prune", json={"text": source})
            assert refused.status_code == 503
            assert refused.headers["retry-after"] == "1"
            refused_demo = client.post("/api/clean", json={"text": source})
            assert refused_demo.status_code == 503
        finally:
            release.set()
        assert first.result(timeout=5).json()["backend"] == "flash"
        assert second.result(timeout=5).json()["backend"] == "flash"
        demo = client.post("/api/clean", json={"text": source})
        assert demo.status_code == 200
        assert demo.json()["text"] == result.text
        scrape = client.get("/metrics").text
        assert metric(scrape, "lessiswise_queue_wait_seconds_count", backend="flash") == 3
        assert metric(scrape, "lessiswise_processing_duration_seconds_count", backend="flash") == 3
        assert metric(scrape, "lessiswise_active_requests", backend="flash") == 0
        assert metric(scrape, "lessiswise_queued_requests", backend="flash") == 0
        assert (
            metric(
                scrape,
                "lessiswise_prune_requests_total",
                backend="flash",
                mode="unified",
                outcome="overloaded",
            )
            == 1
        )

    assert [event for event, _ in events] == ["load", "run", "run", "run", "close"]
    assert len({thread for _, thread in events}) == 1


def test_api_cli_dispatch(monkeypatch):
    calls = []
    monkeypatch.setattr("lessiswise.api.serve", lambda **kwargs: calls.append(kwargs))
    assert main(["serve", "--backend", "openai", "--port", "9100", "--metrics"]) == 0
    assert calls == [
        {
            "backend": "openai",
            "checkpoint": None,
            "device": "cuda",
            "host": "127.0.0.1",
            "port": 9100,
            "max_in_flight": None,
            "metrics": True,
        }
    ]


def test_non_loopback_metrics_requires_a_scrape_token(monkeypatch, capsys):
    monkeypatch.delenv("LESSISWISE_API_TOKEN", raising=False)
    monkeypatch.delenv("LESSISWISE_METRICS_TOKEN", raising=False)
    args = ["serve", "--backend", "openai", "--host", "0.0.0.0", "--metrics"]
    assert main(args) == 2
    assert "LESSISWISE_METRICS_TOKEN" in capsys.readouterr().err
    monkeypatch.setenv("LESSISWISE_METRICS_TOKEN", "scraper-key")
    binding = []
    monkeypatch.setattr("uvicorn.run", lambda app, **kwargs: binding.append(kwargs["host"]))
    assert main(args) == 0
    assert binding == ["0.0.0.0"]
