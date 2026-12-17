"""Offline contract tests for the Perplexity Cloud Decisions provider."""

from __future__ import annotations

import asyncio
import json
from decimal import Decimal
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from lessiswise import (
    AsyncPruner,
    ConfigurationError,
    PriceSchedule,
    Pruner,
    PruningPolicy,
    ResponseError,
    TargetProfile,
)
from lessiswise.api import create_app
from lessiswise.cli import main as cli_main
from lessiswise.models import DecisionRequest, Question
from lessiswise.providers import PerplexityDecisionsProvider
from lessiswise.web import WebApplication, create_demo_app


def _make_perplexity_handler(
    *,
    drop_instructions: set[str] | None = None,
    noul_value: float = 0.0,
    input_tokens: int = 120,
    seen: list[dict[str, Any]] | None = None,
):
    drop_set = drop_instructions or set()

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://api.perplexity.ai/v1/decisions"
        assert request.headers["authorization"] == "Bearer pplx-test-key"
        body = json.loads(request.content)
        if seen is not None:
            seen.append(body)
        answers: dict[str, Any] = {}
        for name, spec in body["questions"].items():
            if spec["type"] == "choice":
                options = list(spec["criteria"].keys())
                chosen = (
                    "drop" if spec["instructions"] in drop_set and "drop" in options else options[0]
                )
                probs = {
                    opt: (0.95 if opt == chosen else 0.05 / max(len(options) - 1, 1))
                    for opt in options
                }
                answers[name] = {
                    "type": "choice",
                    "probabilities": probs,
                    "choice": chosen,
                    "confidence": 0.9,
                }
            else:
                answers[name] = {"type": "noul", "noul": noul_value}
        return httpx.Response(
            200,
            headers={"x-request-id": "req-pplx-1"},
            json={
                "model": body["model"],
                "answers": answers,
                "usage": {"input_tokens": input_tokens},
            },
        )

    return handler


def test_perplexity_inline_goal_pruning_sync_and_pricing():
    seen: list[dict[str, Any]] = []
    transport = httpx.MockTransport(
        _make_perplexity_handler(drop_instructions={"Classify <s1>."}, seen=seen)
    )
    client = httpx.Client(transport=transport)
    pricing = PriceSchedule(Decimal("0.01"))
    provider = PerplexityDecisionsProvider(
        model="pplx-decider-flash-v1.3",
        api_key="pplx-test-key",
        pricing=pricing,
        client=client,
    )
    text = "Hope you had a lovely weekend! Server SRV-01 fails nightly at 02:30 UTC."
    with Pruner(provider, policy=PruningPolicy.for_goal()) as pruner:
        result = pruner.prune(text, goal="Preserve only technical failure details.")

    assert result.text == "Server SRV-01 fails nightly at 02:30 UTC."
    assert len(seen) == 1
    wire = seen[0]
    assert wire["model"] == "pplx-decider-flash-v1.3"
    assert isinstance(wire["state"], str)
    assert "<s1>Hope you had a lovely weekend!</s1>" in wire["state"]
    assert "<s2>Server SRV-01 fails nightly at 02:30 UTC.</s2>" in wire["state"]
    assert list(wire["questions"].values()) == [
        {
            "type": "choice",
            "instructions": "Classify <s1>.",
            "criteria": {"keep": None, "drop": None},
        },
        {
            "type": "choice",
            "instructions": "Classify <s2>.",
            "criteria": {"keep": None, "drop": None},
        },
    ]
    assert result.stats.usage[0].input_tokens == 120
    assert result.stats.usage[0].decision_slots == 2
    assert result.stats.usage[0].request_id == "req-pplx-1"
    assert result.cost.pruning_usd == Decimal("0.00000120")


def test_perplexity_async_concurrent_windows_and_thorough_noul():
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        drop_first = "<s1>Hope you are doing well today.</s1>" in body["state"]
        answers: dict[str, Any] = {}
        for name, spec in body["questions"].items():
            if spec["type"] == "choice":
                options = list(spec["criteria"].keys())
                chosen = (
                    "drop" if drop_first and spec["instructions"] == "Classify <s1>." else "keep"
                )
                probs = {opt: (0.95 if opt == chosen else 0.05) for opt in options}
                answers[name] = {
                    "type": "choice",
                    "probabilities": probs,
                    "choice": chosen,
                    "confidence": 0.9,
                }
            else:
                answers[name] = {"type": "noul", "noul": 0.05}
        return httpx.Response(
            200,
            json={
                "model": body["model"],
                "answers": answers,
                "usage": {"input_tokens": 120},
            },
        )

    transport = httpx.MockTransport(handler)

    async def run() -> tuple[str, list[dict[str, Any]]]:
        async with httpx.AsyncClient(transport=transport) as async_client:
            provider = PerplexityDecisionsProvider(
                api_key="pplx-test-key",
                async_client=async_client,
            )
            policy = PruningPolicy.for_goal(granularity="sentence", thorough=True, window_chars=500)
            filler_para = "Hope you are doing well today. " + ("Nice weather outside. " * 20)
            alert_para = "Production database db-prod-01 reached 98% disk usage at 03:15 UTC. " + (
                "Replication lag exceeded 45 seconds. " * 12
            )
            action_para = "Please restart the log shipper before midnight."
            text = f"{filler_para}\n\n{alert_para}\n\n{action_para}"
            async with AsyncPruner(provider, policy=policy) as pruner:
                result = await pruner.prune(text, goal="Keep database alerts and actions.")
            return result.text, seen

    pruned, calls = asyncio.run(run())
    assert "Production database db-prod-01 reached 98% disk usage at 03:15 UTC." in pruned
    assert "Hope you are doing well today." not in pruned
    # Multiple windows classified + thorough verification (noul) called.
    assert len(calls) >= 3
    types_seen = {spec["type"] for call in calls for spec in call["questions"].values()}
    assert types_seen == {"choice", "noul"}


def test_perplexity_legacy_shared_edit_context_wire():
    provider = PerplexityDecisionsProvider(api_key="pplx-test-key")
    request = DecisionRequest(
        state=json.dumps(
            {
                "original": "Hello! Server crashed.",
                "edits": [
                    {
                        "id": "p1",
                        "selected": "Hello!",
                        "after": "Server crashed.",
                        "assessment": "passage_role_edit",
                    }
                ],
            }
        ),
        questions=(
            Question(
                "p1.keep",
                "p1",
                "information",
                "keep or drop",
                options=("keep", "drop"),
                option_index=0,
            ),
            Question(
                "p1.drop",
                "p1",
                "filler",
                "keep or drop",
                options=("keep", "drop"),
                option_index=1,
            ),
        ),
        shared_edit_context=True,
    )
    wire = provider.payload(request)
    assert wire["model"] == "pplx-decider-flash-latest"
    assert isinstance(wire["state"], str)
    assert len(wire["questions"]) == 1
    q = next(iter(wire["questions"].values()))
    assert q["type"] == "choice"
    assert q["criteria"] == {"keep": None, "drop": None}


@pytest.mark.parametrize(
    "bad_body",
    [
        {"model": "pplx-decider-flash-latest", "answers": []},
        {
            "model": "",
            "answers": {"s1": {"type": "choice", "probabilities": {"keep": 0.6, "drop": 0.4}}},
        },
        {"model": "pplx-decider-flash-latest", "answers": {}},
        {
            "model": "pplx-decider-flash-latest",
            "answers": {"s1": {"type": "noul", "noul": 0.5}},
        },
        {
            "model": "pplx-decider-flash-latest",
            "answers": {"s1": {"type": "choice", "probabilities": {"keep": 0.6, "drop": 0.6}}},
        },
        {
            "model": "pplx-decider-flash-latest",
            "answers": {"s1": {"type": "choice", "probabilities": {"keep": 1.0, "extra": 0.0}}},
        },
    ],
)
def test_perplexity_rejects_malformed_responses(bad_body: dict[str, Any]):
    transport = httpx.MockTransport(lambda _: httpx.Response(200, json=bad_body))
    provider = PerplexityDecisionsProvider(
        api_key="pplx-test-key", client=httpx.Client(transport=transport)
    )
    request = DecisionRequest(
        state="<s1>Hello.</s1>",
        questions=(
            Question(
                "s1",
                "s1",
                "information",
                "Classify <s1>.",
                options=("keep", "drop"),
                option_index=0,
            ),
        ),
    )
    with pytest.raises(ResponseError):
        provider.evaluate(request, timeout=5.0, max_response_bytes=100_000)


def test_perplexity_env_validation_and_profile_validation(monkeypatch):
    monkeypatch.delenv("PERPLEXITY_API_KEY", raising=False)
    with pytest.raises(ConfigurationError, match="PERPLEXITY_API_KEY"):
        PerplexityDecisionsProvider.from_env()
    provider = PerplexityDecisionsProvider(api_key="pplx-test-key")
    provider.validate_policy_profile("model-v1")
    with pytest.raises(ConfigurationError):
        provider.validate_policy_profile("experimental-v1")


def test_perplexity_cli_plan_works_without_api_key(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("PERPLEXITY_API_KEY", raising=False)
    source = tmp_path / "note.txt"
    source.write_text("Hello! Server SRV-01 failed.", encoding="utf-8")
    code = cli_main(
        [
            "plan",
            str(source),
            "--provider",
            "perplexity",
            "--policy-profile",
            "model-v1",
            "--mode",
            "task-focused",
            "--goal",
            "Keep failures.",
        ]
    )
    assert code == 0
    plan = json.loads(capsys.readouterr().out)
    assert len(plan["requests"]) == 1
    assert sum(plan["estimated_input_tokens"]) > 0


def test_perplexity_api_and_web_wiring(monkeypatch):
    monkeypatch.setenv("PERPLEXITY_API_KEY", "pplx-test-key")
    seen: list[dict[str, Any]] = []
    handler = _make_perplexity_handler(drop_instructions={"Classify <s1>."}, seen=seen)

    def sync_handle(self, request: httpx.Request) -> httpx.Response:
        return handler(request)

    async def async_handle(self, request: httpx.Request) -> httpx.Response:
        return handler(request)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", sync_handle)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", async_handle)

    app = create_app(backend="perplexity", model="pplx-decider-flash-v1.3")
    with TestClient(app) as client:
        health = client.get("/healthz")
        assert health.status_code == 200
        assert health.json() == {
            "status": "ready",
            "backend": "perplexity",
            "model": "pplx-decider-flash-v1.3",
        }
        pruned = client.post(
            "/v1/prune",
            json={
                "text": "Hope all is well! Server SRV-01 failed.",
                "goal": "Keep server failures.",
            },
        )
        assert pruned.status_code == 200
        data = pruned.json()
        assert data["backend"] == "perplexity"
        assert data["text"] == "Server SRV-01 failed."

    web = WebApplication(
        models={"local": ("Local", lambda: PerplexityDecisionsProvider(api_key="pplx-test-key"))},
        default_model="local",
    )
    web.add_perplexity()
    demo = create_demo_app(web, port=8088)
    with TestClient(demo, base_url="http://127.0.0.1:8088") as client:
        models = client.get("/api/models").json()
        assert models["models"][-1] == {
            "id": "perplexity",
            "label": "Perplexity · pplx-decider-flash-latest",
            "remote": True,
        }
        status = client.get("/api/status?model=perplexity").json()
        assert status["ready"] is True
        cleaned = client.post(
            "/api/clean",
            json={
                "model": "perplexity",
                "text": "Hope all is well! Server SRV-01 failed.",
                "goal": "Keep server failures.",
            },
        )
        assert cleaned.status_code == 200
        assert cleaned.json()["text"] == "Server SRV-01 failed."


@pytest.mark.parametrize("granularity", ["paragraph", "two_stage"])
def test_thorough_granularity_without_goal_uses_verified_inline(monkeypatch, granularity):
    seen = []
    handler = _make_perplexity_handler(drop_instructions={"Classify <s1>."}, seen=seen)

    async def handle(self, request):
        return handler(request)

    monkeypatch.setenv("PERPLEXITY_API_KEY", "pplx-test-key")
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)
    with TestClient(create_app(backend="perplexity")) as client:
        response = client.post(
            "/v1/prune",
            json={
                "text": "Good morning!\n\nServer SRV-01 failed.",
                "granularity": granularity,
                "thorough": True,
            },
        )
    assert response.status_code == 200
    assert response.json()["text"] == "Server SRV-01 failed."
    assert len(seen) == 2
    assert all(q["type"] == "noul" for q in seen[1]["questions"].values())


@pytest.mark.parametrize("exact", [False, True])
def test_service_and_demo_report_the_configured_token_budget(monkeypatch, exact):
    # Identifiers can consume many more tokens than a UTF-8 byte estimate predicts.
    class IdentifierCounter:
        basis = "test_identifier_tokens"
        exact = True

        def count(self, text):
            return text.count("SRV-99") * 5 + len(text.split("SRV-99")[0].split())

    handler = _make_perplexity_handler()

    async def handle(self, request):
        return handler(request)

    monkeypatch.setenv("PERPLEXITY_API_KEY", "pplx-test-key")
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", lambda self, req: handler(req))
    payload = {
        "text": "Recovery steps for storage " + ("SRV-99. " * 28).strip(),
        "goal": "Keep recovery steps",
        "granularity": "paragraph",
        "max_output_tokens": 64,
    }
    target = TargetProfile(IdentifierCounter()) if exact else None
    web = WebApplication(target=target)
    web.add_perplexity(default=True)
    with (
        TestClient(create_app(backend="perplexity", target=target)) as client,
        TestClient(create_demo_app(web, port=8088), base_url="http://127.0.0.1:8088") as demo,
    ):
        api_result = client.post("/v1/prune", json=payload).json()
        demo_result = demo.post("/api/clean", json=payload).json()
        assert demo.get("/api/status").json()["exact_counter"] is exact
    budget = api_result["budget_pruning"]
    assert demo_result["budget_pruning"] == budget
    assert demo_result["text"] == api_result["text"]
    assert budget["exact_counter"] is exact
    if exact:
        assert budget["budget_status"] == "met"
        assert api_result["stats"]["input_tokens"] == 144
        assert api_result["stats"]["output_tokens"] == budget["achieved_tokens"] == 0
    else:
        assert budget["budget_status"] == "estimated_fit"
        assert budget["achieved_tokens"] == 63
        assert any("budget_tokens_estimated" in w for w in api_result["warnings"])
