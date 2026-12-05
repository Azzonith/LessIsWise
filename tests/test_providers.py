import asyncio
import json
from decimal import Decimal

import httpx
import pytest

from benchmarks.legacy.jev import JevProvider
from lessiswise import ConfigurationError, ExecutionLimits, PriceSchedule, Pruner, PruningPolicy
from lessiswise.accounting import usage_cost
from lessiswise.errors import ResponseError
from lessiswise.models import DecisionRequest, ProviderUsage, Question
from lessiswise.providers import OpenAIDecisionsProvider


@pytest.mark.parametrize("invalid", [None, "missing", "duplicate", "unnormalized"])
def test_openai_choice_distribution_maps_each_readout_by_value(invalid):
    options = ("Keep useful detail.", "Remove routine wording.")
    request = DecisionRequest(
        "Example state",
        (
            Question("p01.keep", "p01", "information", "Choose a role.", options, 0),
            Question("p01.remove", "p01", "filler", "Choose a role.", options, 1),
            Question("p01.request", "p01", "author_intent", "Is a request present?"),
        ),
    )

    def handler(outgoing):
        questions = json.loads(outgoing.content)["questions"]
        assert [q["name"] for q in questions] == ["p01.keep", "p01.request"]
        assert questions[0]["choices"] == [{"value": option} for option in options]
        assert questions[1]["type"] == "predicate"
        scores = [
            {"value": options[1], "probability": 0.3},
            {"value": options[0], "probability": 0.7},
        ]
        if invalid == "missing":
            scores.pop()
        if invalid == "duplicate":
            scores[1]["value"] = options[1]
        if invalid == "unnormalized":
            scores[1]["probability"] = 0.9
        return httpx.Response(
            200,
            json={
                "model": "gpt-6-luna",
                "answers": [
                    {"type": "predicate", "name": "p01.request", "probability": 0.9},
                    {"type": "choice", "name": "p01.keep", "probabilities": scores},
                ],
                "usage": {"input_tokens": 25},
            },
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        provider = OpenAIDecisionsProvider(api_key="fake-key", client=client)
        if invalid is None:
            response = provider.evaluate(request, timeout=1, max_response_bytes=1000)
            assert response.answers == {"p01.keep": 0.7, "p01.remove": 0.3, "p01.request": 0.9}
        else:
            with pytest.raises(ResponseError) as error:
                provider.evaluate(request, timeout=1, max_response_bytes=1000)
            assert error.value.usage == ProviderUsage(input_tokens=25)


def handler_for(provider_name, *, mutate=None):
    def handler(request):
        body = json.loads(request.content)
        assert request.headers["authorization"] == "Bearer fake-key"
        if provider_name == "jev":
            assert request.url.path == "/v1/systemone"
            assert "state" in body and "input" not in body
            questions = body["questions"]
            answers = {
                name: {"type": "noul", "noul": 1 if name.endswith(".filler") else 0}
                for name in reversed(questions)
            }
            response = {"model": "jev-1.13.0", "answers": answers}
        else:
            assert request.url.path == "/v1/decisions"
            assert "input" in body and "state" not in body
            assert all(q["type"] == "predicate" for q in body["questions"])
            response = {
                "model": "gpt-6-luna",
                "answers": [
                    {
                        "name": q["name"],
                        "type": "predicate",
                        "probability": 1 if q["name"].endswith(".filler") else 0,
                    }
                    for q in reversed(body["questions"])
                ],
            }
        response["usage"] = {"input_tokens": 100, "output_tokens": 10}
        if mutate:
            mutate(response)
        return httpx.Response(
            200,
            content=json.dumps(response).encode(),
            headers={"x-request-id": "req-fixture"},
        )

    return handler


@pytest.mark.parametrize(
    "provider_class,model,name",
    [
        (JevProvider, "jev-1.13.0", "jev"),
        (OpenAIDecisionsProvider, "gpt-6-luna", "openai"),
    ],
)
def test_sync_wire_contract_and_caller_owned_client(provider_class, model, name):
    with httpx.Client(transport=httpx.MockTransport(handler_for(name))) as client:
        provider = provider_class(model=model, api_key="fake-key", client=client)
        with Pruner(provider) as pruner:
            result = pruner.prune("Hello!")
        assert result.text == ""
        assert result.stats.usage[0].request_id == "req-fixture"
        assert not client.is_closed
        assert result.cost.pruning_usd is None


@pytest.mark.parametrize(
    "provider_class,model,name",
    [
        (JevProvider, "jev-1.13.0", "jev"),
        (OpenAIDecisionsProvider, "gpt-6-luna", "openai"),
    ],
)
def test_async_wire_contract(provider_class, model, name):
    from lessiswise import AsyncPruner

    async def exercise():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler_for(name)),
        ) as client:
            provider = provider_class(model=model, api_key="fake-key", async_client=client)
            async with AsyncPruner(provider) as pruner:
                result = await pruner.prune("Hello!")
            assert result.text == ""
            assert not client.is_closed

    asyncio.run(exercise())


@pytest.mark.parametrize(
    "mutate",
    [
        lambda r: r["answers"].append(r["answers"][0]),
        lambda r: r["answers"].pop(),
        lambda r: r["answers"][0].update(type="refusal"),
        lambda r: r["answers"][0].update(probability=float("inf")),
    ],
)
def test_bad_openai_response_falls_back_without_losing_reported_usage(mutate):
    with httpx.Client(
        transport=httpx.MockTransport(handler_for("openai", mutate=mutate))
    ) as client:
        result = Pruner(
            OpenAIDecisionsProvider(
                api_key="fake-key",
                client=client,
                pricing=PriceSchedule(Decimal("0.1")),
            )
        ).prune("Hello!")
        assert result.text == "Hello!"
        assert result.status == "fallback"
        assert result.cost.pruning_usd == Decimal("0.00001")


@pytest.mark.parametrize("status,attempts", [(401, 1), (422, 1), (429, 2), (503, 2), (302, 1)])
def test_error_statuses_retry_only_when_appropriate(status, attempts):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(
            status,
            headers={"retry-after": "0", "location": "https://another.example"},
            text="sensitive body must never appear in an exception",
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = Pruner(OpenAIDecisionsProvider(api_key="fake-key", client=client)).prune("Hello!")
        assert result.text == "Hello!"
        assert len(calls) == attempts
        assert "sensitive" not in str(result.to_dict())


def test_bounded_response_size():
    transport = httpx.MockTransport(lambda r: httpx.Response(200, content=b"x" * 1000))
    with httpx.Client(transport=transport) as client:
        result = Pruner(
            OpenAIDecisionsProvider(api_key="fake-key", client=client),
            limits=ExecutionLimits(max_response_bytes=10),
        ).prune("Hello!")
        assert result.reason == "response_size_limit"


def test_duplicate_json_keys_are_rejected():
    raw = b'{"model":"jev-1.13.0","answers":{},"answers":{}}'
    with httpx.Client(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, content=raw))
    ) as client:
        result = Pruner(
            JevProvider(
                model="jev-1.13.0",
                api_key="fake-key",
                client=client,
            )
        ).prune("Hello!")
        assert result.reason == "invalid_response"


def test_missing_key_is_configuration_error_without_http_call(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ConfigurationError, match="OPENAI_API_KEY"):
        OpenAIDecisionsProvider.from_env(model="gpt-6-luna")
    provider = OpenAIDecisionsProvider()
    assert Pruner(provider).plan("Hello!").requests
    with pytest.raises(ConfigurationError):
        Pruner(provider).prune("Hello!")


def test_cache_categories_are_not_double_counted():
    prices = PriceSchedule(
        Decimal(2),
        cached_input_per_million=Decimal("0.2"),
        cache_write_per_million=Decimal("2.5"),
    )
    cost = usage_cost(ProviderUsage(1000, 0, 400, 100), prices)
    assert cost == Decimal("0.00133")  # 500*2 + 400*.2 + 100*2.5 per million
    assert usage_cost(ProviderUsage(1000, 0, 400), PriceSchedule(Decimal(2))) is None


def test_negative_and_overlapping_usage_is_rejected():
    for usage in (
        {"input_tokens": -1},
        {"input_tokens": 5, "input_tokens_details": {"cached_tokens": 6}},
    ):

        def mutate(response, usage=usage):
            response["usage"] = usage

        with httpx.Client(
            transport=httpx.MockTransport(handler_for("openai", mutate=mutate)),
        ) as client:
            result = Pruner(
                OpenAIDecisionsProvider(
                    api_key="fake-key",
                    client=client,
                )
            ).prune("Hello!")
            assert result.status == "fallback"


def test_preserve_facts_tone_policy_is_present_in_questions():
    provider = JevProvider(model="jev-1.13.0")
    plan = Pruner(provider, policy=PruningPolicy.preserve_facts(preserve_tone=True)).plan("Hello!")
    assert "sentiment" in plan.requests[0].questions[1].instructions
