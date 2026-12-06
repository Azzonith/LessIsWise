import asyncio
import json
from decimal import Decimal

import httpx
import httpx2
import pytest

from lessiswise import ConfigurationError, ExecutionLimits, PriceSchedule, Pruner, PruningPolicy
from lessiswise.accounting import usage_cost
from lessiswise.errors import ResponseError
from lessiswise.models import DecisionRequest, DecisionResponse, ProviderUsage, Question
from lessiswise.providers import OpenAIDecisionsProvider
from lessiswise.providers.flash import FlashScoringProvider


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


@pytest.mark.parametrize("strategy", ["inline", "guarded"])
def test_openai_shared_cleanup_uses_flash_candidates_context_and_questions(strategy):
    class FlashReference(FlashScoringProvider):
        name = "flash"
        model = "flash-reference"

    flash = FlashReference(None)
    openai = OpenAIDecisionsProvider()
    policy = PruningPolicy.cleanup(passage_strategy=strategy, remove_boilerplate=True)
    source = "Hello! The VPN connection drops, and frankly this is really annoying."
    expected = Pruner(flash, policy=policy).plan(source)
    actual = Pruner(openai, policy=policy).plan(source)
    assert actual.units == expected.units
    if strategy == "guarded":
        assert any(unit.kind == "clause" for unit in actual.units)
    else:
        assert all(unit.kind == "sentence" for unit in actual.units)
    assert actual.requests == expected.requests
    assert openai.capabilities.supports_word_candidate_ranking
    for request in actual.requests:
        assert request.shared_edit_context is (strategy == "guarded")
        flash_wire, readouts = flash.wire(request)
        payload = openai.payload(request)
        assert payload["input"] == flash_wire["context"]
        choices = payload["questions"]
        assert len(choices) == len(flash_wire["questions"])
        answers = []
        vectors = []
        for remote, local in zip(choices, flash_wire["questions"], strict=True):
            assert remote["instructions"] == local["instructions"]
            answer = {"name": remote["name"], "type": remote["type"]}
            if local["categorical"]:
                assert [item["value"] for item in remote["choices"]] == local["options"]
                vector = [1.0] + [0.0] * (len(local["options"]) - 1)
                answer["probabilities"] = [
                    {"value": option, "probability": probability}
                    for option, probability in zip(local["options"], vector, strict=True)
                ]
            else:
                vector = [0.75, 0.25]
                answer["probability"] = vector[1]
            vectors.append(vector)
            answers.append(answer)
        parsed = openai.parse({"model": openai.model, "answers": answers}, ProviderUsage(), request)
        assert parsed.answers == {name: vectors[slot][index] for name, slot, index in readouts}


def test_openai_batches_preservation_checks_with_its_standard_request_budget():
    class ScoredOpenAI(OpenAIDecisionsProvider):
        def evaluate(self, request, *, timeout, max_response_bytes):
            if any(q.name.endswith(".author_intent") for q in request.questions):
                guard_batches.append(self.estimate_request_tokens(request))
            answers = {
                q.name: float(
                    q.name == "material_check.not_requested"
                    or (q.unit_id == "r00001" and q.name.endswith(".keep"))
                    or (q.unit_id != "r00001" and q.name.endswith(".remove"))
                )
                for q in request.questions
            }
            return DecisionResponse(answers, self.model)

    guard_batches = []
    source = "\n".join(
        ["Backup A7 failed at 06:10 UTC."]
        + [
            f"Routine update {index} is a generic courtesy note for everyone reading this message."
            for index in range(16)
        ]
    )
    provider = ScoredOpenAI()
    policy = PruningPolicy.cleanup(
        thorough=True, remove_boilerplate=True, on_provider_error="raise"
    )
    result = Pruner(provider, policy=policy).prune(source)

    assert result.text.strip() == "Backup A7 failed at 06:10 UTC."
    assert len(guard_batches) == 1
    assert 8192 < guard_batches[0] <= provider.capabilities.max_request_tokens
    assert result.stats.attempts == 3


def handler_for(*, mutate=None):
    def handler(request):
        body = json.loads(request.content)
        assert request.headers["authorization"] == "Bearer fake-key"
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


def test_sync_wire_contract_and_caller_owned_client():
    with httpx.Client(transport=httpx.MockTransport(handler_for())) as client:
        provider = OpenAIDecisionsProvider(api_key="fake-key", client=client)
        with Pruner(provider) as pruner:
            result = pruner.prune("Hello!")
        assert result.text == ""
        assert result.stats.usage[0].request_id == "req-fixture"
        assert not client.is_closed
        assert result.cost.pruning_usd is None


def test_async_wire_contract():
    from lessiswise import AsyncPruner

    async def exercise():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler_for()),
        ) as client:
            provider = OpenAIDecisionsProvider(api_key="fake-key", async_client=client)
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
    with httpx.Client(transport=httpx.MockTransport(handler_for(mutate=mutate))) as client:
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


@pytest.mark.parametrize("status,attempts", [(429, 2), (302, 1)])
def test_sdk_leaves_retries_to_the_pruner_and_does_not_read_error_bodies(
    monkeypatch, status, attempts
):
    calls = []

    class ErrorBody(httpx2.SyncByteStream):
        def __iter__(self):
            pytest.fail("The SDK read a rejected response body")
            yield b""

    def rejected(transport, request):
        calls.append(request)
        return httpx2.Response(
            status,
            headers={"retry-after": "0", "location": "https://another.example"},
            stream=ErrorBody(),
        )

    monkeypatch.setattr(httpx2.HTTPTransport, "handle_request", rejected)
    provider = OpenAIDecisionsProvider(api_key="fake-key")
    with Pruner(provider, limits=ExecutionLimits(max_attempts_per_batch=2)) as pruner:
        result = pruner.prune("Hello!")
    assert result.reason == f"http_{status}"
    assert result.stats.attempts == len(calls) == attempts
    assert all(request.url == "https://api.openai.com/v1/decisions" for request in calls)


def test_sdk_stops_reading_when_the_response_exceeds_the_byte_limit(monkeypatch):
    class LargeBody(httpx2.SyncByteStream):
        def __iter__(self):
            yield b"x" * 11
            pytest.fail("The SDK read past the response byte limit")

    def oversized(transport, request):
        return httpx2.Response(200, stream=LargeBody())

    monkeypatch.setattr(httpx2.HTTPTransport, "handle_request", oversized)
    provider = OpenAIDecisionsProvider(api_key="fake-key")
    with Pruner(provider, limits=ExecutionLimits(max_response_bytes=10)) as pruner:
        result = pruner.prune("Hello!")
    assert result.reason == "response_size_limit"


def test_duplicate_json_keys_are_rejected():
    raw = b'{"model":"gpt-6-luna","answers":[],"answers":[]}'
    with httpx.Client(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, content=raw))
    ) as client:
        result = Pruner(
            OpenAIDecisionsProvider(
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
            transport=httpx.MockTransport(handler_for(mutate=mutate)),
        ) as client:
            result = Pruner(
                OpenAIDecisionsProvider(
                    api_key="fake-key",
                    client=client,
                )
            ).prune("Hello!")
            assert result.status == "fallback"


def test_preserve_facts_tone_policy_is_present_in_questions():
    provider = OpenAIDecisionsProvider()
    plan = Pruner(provider, policy=PruningPolicy.preserve_facts(preserve_tone=True)).plan("Hello!")
    assert "sentiment" in plan.requests[0].questions[1].instructions
