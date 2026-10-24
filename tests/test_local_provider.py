import asyncio
import json
import math
from dataclasses import replace

import httpx
import pytest

from lesswise import AsyncPruner, ConfigurationError, ExecutionLimits, Pruner, ResponseError
from lesswise.models import DecisionRequest, Question
from lesswise.providers import LlamaCppProvider

MODEL = "lesswise-decider-0.8b"


def props(*, model=MODEL, context=32768):
    return {"model_alias": model, "default_generation_settings": {"n_ctx": context}}


def row(index=0, *, no=-4.0, yes=-1.0):
    return {
        "index": index,
        "model": MODEL,
        "truncated": False,
        "tokens_evaluated": 100,
        "tokens_predicted": 1,
        "content": "Generated text must never be used as the answer",
        "completion_probabilities": [
            {
                "top_logprobs": [
                    {"token": " B", "logprob": -0.01},
                    {"token": "B", "logprob": yes},
                    {"token": "A", "logprob": no},
                ]
            }
        ],
    }


def request():
    return DecisionRequest("A sample.", (Question("q", "s1", "information", "Is it a sample?"),))


def handler(request):
    assert "authorization" not in request.headers
    if request.url.path == "/props":
        assert request.method == "GET"
        return httpx.Response(200, json=props())
    assert request.url.path == "/completion"
    body = json.loads(request.content)
    assert body["post_sampling_probs"] is False
    assert body["n_predict"] == 1
    assert body["samplers"] == ["temperature"]
    assert body["temperature"] == 0
    answers = [
        row(
            index,
            no=-60 if "consist entirely" in prompt else 0,
            yes=0 if "consist entirely" in prompt else -60,
        )
        for index, prompt in enumerate(body["prompt"])
    ]
    return httpx.Response(200, json=list(reversed(answers)))


def test_exact_label_logprobs_temperature_and_single_result():
    def handle(incoming):
        if incoming.url.path == "/props":
            return httpx.Response(200, json=props())
        payload = json.loads(incoming.content)
        assert payload["prompt"] == [
            "Context:\nA sample.\n\nQuestion: Is it a sample?\nOptions:\n(A) no\n(B) yes\nAnswer: ("
        ]
        return httpx.Response(200, json=row())

    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        provider = LlamaCppProvider(client=client, temperature=2)
        response = provider.evaluate(request(), timeout=1, max_response_bytes=10000)
        assert response.answers["q"] == pytest.approx(1 / (1 + math.exp(-1.5)))
        assert response.usage.input_tokens == 100
        assert response.usage.output_tokens == 1
        provider.close()
        assert not client.is_closed


def test_local_pipeline_batches_and_reorders_results_without_cloud_credentials(monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "must-not-be-sent")
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-be-sent")
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with Pruner(LlamaCppProvider(client=client)) as pruner:
            result = pruner.prune("Hello!")
        assert result.text == ""
        assert result.provenance["provider"] == "local"
        assert result.stats.usage[0].input_tokens == 200
        assert result.stats.usage[0].output_tokens == 2


def test_async_local_inference_and_client_ownership():
    async def exercise():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            provider = LlamaCppProvider(async_client=client)
            assert (await provider.acheck())["context_size"] == 32768
            async with AsyncPruner(provider) as pruner:
                result = await pruner.prune("Hello!")
            assert result.text == ""
            assert not client.is_closed

    asyncio.run(exercise())


@pytest.mark.parametrize(
    "mutate",
    [
        lambda rows: rows[0]["completion_probabilities"][0]["top_logprobs"].pop(),
        lambda rows: rows[0]["completion_probabilities"][0]["top_logprobs"].append(
            {"token": "A", "logprob": -2}
        ),
        lambda rows: rows[0]["completion_probabilities"][0]["top_logprobs"][1].update(
            logprob=float("nan")
        ),
        lambda rows: rows[0].update(truncated=True),
        lambda rows: rows[0].update(index=1),
        lambda rows: rows[0].update(model="other"),
        lambda rows: rows.pop(),
    ],
)
def test_ambiguous_local_scores_or_truncation_retain_the_original(mutate):
    def handle(incoming):
        if incoming.url.path == "/props":
            return httpx.Response(200, json=props())
        rows = [row(0), row(1)]
        mutate(rows)
        return httpx.Response(200, content=json.dumps(rows).encode())

    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        result = Pruner(LlamaCppProvider(client=client)).prune("Hello!")
        assert result.status == "fallback"
        assert result.text == "Hello!"


@pytest.mark.parametrize("server", [props(model="wrong"), props(context=8192)])
def test_local_preflight_rejects_model_or_context_mismatch_before_sending_source(server):
    calls = []

    def handle(incoming):
        calls.append(incoming)
        return httpx.Response(200, json=server)

    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        result = Pruner(LlamaCppProvider(client=client)).prune("Hello!")
    assert result.text == "Hello!"
    assert result.reason in {"local_model_mismatch", "local_context_mismatch"}
    assert [call.url.path for call in calls] == ["/props"]


def test_local_optional_auth_is_explicit():
    def handle(incoming):
        assert incoming.headers["authorization"] == "Bearer local-token"
        return httpx.Response(200, json=props())

    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        assert LlamaCppProvider(client=client, api_key="local-token").check()["model"] == MODEL


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com",
        "http://localhost.evil",
        "http://127.0.0.1:8087/completion",
        "http://user:key@localhost",
        "http://localhost?key=secret",
        "http://localhost:invalid",
    ],
)
def test_local_adapter_requires_a_loopback_origin(url):
    with pytest.raises(ConfigurationError):
        LlamaCppProvider(base_url=url)


def test_explicit_profile_and_planning_work_offline(tmp_path):
    profile = tmp_path / "local.json"
    profile.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "model": {"prompt_format": "decider-plain-v1", "readout_temperature": 1.03},
                "server": {"host": "127.0.0.1", "port": 9999, "alias": MODEL, "context_size": 1024},
            }
        )
    )
    provider = LlamaCppProvider.from_profile(profile)
    assert provider.url == "http://127.0.0.1:9999/completion"
    assert provider.capabilities.max_context_tokens == 1023
    assert Pruner(provider).plan("Hello!").requests
    profile.write_text("{}")
    with pytest.raises(ConfigurationError, match="profile"):
        LlamaCppProvider.from_profile(profile)


def test_missing_label_preserves_reported_batch_usage():
    provider = LlamaCppProvider()
    broken = row()
    broken["completion_probabilities"][0]["top_logprobs"] = []
    with pytest.raises(ResponseError) as raised:
        provider._parse_batch(json.dumps(broken).encode(), request(), None)
    assert raised.value.usage.input_tokens == 100


def test_local_planner_accounts_for_repeated_state_when_splitting_batches():
    provider = LlamaCppProvider()
    text = "Hello! Nice to meet you."
    initial = Pruner(provider).plan(text)
    request = initial.requests[0]
    one_question_budget = max(
        provider.estimate_request_tokens(DecisionRequest(request.state, (question,)))
        for question in request.questions
    )
    provider.capabilities = replace(provider.capabilities, max_request_tokens=one_question_budget)
    split = Pruner(provider).plan(text)
    assert split.skip_reason is None
    assert len(split.requests) == len(request.questions)
    assert all(len(batch.questions) == 1 for batch in split.requests)
    assert all(tokens <= one_question_budget for tokens in split.estimated_input_tokens)


@pytest.mark.parametrize("async_mode", [False, True])
def test_missing_label_retries_with_wider_scores_and_accounts_for_both_attempts(async_mode):
    widths = []

    def handle(incoming):
        if incoming.url.path == "/props":
            return httpx.Response(200, json=props())
        payload = json.loads(incoming.content)
        widths.append(payload["n_probs"])
        rows = [row(i) for i in range(len(payload["prompt"]))]
        if payload["n_probs"] == 64:
            # The space-prefixed ' B' is not a valid substitute for exact B.
            rows[0]["completion_probabilities"][0]["top_logprobs"].pop(1)
        return httpx.Response(200, json=rows)

    if async_mode:

        async def exercise():
            async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
                async with AsyncPruner(LlamaCppProvider(async_client=client)) as pruner:
                    return await pruner.prune("Hello!")

        result = asyncio.run(exercise())
    else:
        with httpx.Client(transport=httpx.MockTransport(handle)) as client:
            with Pruner(LlamaCppProvider(client=client)) as pruner:
                result = pruner.prune("Hello!")

    assert widths == [64, 512]
    assert result.status != "fallback"
    assert result.stats.attempts == 2
    assert sum(u.input_tokens for u in result.stats.usage) == 400
    assert sum(u.output_tokens for u in result.stats.usage) == 4
    assert dict(result.decisions[0].probabilities)["filler"] == pytest.approx(
        1 / (1 + math.exp(-3 / 1.03))
    )


@pytest.mark.parametrize(
    ("width", "limits", "expected_widths", "reason"),
    [
        (64, ExecutionLimits(), [64, 512], "invalid_response"),
        (512, ExecutionLimits(), [512], "invalid_response"),
        (64, ExecutionLimits(max_provider_requests=1), [64], "request_budget"),
        (
            64,
            ExecutionLimits(max_attempts_per_batch=1),
            [64],
            "local_label_scores_incomplete",
        ),
    ],
)
def test_missing_label_recovery_is_bounded_and_respects_execution_limits(
    width, limits, expected_widths, reason
):
    widths = []

    def handle(incoming):
        if incoming.url.path == "/props":
            return httpx.Response(200, json=props())
        payload = json.loads(incoming.content)
        widths.append(payload["n_probs"])
        rows = [row(i) for i in range(len(payload["prompt"]))]
        rows[0]["completion_probabilities"][0]["top_logprobs"].pop(1)
        return httpx.Response(200, json=rows)

    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        result = Pruner(LlamaCppProvider(client=client, top_logprobs=width), limits=limits).prune(
            "Hello!"
        )
    assert widths == expected_widths
    assert result.status == "fallback" and result.text == "Hello!"
    assert result.reason == reason
    assert result.stats.attempts == len(widths)
    assert sum(u.input_tokens for u in result.stats.usage) == 200 * len(widths)


def test_invalid_numeric_scores_do_not_trigger_wider_label_recovery():
    widths = []

    def handle(incoming):
        if incoming.url.path == "/props":
            return httpx.Response(200, json=props())
        payload = json.loads(incoming.content)
        widths.append(payload["n_probs"])
        rows = [row(i) for i in range(len(payload["prompt"]))]
        rows[0]["completion_probabilities"][0]["top_logprobs"][1]["logprob"] = float("nan")
        return httpx.Response(200, content=json.dumps(rows).encode())

    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        result = Pruner(LlamaCppProvider(client=client)).prune("Hello!")
    assert widths == [64]
    assert result.status == "fallback" and result.reason == "invalid_response"


def test_categorical_options_share_one_native_prompt_and_one_distribution():
    options = ("Task content", "Incidental text", "Review material")
    categorical = DecisionRequest(
        "Source data.",
        tuple(
            Question(f"role.{index}", "passage", "information", "Which role?", options, index)
            for index in range(3)
        ),
    )
    provider = LlamaCppProvider(choice_temperature=2)
    payload = provider.payload(categorical)
    assert len(payload["prompt"]) == 1
    assert "(C) Review material" in payload["prompt"][0]
    record = row(no=-4, yes=-1)
    record["completion_probabilities"][0]["top_logprobs"].append({"token": "C", "logprob": -2})
    response = provider._parse_batch(json.dumps(record).encode(), categorical, None)
    assert sum(response.answers.values()) == pytest.approx(1)
    assert response.answers["role.1"] > response.answers["role.2"] > response.answers["role.0"]
    assert response.usage.input_tokens == 100 and response.usage.output_tokens == 1
