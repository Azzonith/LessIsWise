"""Local HTTP/UI contract tests with mocked model scores, never external inference."""

import json

import httpx2
import pytest
from fastapi.testclient import TestClient
from test_inline_pruning import InlineMockProvider
from test_openai_passages import passage_response

from lessiswise.cli import main
from lessiswise.errors import ProviderError
from lessiswise.web import WebApplication, create_demo_app


class RemovableProvider(InlineMockProvider):
    def __init__(self):
        super().__init__(drop_phrases=("",), max_context_tokens=32767)

    def check(self, *, timeout):
        return {"model": self.model}

    def close(self):
        pass


@pytest.fixture
def local_ui():
    application = WebApplication(RemovableProvider)
    app = create_demo_app(application, port=8088)
    with TestClient(app, base_url="http://127.0.0.1:8088") as browser:

        def request(method, path, body=None, headers=None):
            response = browser.request(method, path, content=body, headers=headers)
            return response.status_code, response.headers, response.content

        yield application, request


def test_ui_assets_and_model_status(local_ui):
    _, request = local_ui
    status, headers, body = request("GET", "/")
    assert status == 200
    assert body.count(b"<textarea") == 2
    assert b"<title>LessIsWise" in body
    assert b'button id="clean"' in body
    assert b"two_stage" not in body
    assert b'id="thorough"' in body
    assert b'id="goal"' in body
    assert b'id="granularity"' not in body
    assert b'id="max-output-tokens"' in body
    assert b'placeholder="No limit"' in body
    assert b'id="min-keep-probability"' in body
    assert b"maxlength" not in body
    assert b"sentences-fast" not in body
    assert b'value="words"' not in body
    assert "script-src 'self'" in headers["Content-Security-Policy"]
    assert headers["Cache-Control"] == "no-store"
    for path in ("/app.js", "/style.css"):
        assert request("GET", path)[0] == 200
    status, _, body = request("GET", "/api/status")
    data = json.loads(body)
    assert status == 200 and data["ready"] is True
    assert data["limits"] == {
        "input_characters": 100_000,
        "request_bytes": 1_000_000,
        "context_tokens": 32_767,
    }
    assert request("GET", "/missing")[0] == 404


def test_clean_timing_diagnostics_are_opt_in(local_ui):
    application, request = local_ui

    class TimedProvider(RemovableProvider):
        enabled = False

        def enable_timings(self):
            self.enabled = True

        def timings(self):
            assert self.enabled
            return [{"batches": [{"sequence_tokens": [450]}]}]

    application.provider_factory = TimedProvider
    headers = {"Content-Type": "application/json"}
    payload = {"text": "Hello! Server A7 failed."}
    status, _, body = request("POST", "/api/clean", json.dumps(payload), headers)
    assert status == 200
    plain = json.loads(body)
    assert "timings" not in plain
    traced = payload | {"include_timings": True}
    status, _, body = request("POST", "/api/clean", json.dumps(traced), headers)
    assert status == 200
    result = json.loads(body)
    assert result["timings"] == [{"batches": [{"sequence_tokens": [450]}]}]
    for field in ("text", "source_map", "work", "decisions"):
        assert result[field] == plain[field]


def test_clean_rejects_non_boolean_timing_flag_before_provider_creation(local_ui):
    application, request = local_ui
    application.provider_factory = lambda: pytest.fail("Invalid timing flag reached the model")
    status, _, _ = request(
        "POST",
        "/api/clean",
        json.dumps({"text": "Hello!", "include_timings": "yes"}),
        {"Content-Type": "application/json"},
    )
    assert status == 400


def test_clean_endpoint_returns_actual_model_decisions(local_ui):
    _, request = local_ui
    status, _, body = request(
        "POST",
        "/api/clean",
        json.dumps({"text": "A technical passage, not a greeting."}),
        {"Content-Type": "application/json"},
    )
    data = json.loads(body)
    assert status == 200
    assert data["profile"] == "unified"
    assert data["text"] == ""
    assert data["source_map"] == []
    assert data["limit_notices"] == []
    assert data["decisions"][0]["keep"] is False
    assert data["decisions"][0]["scores"]["removable"] > 0.89
    assert data["decisions"][0]["scores"]["keep"] < 0.1


@pytest.mark.parametrize(
    "text",
    ["", " ", None, 123, "x" * 100_001],
    ids=["empty", "whitespace", "null", "number", "too_long"],
)
def test_invalid_input_is_rejected_before_model_access(local_ui, text):
    application, request = local_ui
    application.provider_factory = lambda: pytest.fail("Invalid input reached the model")
    status, _, _ = request(
        "POST", "/api/clean", json.dumps({"text": text}), {"Content-Type": "application/json"}
    )
    assert status == 400


def test_http_rejects_other_origins_hosts_and_bad_bodies(local_ui):
    _, request = local_ui
    assert request("GET", "/", headers={"Host": "another.example"})[0] == 403
    assert (
        request(
            "POST",
            "/api/clean",
            "{}",
            {"Origin": "https://another.example", "Content-Type": "application/json"},
        )[0]
        == 403
    )
    assert request("POST", "/api/clean", "text")[0] == 415
    assert request("POST", "/api/clean", "{broken", {"Content-Type": "application/json"})[0] == 400
    assert (
        request(
            "POST",
            "/api/clean",
            headers={"Content-Type": "application/json", "Content-Length": "-1"},
        )[0]
        == 413
    )


def test_model_failure_and_busy_are_errors_not_successful_unchanged_text(local_ui):
    application, request = local_ui
    payload = json.dumps({"text": "Original input."})
    headers = {"Content-Type": "application/json"}
    application._running.acquire()
    try:
        assert request("POST", "/api/clean", payload, headers)[0] == 409
    finally:
        application._running.release()

    def offline():
        raise ProviderError("connection_failed")

    application.provider_factory = offline
    status, _, body = request("POST", "/api/clean", payload, headers)
    assert status == 502
    assert "text" not in json.loads(body)
    assert not application._running.locked()


def test_web_cli_dispatch(monkeypatch):
    calls = []
    monkeypatch.setattr("lessiswise.web.serve", lambda **kwargs: calls.append(kwargs))
    assert main(["web", "--port", "9090"]) == 0
    assert main(["web", "--openai"]) == 0
    assert calls == [{"port": 9090}, {"port": 8088}]


def test_model_selection_routes_readiness_and_cleaning_to_selected_factory(local_ui):
    application, request = local_ui
    calls = []

    def another_model():
        calls.append("another")
        return application.provider_factory()

    application.models["another"] = ("Another local model", another_model)
    status, _, body = request("GET", "/api/models")
    assert status == 200
    assert json.loads(body) == {
        "default": "default",
        "models": [
            {"id": "default", "label": "Local model"},
            {"id": "another", "label": "Another local model"},
        ],
    }
    assert not calls
    status, _, body = request("GET", "/api/status?model=another")
    assert status == 200 and json.loads(body)["selected"] == "another"
    status, _, body = request(
        "POST",
        "/api/clean",
        json.dumps({"text": "A passage.", "model": "another"}),
        {"Content-Type": "application/json"},
    )
    assert status == 200 and json.loads(body)["selected"] == "another"
    assert calls == ["another", "another"]


@pytest.mark.parametrize(
    "thorough,threshold",
    [(True, 0.7), (False, 0.8)],
)
def test_openai_ui_routes_to_decisions_with_server_credentials(
    local_ui, monkeypatch, thorough, threshold
):
    application, request = local_ui
    calls = []

    def decisions(transport, outgoing):
        assert outgoing.url == "https://api.openai.com/v1/decisions"
        assert outgoing.headers["authorization"] == "Bearer fake-key"
        body = json.loads(outgoing.content)
        assert "<s1>The VPN disconnects every five minutes.</s1>" in body["input"]
        calls.append(body)
        answers = []
        for question in body["questions"]:
            answer = {"name": question["name"], "type": question["type"]}
            if question["type"] == "choice":
                answer["probabilities"] = [
                    {"value": option["value"], "probability": float(index == 0)}
                    for index, option in enumerate(question["choices"])
                ]
            else:
                answer["probability"] = 0
            answers.append(answer)
        return httpx2.Response(200, json={"model": body["model"], "answers": answers})

    monkeypatch.setattr(httpx2.HTTPTransport, "handle_request", decisions)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    application.add_openai()
    _, _, body = request("GET", "/api/models")
    models = json.loads(body)
    assert models["default"] == "default"
    assert models["models"][-1] == {
        "id": "openai",
        "label": "OpenAI · gpt-6-luna",
        "remote": True,
    }

    _, _, body = request("GET", "/api/status?model=openai")
    status = json.loads(body)
    assert not status["ready"]
    assert "OPENAI_API_KEY" in status["error"]
    monkeypatch.setenv("OPENAI_API_KEY", "fake-key")
    _, _, body = request("GET", "/api/status?model=openai")
    status = json.loads(body)
    assert status["ready"]
    assert not calls
    assert b"fake-key" not in body

    source = "The VPN disconnects every five minutes."
    status_code, _, body = request(
        "POST",
        "/api/clean",
        json.dumps(
            {
                "model": "openai",
                "text": source,
                "thorough": thorough,
                "passage_threshold": threshold,
                "remove_contact_details": True,
            }
        ),
        {"Content-Type": "application/json"},
    )
    assert status_code == 200
    result = json.loads(body)
    assert result["selected"] == "openai"
    expected_prompt = "inline-marked-spans-v1"
    assert result["prompt_version"] == expected_prompt
    assert result["text"] == source
    choices = [q for call in calls for q in call["questions"] if q["type"] == "choice"]
    assert choices
    assert all(len(q["choices"]) >= 2 for q in choices)


def test_openai_ui_defaults_to_numbered_passage_selection(local_ui, monkeypatch):
    application, request = local_ui
    application.add_openai()
    monkeypatch.setenv("OPENAI_API_KEY", "fake-key")
    calls = []

    def respond(transport, outgoing):
        assert outgoing.url == "https://api.openai.com/v1/responses"
        assert outgoing.headers["authorization"] == "Bearer fake-key"
        calls.append(json.loads(outgoing.content))
        return httpx2.Response(200, json=passage_response("gpt-6-luna", [1]))

    monkeypatch.setattr(httpx2.HTTPTransport, "handle_request", respond)
    status, _, body = request(
        "POST",
        "/api/clean",
        json.dumps(
            {"model": "openai", "text": "Hello! The VPN drops.", "remove_boilerplate": True}
        ),
        {"Content-Type": "application/json"},
    )
    result = json.loads(body)
    assert status == 200 and result["text"] == "The VPN drops."
    assert len(calls) == result["work"]["requests"] == 1
    assert result["passage_pruning"]["removal_rule"] == "complete_sentence_selection"
    assert result["decisions"][0]["scores"]["removable"] is None


@pytest.mark.parametrize("model", ["unregistered", "../local/example-profile.json", [], 4])
def test_unregistered_models_cannot_choose_files_or_silently_fall_back(local_ui, model):
    application, request = local_ui
    application.provider_factory = lambda: pytest.fail("Unknown model reached inference")
    status, _, _ = request(
        "POST",
        "/api/clean",
        json.dumps({"text": "A passage.", "model": model}),
        {"Content-Type": "application/json"},
    )
    assert status == 400
    assert request("GET", "/api/status?model=unregistered")[0] == 400


@pytest.mark.parametrize("mode", ["words", "characters", [], None])
def test_invalid_pruning_mode_does_not_reach_provider(local_ui, mode):
    application, request = local_ui
    application.provider_factory = lambda: pytest.fail("Invalid mode reached the model")
    assert (
        request(
            "POST",
            "/api/clean",
            json.dumps({"text": "Some text.", "mode": mode}),
            {"Content-Type": "application/json"},
        )[0]
        == 400
    )


@pytest.mark.parametrize("value", ["true", 1, None])
def test_contact_option_rejects_non_boolean_values_before_inference(local_ui, value):
    application, request = local_ui
    application.provider_factory = lambda: pytest.fail("Invalid contact policy reached inference")
    assert (
        request(
            "POST",
            "/api/clean",
            json.dumps({"text": "Text", "remove_contact_details": value}),
            {"Content-Type": "application/json"},
        )[0]
        == 400
    )


@pytest.mark.parametrize("value", ["true", 1, None])
def test_boilerplate_option_rejects_non_boolean_values(local_ui, value):
    application, request = local_ui
    application.provider_factory = lambda: pytest.fail("Invalid scope reached inference")
    assert (
        request(
            "POST",
            "/api/clean",
            json.dumps({"text": "Text", "remove_boilerplate": value}),
            {"Content-Type": "application/json"},
        )[0]
        == 400
    )


@pytest.mark.parametrize(
    "value", [None, True, "0.8", [], 0.49, 1.01, 10**400, float("nan"), float("inf")]
)
def test_invalid_threshold_is_rejected_before_model_access(local_ui, value):
    application, request = local_ui
    application.provider_factory = lambda: pytest.fail("Invalid threshold reached inference")
    status, _, _ = request(
        "POST",
        "/api/clean",
        json.dumps({"text": "A passage.", "passage_threshold": value}),
        {"Content-Type": "application/json"},
    )
    assert status == 400


def test_threshold_changes_actual_passage_decisions_and_is_reported(local_ui):
    _, request = local_ui
    for threshold, expected in ((0.5, ""), (1, "A passage.")):
        status, _, body = request(
            "POST",
            "/api/clean",
            json.dumps({"text": "A passage.", "passage_threshold": threshold}),
            {"Content-Type": "application/json"},
        )
        data = json.loads(body)
        assert status == 200 and data["text"] == expected
        assert data["thresholds"]["passage"] == threshold
