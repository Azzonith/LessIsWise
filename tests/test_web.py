"""Local HTTP/UI contract tests with mocked model scores, never external inference."""

import json
from dataclasses import replace

import httpx2
import pytest
from fastapi.testclient import TestClient
from test_model_policy import RemovableProvider
from test_openai_passages import passage_response

from lessiswise.cli import main
from lessiswise.errors import ProviderError
from lessiswise.web import WebApplication, create_demo_app


@pytest.fixture
def local_ui():
    application = WebApplication(RemovableProvider, shared_scoring=False)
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
    assert b'value="two_stage" selected>Two-stage (default)</option>' in body
    assert b'id="thorough"' in body
    assert b'id="goal"' in body
    assert b'id="granularity"' in body
    assert b'id="max-output-tokens"' in body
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


@pytest.mark.parametrize(
    "options",
    [
        {"guard_batch_tokens": False},
        {"guard_batch_tokens": 6144, "mode": "words"},
        {"guard_batch_tokens": 6144, "block_first": True},
    ],
)
def test_guard_batch_override_requires_guarded_passages_and_an_integer(local_ui, options):
    application, request = local_ui
    application.provider_factory = lambda: pytest.fail("Invalid guard limit reached the model")
    status, _, _ = request(
        "POST",
        "/api/clean",
        json.dumps({"text": "Hello!", **options}),
        {"Content-Type": "application/json"},
    )
    assert status == 400


def test_fast_passage_endpoint_uses_keep_scores_and_conditional_checks(local_ui):
    from test_keep_scoring import KeepProvider

    application, request = local_ui
    application.shared_scoring = True
    provider = KeepProvider(["Generic notice."])
    application.provider_factory = lambda: provider
    status, _, body = request(
        "POST",
        "/api/clean",
        json.dumps(
            {
                "text": "Keep this case.\nGeneric notice.",
                "mode": "sentences-fast",
                "remove_boilerplate": True,
            }
        ),
        {"Content-Type": "application/json"},
    )
    data = json.loads(body)
    assert status == 200 and data["text"] == "Keep this case.\n"
    assert data["mode"] == "sentences" and data["passage_strategy"] == "keep-veto"
    assert data["word_pruning"]["passage_execution"] == "loss-then-keep-veto-v2"
    kept, removed = data["decisions"]
    assert kept["scores"]["keep_probability"] == 0.99
    assert kept["scores"]["keep_confirmation"] is None
    assert removed["scores"]["keep_confirmation"] == 0.01
    assert all(r["scores"]["author_request"] is None for r in data["decisions"])


def test_fast_passage_endpoint_rejects_nonshared_provider_without_inference(local_ui):
    _, request = local_ui
    status, _, body = request(
        "POST",
        "/api/clean",
        json.dumps({"text": "Keep this case.", "mode": "sentences-fast"}),
        {"Content-Type": "application/json"},
    )
    assert status == 400 and "shared-scoring" in json.loads(body)["error"]


@pytest.mark.parametrize("mode", ["sentences", "words"])
def test_block_grouping_routes_to_hierarchy_and_retained_text_words(local_ui, mode):
    from test_block_pruning import BlocksProvider

    application, request = local_ui
    application.shared_scoring = True
    text = "Generic notice.\n\nKeep this case."
    provider = BlocksProvider(boilerplate=["Generic notice."], fine_after=["Keep case."])
    application.provider_factory = lambda: provider
    status, _, body = request(
        "POST",
        "/api/clean",
        json.dumps({"text": text, "mode": mode, "block_first": True, "remove_boilerplate": True}),
        {"Content-Type": "application/json"},
    )
    data = json.loads(body)
    assert status == 200 and data["passage_strategy"] == "block-first"
    assert data["text"] == ("Keep case." if mode == "words" else "Keep this case.")
    assert data["word_pruning"]["block_pruning"]["block_count"] == 2
    assert data["source_map"]


def test_block_grouping_rejects_nonshared_provider_without_inference(local_ui):
    _, request = local_ui
    status, _, body = request(
        "POST",
        "/api/clean",
        json.dumps({"text": "Keep this.", "block_first": True}),
        {"Content-Type": "application/json"},
    )
    assert status == 400 and "shared-scoring" in json.loads(body)["error"]


@pytest.mark.parametrize(
    "payload", [{"block_first": "yes"}, {"block_first": True, "mode": "sentences-fast"}]
)
def test_invalid_block_settings_fail_before_provider_access(local_ui, payload):
    application, request = local_ui
    application.provider_factory = lambda: pytest.fail("Invalid request reached the provider")
    status, _, _ = request(
        "POST",
        "/api/clean",
        json.dumps({"text": "Keep this.", **payload}),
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
    assert data["profile"] == "model-v1"
    assert data["text"] == ""
    assert data["source_map"] == []
    assert data["limit_notices"] == []
    assert data["decisions"][0]["keep"] is False
    assert data["decisions"][0]["scores"]["removable"] > 0.99
    assert data["decisions"][0]["scores"]["information"] < 0.01


@pytest.mark.parametrize("mode", ["sentences", "words"])
def test_api_reports_a_passage_limit_before_model_calls(local_ui, mode):
    from test_boilerplate_scope import ScopedProvider

    application, request = local_ui
    application.shared_scoring = True
    provider = ScopedProvider()
    provider.capabilities = replace(provider.capabilities, supports_shared_scoring=True)
    application.provider_factory = lambda: provider
    original = "Record failed.\n" * 513
    status, _, body = request(
        "POST",
        "/api/clean",
        json.dumps({"text": original, "mode": mode, "thorough": mode == "sentences"}),
        {"Content-Type": "application/json"},
    )
    data = json.loads(body)
    assert status == 200 and data["status"] == "skipped"
    assert data["text"] == original and not provider.calls
    assert data["limit_notices"] == [
        {"stage": "passages", "reason": "word_candidate_limit", "maximum": 512}
    ]


def test_api_reports_word_limit_with_the_completed_passage_result(local_ui):
    from test_boilerplate_scope import ScopedProvider

    application, request = local_ui
    provider = ScopedProvider(["Generic notice."])
    application.provider_factory = lambda: provider
    retained = "Record " * 270 + "needs review."
    status, _, body = request(
        "POST",
        "/api/clean",
        json.dumps(
            {"text": f"Generic notice.\n{retained}", "mode": "words", "remove_boilerplate": True}
        ),
        {"Content-Type": "application/json"},
    )
    data = json.loads(body)
    assert status == 200 and data["status"] == "pruned"
    assert data["text"] == retained
    assert data["limit_notices"] == [
        {"stage": "word_edits", "reason": "word_candidate_limit", "maximum": 512}
    ]


@pytest.mark.parametrize("thorough", [False, True])
def test_passage_diff_map_tracks_actual_clause_removal_with_unicode(local_ui, thorough):
    from test_boilerplate_scope import ScopedProvider
    from test_inline_pruning import InlineMockProvider

    application, request = local_ui
    application.shared_scoring = True
    original = (
        "🙂 The system moved into another room, and frankly, the artwork looks rather pretty."
    )
    aside = "and frankly, the artwork looks rather pretty"
    if thorough:
        provider = ScopedProvider([aside])
        provider.capabilities = replace(provider.capabilities, supports_shared_scoring=True)
    else:
        provider = InlineMockProvider()
    application.provider_factory = lambda: provider
    status, _, body = request(
        "POST",
        "/api/clean",
        json.dumps({"text": original, "remove_boilerplate": True, "thorough": thorough}),
        {"Content-Type": "application/json"},
    )
    data = json.loads(body)
    assert status == 200
    if not thorough:
        assert data["text"] == original and data["work"]["requests"] == 1
        return
    assert data["text"] == "🙂 The system moved into another room."
    source_map = data["source_map"]
    for entry in source_map:
        assert entry["source"] is not None
        source, output = entry["source"], entry["output"]
        assert (
            original[source["start"] : source["end"]]
            == data["text"][output["start"] : output["end"]]
        )
    removed = original[source_map[0]["source"]["end"] : source_map[1]["source"]["start"]]
    assert removed == ", " + aside
    assert original[source_map[-1]["source"]["start"] :] == "."


def test_passage_diff_uses_final_output_when_review_rejects_proposed_deletions(local_ui):
    from test_boilerplate_scope import ScopedProvider

    class RejectFinalReview(ScopedProvider):
        def evaluate(self, request, **kwargs):
            response = super().evaluate(request, **kwargs)
            answers = dict(response.answers)
            for question in request.questions:
                if question.unit_id == "material_check":
                    answers[question.name] = 0.98 if question.option_index == 2 else 0.01
            return replace(response, answers=answers)

    application, request = local_ui
    application.shared_scoring = True
    original = "Hello there! Keep this supplied material."
    provider = RejectFinalReview(["Hello there!"])
    provider.capabilities = replace(provider.capabilities, supports_shared_scoring=True)
    application.provider_factory = lambda: provider
    status, _, body = request(
        "POST",
        "/api/clean",
        json.dumps({"text": original, "remove_boilerplate": True, "thorough": True}),
        {"Content-Type": "application/json"},
    )
    data = json.loads(body)
    assert status == 200 and data["text"] == original
    assert data["word_pruning"]["final_material_check"]["passed"] is False
    assert data["source_map"] == [
        {"output": {"start": 0, "end": len(original)}, "source": {"start": 0, "end": len(original)}}
    ]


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
    "mode,thorough,threshold",
    [("sentences", True, 0.7), ("words", False, 0.7), ("sentences", False, 0.8)],
)
def test_openai_ui_routes_to_decisions_with_server_credentials(
    local_ui, monkeypatch, mode, thorough, threshold
):
    application, request = local_ui
    application.shared_scoring = True
    calls = []

    def decisions(transport, outgoing):
        assert outgoing.url == "https://api.openai.com/v1/decisions"
        assert outgoing.headers["authorization"] == "Bearer fake-key"
        body = json.loads(outgoing.content)
        if mode == "sentences" and not thorough:
            assert "<s1>The VPN disconnects every five minutes.</s1>" in body["input"]
        else:
            assert body["input"].startswith(
                "Original message:\nThe VPN disconnects every five minutes."
            )
        calls.append(body)
        answers = []
        for question in body["questions"]:
            answer = {"name": question["name"], "type": question["type"]}
            if question["type"] == "choice":
                # Word edits put dispensable wording first and substantive content second.
                selected_option = 1 if question["name"].startswith("e") else 0
                answer["probabilities"] = [
                    {"value": option["value"], "probability": float(index == selected_option)}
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
    assert status["ready"] and status["supports_block_passages"]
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
                "mode": mode,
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
    expected_prompt = (
        "inline-marked-spans-v1"
        if mode == "sentences" and not thorough
        else "shared-span-actions-v3"
    )
    assert result["shared_scoring"] and result["prompt_version"] == expected_prompt
    assert result["text"] == source
    choices = [q for call in calls for q in call["questions"] if q["type"] == "choice"]
    assert choices
    assert all(len(q["choices"]) >= 2 for q in choices)


def test_openai_ui_defaults_to_numbered_passage_selection(local_ui, monkeypatch):
    application, request = local_ui
    application.shared_scoring = True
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
    assert result["word_pruning"]["removal_rule"] == "complete_sentence_selection"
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


def test_word_mode_endpoint_exposes_per_word_scores_and_review_work(local_ui):
    from test_boilerplate_scope import ScopedProvider

    application, request = local_ui
    expected = "My app is not working."
    application.provider_factory = lambda: ScopedProvider(fine_after=[expected])
    status, _, body = request(
        "POST",
        "/api/clean",
        json.dumps(
            {
                "text": "My app is, unfortunately, not working.",
                "mode": "words",
                "word_threshold": 0.8,
            }
        ),
        {"Content-Type": "application/json"},
    )
    data = json.loads(body)
    assert status == 200 and data["text"] == expected
    assert data["mode"] == "words" and data["profile"] == "word-v1"
    assert data["word_pruning"]["checks"][0]["passed"]
    assert data["work"]["questions"] > len(data["decisions"])
    assert data["work"]["model_input_tokens"] == 100 * data["work"]["requests"]
    assert any(row["passage"] == "unfortunately" and not row["keep"] for row in data["decisions"])


def test_word_diff_map_composes_passage_and_word_removals_in_original_coordinates(local_ui):
    from test_boilerplate_scope import ScopedProvider

    application, request = local_ui
    application.shared_scoring = True
    original = "🙂 Keep this case.\r\nGeneric notice.\r\nID: AB-42"
    expected = "🙂 Keep case.\r\nID: AB-42"
    provider = ScopedProvider(["Generic notice."], [expected])
    provider.capabilities = replace(provider.capabilities, supports_shared_scoring=True)
    application.provider_factory = lambda: provider
    status, _, body = request(
        "POST",
        "/api/clean",
        json.dumps({"text": original, "mode": "words", "remove_boilerplate": True}),
        {"Content-Type": "application/json"},
    )
    data = json.loads(body)
    assert status == 200 and data["text"] == expected
    assert data["word_pruning"]["scope_removals"]
    assert any(row["passage"] == "this" and not row["keep"] for row in data["decisions"])
    kept = set()
    for entry in data["source_map"]:
        source, output = entry["source"], entry["output"]
        value = data["text"][output["start"] : output["end"]]
        if source is None:
            assert value.isspace()
        else:
            assert original[source["start"] : source["end"]] == value
            kept.update(range(source["start"], source["end"]))
    removed = "".join(char for index, char in enumerate(original) if index not in kept)
    assert "this" in removed and "Generic notice." in removed
    assert 0 in kept and "AB-42" not in removed


@pytest.mark.parametrize("mode", ["characters", [], None])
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


def test_boilerplate_option_returns_successfully_empty_output(local_ui):
    from test_boilerplate_scope import ScopedProvider

    application, request = local_ui
    text = "A reusable administrative notice."
    application.provider_factory = lambda: ScopedProvider([text])
    status, _, body = request(
        "POST",
        "/api/clean",
        json.dumps({"text": text, "mode": "words", "remove_boilerplate": True}),
        {"Content-Type": "application/json"},
    )
    data = json.loads(body)
    assert status == 200 and data["text"] == ""
    assert data["remove_boilerplate"] is True
    assert data["word_pruning"]["scope_removals"]


def test_contact_option_is_independent_and_reaches_model_passage_decisions(local_ui):
    from test_boilerplate_scope import ScopedProvider

    application, request = local_ui
    contact = "Email: reporter@example.test"
    application.provider_factory = lambda: ScopedProvider(contacts=[contact])
    status, _, body = request(
        "POST",
        "/api/clean",
        json.dumps({"text": contact, "mode": "words", "remove_contact_details": True}),
        {"Content-Type": "application/json"},
    )
    data = json.loads(body)
    assert status == 200 and data["text"] == ""
    assert data["remove_contact_details"] is True and data["remove_boilerplate"] is False
    assert data["word_pruning"]["role_passages"][0]["role"] == "redundant_contact"
    _, _, html = request("GET", "/")
    assert b'id="remove-contact-details" aria-describedby="contact-note"' in html
    assert b'id="remove-contact-details" checked' not in html
    assert b"Remove contact details" in html
    assert b"ticket metadata" not in html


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


@pytest.mark.parametrize("key", ["passage_threshold", "word_threshold"])
@pytest.mark.parametrize(
    "value", [None, True, "0.8", [], 0.49, 1.01, 10**400, float("nan"), float("inf")]
)
def test_invalid_threshold_is_rejected_before_model_access(local_ui, key, value):
    application, request = local_ui
    application.provider_factory = lambda: pytest.fail("Invalid threshold reached inference")
    status, _, _ = request(
        "POST",
        "/api/clean",
        json.dumps({"text": "A passage.", key: value}),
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


@pytest.mark.parametrize("threshold,removed", [(0.8, True), (0.95, False), (1, False)])
@pytest.mark.parametrize("shared", [False, True])
def test_word_threshold_reaches_passage_first_word_gates(local_ui, threshold, removed, shared):
    from test_word_pruning import EditProvider

    application, request = local_ui
    application.shared_scoring = shared
    original, edited = "alpha as such omega.", "alpha omega."

    class StagedEditProvider(EditProvider):
        def evaluate(self, request, **kwargs):
            response = super().evaluate(request, **kwargs)
            answers = dict(response.answers)
            for q in request.questions:
                if len(q.options) == 4:
                    answers[q.name] = 0.97 if q.option_index == 0 else 0.01
                elif q.unit_id.startswith("r") and not q.unit_id.startswith("review"):
                    if q.options:
                        answers[q.name] = (
                            1 - 0.01 * (len(q.options) - 1) if q.option_index == 0 else 0.01
                        )
                    else:
                        answers[q.name] = 0.01 if q.name.endswith(".author_intent") else 0.99
                elif q.unit_id == "material_check":
                    answers[q.name] = 0.98 if q.option_index == 0 else 0.01
                elif q.unit_id == "document_review":
                    answers[q.name] = 0.01
            return replace(response, answers=answers)

    provider = StagedEditProvider([edited])
    provider.capabilities = replace(
        provider.capabilities, supports_choice_readout=True, supports_shared_scoring=shared
    )
    application.provider_factory = lambda: provider
    status, _, body = request(
        "POST",
        "/api/clean",
        json.dumps({"text": original, "mode": "words", "word_threshold": threshold}),
        {"Content-Type": "application/json"},
    )
    data = json.loads(body)
    assert status == 200 and data["text"] == (edited if removed else original)
    assert data["thresholds"]["word_loss"] == pytest.approx(1 - threshold)
    assert data["word_pruning"]["word_thresholds"]["delete"] == threshold
    assert data["word_pruning"]["stages"]["passages"]["count"] > 0
    assert provider.calls[0]["edits"][0]["assessment"] == "passage_role_edit"
