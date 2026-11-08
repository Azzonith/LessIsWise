"""Local HTTP/UI contract tests with mocked model scores, never external inference."""

import json
import threading
from dataclasses import replace
from http.client import HTTPConnection
from pathlib import Path

import httpx
import pytest
from test_model_policy import removable_handler

from lesswise.cli import main
from lesswise.errors import ConfigurationError, ProviderError
from lesswise.providers import LlamaCppProvider
from lesswise.web import LocalWebServer, WebApplication, application_from_registry


@pytest.fixture
def local_ui():
    clients = []

    def factory():
        client = httpx.Client(transport=httpx.MockTransport(removable_handler))
        clients.append(client)
        return LlamaCppProvider(client=client)

    application = WebApplication(factory)
    with LocalWebServer(("127.0.0.1", 0), application) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        def request(method, path, body=None, headers=None):
            connection = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
            try:
                connection.request(method, path, body=body, headers=headers or {})
                response = connection.getresponse()
                return response.status, dict(response.getheaders()), response.read()
            finally:
                connection.close()

        try:
            yield application, request
        finally:
            server.shutdown()
            thread.join(timeout=5)
            for client in clients:
                client.close()


def test_ui_assets_and_model_status(local_ui):
    _, request = local_ui
    status, headers, body = request("GET", "/")
    assert status == 200
    assert body.count(b"<textarea") == 2
    assert b'button id="clean"' in body
    assert "script-src 'self'" in headers["Content-Security-Policy"]
    assert headers["Cache-Control"] == "no-store"
    for path in ("/app.js", "/style.css"):
        assert request("GET", path)[0] == 200
    status, _, body = request("GET", "/api/status")
    assert status == 200 and json.loads(body)["ready"] is True
    assert request("GET", "/missing")[0] == 404


def test_fast_passage_endpoint_uses_keep_scores_and_conditional_checks(local_ui):
    from test_keep_scoring import KeepProvider

    application, request = local_ui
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
    assert data["word_pruning"]["passage_execution"] == "loss-then-keep-veto-v1"
    kept, removed = data["decisions"]
    assert kept["scores"]["keep_probability"] == 0.99
    assert kept["scores"]["keep_confirmation"] is None
    assert removed["scores"]["keep_confirmation"] == 0.01
    assert all(r["scores"]["author_request"] is None for r in data["decisions"])


def test_fast_passage_endpoint_rejects_legacy_model_without_inference(local_ui):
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


def test_block_grouping_rejects_legacy_model_without_inference(local_ui):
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
    assert data["decisions"][0]["keep"] is False
    assert data["decisions"][0]["scores"]["removable"] > 0.99
    assert data["decisions"][0]["scores"]["information"] < 0.01


def test_passage_diff_map_tracks_actual_clause_removal_with_unicode(local_ui):
    from test_boilerplate_scope import ScopedProvider

    application, request = local_ui
    original = (
        "🙂 The system moved into another room, and frankly, the artwork looks rather pretty."
    )
    aside = "and frankly, the artwork looks rather pretty"
    provider = ScopedProvider([aside])
    provider.capabilities = replace(provider.capabilities, supports_shared_scoring=True)
    application.provider_factory = lambda: provider
    status, _, body = request(
        "POST",
        "/api/clean",
        json.dumps({"text": original, "remove_boilerplate": True}),
        {"Content-Type": "application/json"},
    )
    data = json.loads(body)
    assert status == 200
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
    original = "Hello there! Keep this supplied material."
    provider = RejectFinalReview(["Hello there!"])
    provider.capabilities = replace(provider.capabilities, supports_shared_scoring=True)
    application.provider_factory = lambda: provider
    status, _, body = request(
        "POST",
        "/api/clean",
        json.dumps({"text": original, "remove_boilerplate": True}),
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
    monkeypatch.setattr("lesswise.web.serve", lambda **kwargs: calls.append(kwargs))
    assert main(["web", "--port", "9090", "--local-profile", "local.json"]) == 0
    assert calls == [{"port": 9090, "profile_path": Path("local.json"), "models_path": None}]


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


@pytest.mark.parametrize("model", ["unregistered", "../local/llama-profile.json", [], 4])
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


def test_model_registry_loads_offline_and_rejects_invalid_configuration(tmp_path):
    root = Path(__file__).resolve().parents[1]
    application = application_from_registry(root / "local/ui-models.json")
    assert application.default_model == "decider-4b-shared"
    assert set(application.models) == {"decider-4b-shared", "decider-4b", "decider-0.8b"}
    broken = tmp_path / "models.json"
    broken.write_text(json.dumps({"schema_version": 1, "models": [], "default": "missing"}))
    with pytest.raises(ConfigurationError):
        application_from_registry(broken)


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
