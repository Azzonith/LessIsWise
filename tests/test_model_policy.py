"""Mechanical model-driven routing checks, not a semantic accuracy benchmark."""

import json

import httpx
import pytest
from test_local_provider import props, row

from lesswise import Pruner, PruningPolicy, SourceRange
from lesswise.cli import main
from lesswise.models import Unit
from lesswise.providers import LlamaCppProvider
from lesswise.rendering import validate_mapping


def removable_handler(request):
    if request.url.path == "/props":
        return httpx.Response(200, json=props())
    prompts = json.loads(request.content)["prompt"]
    return httpx.Response(
        200,
        json=[
            row(
                i,
                no=-20 if "Question: Is the selected" in prompt else 0,
                yes=0 if "Question: Is the selected" in prompt else -20,
            )
            for i, prompt in enumerate(prompts)
        ],
    )


def test_every_passage_reaches_model_without_social_or_semantic_gates(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("The model-driven path must not use social rules.")

    monkeypatch.setattr("lesswise.planning.social_candidate", forbidden)
    monkeypatch.setattr("lesswise.providers.llama_cpp.social_candidate", forbidden)
    monkeypatch.setattr("lesswise.providers.llama_cpp.social_profile", forbidden)
    monkeypatch.setattr("lesswise.policy.social_profile", forbidden)
    text = "# Incident\r\n\r\nDo not delete the cache.\r\n\r\n```\r\nexit(1)\r\n```\r\n"
    with httpx.Client(transport=httpx.MockTransport(removable_handler)) as client:
        with Pruner(LlamaCppProvider(client=client), policy=PruningPolicy.model_driven()) as pruner:
            plan = pruner.plan(text)
            assert all(unit.eligible for unit in plan.units)
            questions = [q for request in plan.requests for q in request.questions]
            assert len(questions) == 2 * len(plan.units)
            payload = pruner.provider.payload(plan.requests[0])
            for prompt in payload["prompt"]:
                assert f"Document:\n{text}\n\nSelected passage:\n" in prompt
                assert "source_sha256" not in prompt
            # Deliberately wrong model scores must remain visible as wrong decisions;
            # no lexical fallback may silently override them in this experiment.
            result = pruner.prune(text)
    assert all(not decision.keep for decision in result.decisions)
    assert result.provenance["policy"]["profile"] == "model-v1"
    assert result.provenance["policy"]["calibrated"] is False
    assert any("uncalibrated majority" in warning for warning in result.warnings)


def test_explicit_caller_protection_survives_model_driven_mode():
    text = "Keep this exact text.\r\n\r\nAn unprotected passage."
    protected = SourceRange(0, len("Keep this exact text."))
    with httpx.Client(transport=httpx.MockTransport(removable_handler)) as client:
        with Pruner(LlamaCppProvider(client=client), policy=PruningPolicy.model_driven()) as pruner:
            plan = pruner.plan(text, protected_ranges=(protected,))
            assert plan.units[0].protections == ("caller_protected",)
            assert all(q.unit_id != plan.units[0].id for r in plan.requests for q in r.questions)
            result = pruner.prune(text, protected_ranges=(protected,))
    assert result.text == "Keep this exact text."
    validate_mapping(text, result.text, result.source_map)


@pytest.mark.parametrize(
    ("removable", "information", "keep"),
    [(0.9, 0.1, False), (0.5, 0.1, True), (0.9, 0.5, True), (0.9, 0.9, True)],
)
def test_deletion_requires_both_model_votes_and_keeps_ties(removable, information, keep):
    unit = Unit("u", SourceRange(0, 1), 0)
    decision = PruningPolicy.model_driven().decide(
        unit, {"u.filler": removable, "u.information": information}
    )
    assert decision.keep is keep


def test_tone_preservation_reaches_local_model_question():
    provider = LlamaCppProvider()
    plan = Pruner(provider, policy=PruningPolicy.model_driven(preserve_tone=True)).plan("Hello!")
    prompts = provider.payload(plan.requests[0])["prompt"]
    assert "sentiment, tone, or social meaning" in prompts[1]


def test_model_driven_cli_uses_profile_defaults(tmp_path, monkeypatch, capsys):
    source = tmp_path / "input.txt"
    source.write_text("An unprotected passage.")
    with httpx.Client(transport=httpx.MockTransport(removable_handler)) as client:
        monkeypatch.setattr(
            "lesswise.cli.LlamaCppProvider", lambda **kwargs: LlamaCppProvider(client=client)
        )
        args = ["prune", str(source), "--provider", "local", "--policy-profile", "model-v1"]
        assert main(args) == 0
    assert capsys.readouterr().out == ""
