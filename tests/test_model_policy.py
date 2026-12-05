"""Mechanical model-driven routing checks, not a semantic accuracy benchmark."""

import json

import httpx
import pytest

from lessiswise import Pruner, PruningPolicy, SourceRange
from lessiswise.cli import main
from lessiswise.models import DecisionResponse, ProviderCapabilities, ProviderUsage, Unit
from lessiswise.rendering import validate_mapping


class RemovableProvider:
    name = "test"
    model = "test-removable"
    pricing = None
    capabilities = ProviderCapabilities(64_000, 32_767, 256, supports_choice_readout=True)

    def validate_policy_profile(self, profile):
        pass

    def check(self, *, timeout):
        return {"model": self.model}

    def close(self):
        pass

    def evaluate(self, request, *, timeout, max_response_bytes):
        answers = {q.name: float(q.name.endswith(".filler")) for q in request.questions}
        return DecisionResponse(answers, self.model, ProviderUsage(0, 0))


def test_every_passage_reaches_model_without_semantic_gates():
    text = "# Incident\r\n\r\nDo not delete the cache.\r\n\r\n```\r\nexit(1)\r\n```\r\n"
    with Pruner(RemovableProvider(), policy=PruningPolicy.model_driven()) as pruner:
        plan = pruner.plan(text)
        assert all(unit.eligible for unit in plan.units)
        questions = [q for request in plan.requests for q in request.questions]
        assert len(questions) == 2 * len(plan.units)
        state = json.loads(plan.requests[0].state)
        assert state["document"] == text
        assert all(any(unit["id"] == q.unit_id for unit in state["units"]) for q in questions)
        # Wrong model scores must stay visible rather than being overridden by lexical rules.
        result = pruner.prune(text)
    assert all(not decision.keep for decision in result.decisions)
    assert result.provenance["policy"]["profile"] == "model-v1"
    assert result.provenance["policy"]["calibrated"] is False
    assert any("uncalibrated majority" in warning for warning in result.warnings)


def test_explicit_caller_protection_survives_model_driven_mode():
    text = "Keep this exact text.\r\n\r\nAn unprotected passage."
    protected = SourceRange(0, len("Keep this exact text."))
    with Pruner(RemovableProvider(), policy=PruningPolicy.model_driven()) as pruner:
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
    provider = RemovableProvider()
    plan = Pruner(provider, policy=PruningPolicy.model_driven(preserve_tone=True)).plan("Hello!")
    assert "sentiment, tone, or social meaning" in plan.requests[0].questions[1].instructions


def test_model_driven_cli_uses_profile_defaults(tmp_path, monkeypatch, capsys):
    from test_providers import handler_for

    from lessiswise.providers import OpenAIDecisionsProvider

    source = tmp_path / "input.txt"
    source.write_text("An unprotected passage.")
    with httpx.Client(transport=httpx.MockTransport(handler_for())) as client:
        provider = OpenAIDecisionsProvider(api_key="fake-key", client=client)
        monkeypatch.setattr(OpenAIDecisionsProvider, "from_env", lambda **kwargs: provider)
        args = ["prune", str(source), "--provider", "openai", "--policy-profile", "model-v1"]
        assert main(args) == 0
    assert capsys.readouterr().out == ""
