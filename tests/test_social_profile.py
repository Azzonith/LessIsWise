import asyncio
import json

import httpx
import pytest
from test_local_provider import props, row

from lesswise import AsyncPruner, ConfigurationError, Pruner, PruningPolicy
from lesswise.cli import main
from lesswise.providers import JevProvider, LlamaCppProvider
from lesswise.rendering import validate_mapping
from lesswise.social import social_candidate, social_profile


def social_handler(request):
    if request.url.path == "/props":
        return httpx.Response(200, json=props())
    prompts = json.loads(request.content)["prompt"]
    responses = []
    for index, prompt in enumerate(prompts):
        filler = "Question: Is this passage only a greeting" in prompt
        mixed_fact = "Thanks, the cache is still unavailable." in prompt
        yes = filler or mixed_fact
        responses.append(row(index, no=-20 if yes else 0, yes=0 if yes else -20))
    return httpx.Response(200, json=responses)


def test_social_cleanup_removes_pleasantries_and_keeps_facts_and_provenance():
    text = "### Case\r\n\r\nHello!\r\n\r\nThe cache failed.\r\n\r\nThank you for your time.\r\n"
    with httpx.Client(transport=httpx.MockTransport(social_handler)) as client:
        with Pruner(
            LlamaCppProvider(client=client), policy=PruningPolicy.social_cleanup()
        ) as pruner:
            plan = pruner.plan(text)
            assert len(plan.requests[0].questions) == 4
            payload = pruner.provider.payload(plan.requests[0])
            assert all("The cache failed" not in prompt for prompt in payload["prompt"])
            result = pruner.prune(text)
    assert result.status == "pruned"
    assert "Hello!" not in result.text
    assert "Thank you" not in result.text
    assert "### Case" in result.text and "The cache failed." in result.text
    assert result.provenance["policy"]["profile"] == "decider-social-v1"
    assert result.provenance["prompt_version"] == "decider-social-v1"
    assert result.provenance["policy"]["calibrated"] is False
    assert any("synthetic" in warning for warning in result.warnings)
    validate_mapping(text, result.text, result.source_map)


@pytest.mark.parametrize(
    "text",
    [
        "Have a great day, and please preserve the existing snapshots.",
        "Thanks, could you export the logs?",
        "Hello, I need access to the tenant.",
        "Yes.",
        "Approved.",
        "Confirmed.",
        "The service is unavailable.",
        "```\nHello!\n```",
        "> Thank you!",
    ],
)
def test_requests_acknowledgements_facts_and_structures_do_not_reach_social_model(text):
    with Pruner(LlamaCppProvider(), policy=PruningPolicy.social_cleanup()) as pruner:
        result = pruner.prune(text)
    assert result.text == text
    assert result.stats.attempts == 0


def test_information_veto_retains_mixed_social_and_factual_content():
    text = "Thanks, the cache is still unavailable."
    with httpx.Client(transport=httpx.MockTransport(social_handler)) as client:
        result = Pruner(
            LlamaCppProvider(client=client), policy=PruningPolicy.social_cleanup()
        ).prune(text)
    assert result.text == text
    assert dict(result.decisions[0].probabilities)["information"] > 0.99


def test_default_general_policy_and_prompt_are_unchanged():
    provider = LlamaCppProvider()
    plan = Pruner(provider).plan("Hello! The cache is unavailable.")
    assert len(plan.requests[0].questions) == 4
    assert all("source_sha256" in prompt for prompt in provider.payload(plan.requests[0])["prompt"])
    assert PruningPolicy().delete_threshold == 0.98


@pytest.mark.parametrize(
    "provider",
    [
        JevProvider(model="jev-1.13.0"),
        LlamaCppProvider(model="different-model"),
        LlamaCppProvider(temperature=2),
    ],
)
def test_social_recipe_is_rejected_on_incompatible_providers(provider):
    with pytest.raises(ConfigurationError):
        Pruner(provider, policy=PruningPolicy.social_cleanup()).plan("Hello!")


def test_social_model_refuses_mismatched_prompt_recipe_before_inference():
    from dataclasses import replace

    provider = LlamaCppProvider()
    request = Pruner(provider, policy=PruningPolicy.social_cleanup()).plan("Hello!").requests[0]
    wrong = replace(request.questions[0], instructions="A different classifier question")
    with pytest.raises(ConfigurationError):
        provider.payload(replace(request, questions=(wrong,)))


def test_social_async_parity():
    async def exercise():
        async with httpx.AsyncClient(transport=httpx.MockTransport(social_handler)) as client:
            async with AsyncPruner(
                LlamaCppProvider(async_client=client), policy=PruningPolicy.social_cleanup()
            ) as pruner:
                result = await pruner.prune("Hello! The cache is unavailable.")
            assert result.text == "The cache is unavailable."

    asyncio.run(exercise())


def test_social_cli_uses_fixed_thresholds_and_rejects_mixed_options(tmp_path, capsys, monkeypatch):
    source = tmp_path / "source.txt"
    source.write_text("Hello! The cache is unavailable.")
    with httpx.Client(transport=httpx.MockTransport(social_handler)) as client:
        provider = LlamaCppProvider(client=client)
        monkeypatch.setattr("lesswise.cli.LlamaCppProvider", lambda **kwargs: provider)
        args = [
            "prune",
            str(source),
            "--provider",
            "local",
            "--policy-profile",
            "decider-social-v1",
        ]
        assert main(args) == 0
        assert capsys.readouterr().out == "The cache is unavailable."
        assert main([*args, "--delete-threshold", "0.6"]) == 2
        assert main([*args, "--preserve-tone"]) == 2
        assert main([*args, "--mode", "task-focused", "--goal", "Find the failure"]) == 2


def test_scope_guard_and_packaged_recipe_match_evaluation(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.social_eval import measure

    recipe = social_profile()
    assert recipe["scope_version"] == "social-cues-request-guard-v2"
    assert social_candidate("Thank you for your time.")
    assert not social_candidate("Have a great day, and please keep the archive.")
    metrics = measure(
        [{"id": "required", "remove": False, "in_scope": True, "filler": 1, "information": 0}],
        recipe["delete_threshold"],
        recipe["retain_threshold"],
    )
    assert metrics["false_deletions"] == 1
    assert metrics["false_deletion_ids"] == ["required"]
