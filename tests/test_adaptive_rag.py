"""Regression tests for source-aware, budget-triggered RAG pruning."""

import asyncio
import json
from decimal import Decimal

import pytest
from test_inline_limits import PricedProvider
from test_inline_pruning import InlineMockProvider, WordCounter

from lessiswise import (
    AsyncPruner,
    ConfigurationError,
    ExecutionLimits,
    ProviderError,
    Pruner,
    PruningPolicy,
    SourceRange,
    TargetProfile,
    ValidationError,
    prepare_rag_context,
)
from lessiswise.rendering import validate_mapping

TEXT = "Main fact.\n\nRelated note.\n\nBridge fact.\n\nUnrelated detail."
IDS = ("private-a", "private-a", "private-b", "private-c")
SCORES = {"Main": 0.9, "Related": 0.43, "Bridge": 0.35, "Unrelated": 0.2}
TARGET = TargetProfile(WordCounter())
GOAL = "Which bridge connects the facts?"


def policy(**opts):
    return PruningPolicy.for_goal(granularity="adaptive", **opts)


def run(provider, budget=4, *, text=TEXT, ids=IDS, target=TARGET, limits=None, **options):
    with Pruner(provider, policy=policy(**options), target=target, limits=limits) as p:
        result = p.prune(text, goal=GOAL, max_output_tokens=budget, source_ids=ids)
    validate_mapping(text, result.text, result.source_map)
    return result


def audit(result):
    return result.provenance["coverage"]["adaptive"]


def test_adaptive_restores_best_distinct_source_and_skips_refinement_on_exact_fit():
    provider = PricedProvider(keep_scores=SCORES)
    result = run(provider)
    assert result.text == "Main fact.\n\nBridge fact.\n"
    assert result.stats.attempts == 1
    assert result.provenance["coverage"]["complete"]
    assert result.provenance["coverage"]["stage2_windows"] == 0
    assert audit(result)["paragraph_fit"] and not audit(result)["refined"]
    assert audit(result)["paragraph_tokens"] == 4
    assert audit(result)["min_sources"] == 2
    assert audit(result)["available_sources"] == 3
    assert audit(result)["rescued_source_ids"] == ["private-b"]
    assert audit(result)["retained_source_ids"] == ["private-a", "private-b"]
    assert result.decisions[2].reason == "source_minimum"
    assert result.provenance["budget_pruning"]["extra_spans_dropped"] == 0
    assert not any(key in provider.requests[0].state for key in IDS)


@pytest.mark.parametrize(
    "minimum, expected",
    [
        (0, []),
        (1, ["private-a"]),
        (2, ["private-a", "private-b"]),
        (7, ["private-a", "private-b", "private-c"]),
    ],
)
def test_all_dropped_ties_use_first_chunk_per_source_without_padding(minimum, expected):
    provider = InlineMockProvider(drop_phrases=("fact.", "note.", "detail."))
    result = run(provider, 100, min_sources=minimum)
    assert audit(result)["retained_source_ids"] == expected
    assert audit(result)["rescued_source_ids"] == expected
    assert "Related" not in result.text
    assert result.stats.attempts == 1


def test_source_minimum_does_not_limit_other_retained_chunks():
    result = run(InlineMockProvider(), 100)
    assert result.text == TEXT
    assert audit(result)["rescued_source_ids"] == []
    assert audit(result)["retained_source_ids"] == list(dict.fromkeys(IDS))


def test_source_ranking_is_global_and_output_stays_in_source_order():
    provider = PricedProvider(
        keep_scores={"Main": 0.2, "Related": 0.1, "Bridge": 0.4, "Unrelated": 0.3}, max_questions=2
    )
    result = run(provider, ids=None)
    assert result.stats.attempts == 4
    assert result.text == "Bridge fact.\n\nUnrelated detail."
    assert audit(result)["rescued_source_ids"] == ["p00003", "p00004"]
    assert result.provenance["coverage"]["stage1_windows"] == 4


def test_only_overflow_refines_at_conservative_threshold_with_original_offsets():
    text = "Discard this.\r\n\r\nMain fact. Noise goes.\r\n\r\nBridge fact. Weak claim."
    # The paragraph selector sees its first phrase. The fine pass can see each sentence.
    scores = {"Discard": 0.01, "Main": 0.97, "Bridge": 0.36, "Noise": 0.01, "Weak": 0.05}
    provider = PricedProvider(keep_scores=scores)
    result = run(provider, 6, text=text, ids=("other", "one", "two"))
    assert result.stats.attempts == 2
    assert "Discard" not in provider.requests[1].state
    assert result.text == "Main fact.\r\n\r\nBridge fact. Weak claim."
    assert audit(result)["paragraph_tokens"] == 8
    assert audit(result)["refined"]
    assert audit(result)["lost_to_refinement"] == []
    assert audit(result)["rescued_source_ids"] == ["two"]
    assert result.provenance["passage_pruning"]["stage2_threshold"] == 0.98
    rows = result.provenance["passage_pruning"]["role_passages"]
    assert [r["source_id"] for r in rows] == ["other", "one", "one", "two", "two"]
    assert [text[d.source.start : d.source.end] for d in result.decisions if d.keep] == [
        "Main fact.",
        "Bridge fact.",
        "Weak claim.",
    ]


@pytest.mark.parametrize("bridge, loss", [(0.01, "lost_to_refinement"), (0.35, "lost_to_budget")])
def test_floor_is_before_refinement_and_later_loss_is_reported(bridge, loss):
    provider = PricedProvider(keep_scores={**SCORES, "Bridge": bridge, "Unrelated": 0.0})
    result = run(provider, 2)
    assert result.text == "Main fact.\n"
    assert audit(result)["rescued_source_ids"] == ["private-b"]
    assert audit(result)[loss] == ["private-b"]
    assert audit(result)["retained_source_ids"] == ["private-a"]
    assert result.provenance["budget_pruning"]["budget_met"]


def test_returned_text_including_original_whitespace_drives_budget_gate():
    class CharacterCounter(WordCounter):
        basis = "characters"

        def count(self, text):
            return len(text)

    text = "A.\r\n\r\nB."
    result = run(
        PricedProvider(),
        len(text) - 1,
        text=text,
        ids=None,
        target=TargetProfile(CharacterCounter()),
    )
    assert audit(result)["paragraph_tokens"] == len(text)
    assert audit(result)["refined"]
    assert result.stats.output_tokens <= len(text) - 1


def test_estimated_gate_is_labelled_and_uses_same_counter_as_final_budget():
    result = run(PricedProvider(keep_scores=SCORES), 50, target=None)
    assert not audit(result)["exact_counter"]
    assert audit(result)["counter_basis"] == result.provenance["budget_pruning"]["counter_basis"]
    assert result.provenance["budget_pruning"]["budget_status"] == "estimated_fit"


def test_veto_and_caller_protection_survive_even_when_minimum_is_zero():
    text = "Keep this.\n\nVerify me.\n\nDrop this."
    provider = PricedProvider(drop_phrases=("Verify", "Drop"), info_veto=("Verify",))
    with Pruner(provider, policy=policy(thorough=True, min_sources=0), target=TARGET) as p:
        result = p.prune(
            text, goal=GOAL, max_output_tokens=1, protected_ranges=(SourceRange(0, 10),)
        )
    assert "Keep this." in result.text and "Verify me." in result.text
    assert "Drop" not in result.text
    assert result.provenance["budget_pruning"]["budget_status"] == "exceeded"
    assert audit(result)["retained_source_ids"] == ["p00001", "p00002"]
    validate_mapping(text, result.text, result.source_map, (SourceRange(0, 10),))


@pytest.mark.parametrize("budget", [2, 4])
def test_sync_and_async_respect_request_limit(budget):
    limits = ExecutionLimits(max_provider_requests=1)
    result = run(PricedProvider(keep_scores=SCORES), budget, limits=limits)

    async def execute():
        async with AsyncPruner(
            PricedProvider(keep_scores=SCORES), policy=policy(), target=TARGET, limits=limits
        ) as p:
            return await p.prune(TEXT, goal=GOAL, max_output_tokens=budget, source_ids=IDS)

    other = asyncio.run(execute())
    assert result.text == other.text
    assert result.provenance == other.provenance
    assert result.stats.attempts == other.stats.attempts == 1
    coverage = result.provenance["coverage"]
    assert coverage["complete"] is (budget == 4)
    if budget == 2:
        assert coverage["refinement_skip_reason"] == "request_budget"
        assert audit(result)["lost_to_budget"] == ["private-b"]


def test_adaptive_overflow_checks_cost_before_fine_wave():
    limits = ExecutionLimits(max_attempts_per_batch=1, max_estimated_cost_usd=Decimal("0.00015"))
    result = run(PricedProvider(keep_scores=SCORES), 2, limits=limits)
    assert result.provenance["coverage"]["refinement_skip_reason"] == "estimated_cost_limit"
    assert result.stats.attempts == 1


def test_failure_during_refinement_rolls_back():
    class Broken(PricedProvider):
        def evaluate(self, request, **kwargs):
            if self.requests:
                raise ProviderError("unavailable")
            return super().evaluate(request, **kwargs)

    result = run(Broken(keep_scores=SCORES), 2)
    assert result.text == TEXT and result.status == "fallback"
    assert result.provenance["budget_pruning"]["achieved_tokens"] == 8


def test_redacted_plan_does_not_leak_metadata_or_prebuild_conditional_requests():
    with Pruner(PricedProvider(), policy=policy(max_output_tokens=4)) as p:
        plan = p.plan(TEXT, goal=GOAL, source_ids=IDS)
    assert len(plan.requests) == 1 and plan.deferred_stages == ("sentence_refinement",)
    assert all(unit.kind == "paragraph" for unit in plan.units)
    assert "private" not in json.dumps(plan.to_dict(include_state=True))
    assert "Bridge" not in json.dumps(plan.to_dict())


@pytest.mark.parametrize("bad", [True, -1, 1.25, "2"])
def test_invalid_min_sources(bad):
    with pytest.raises(ConfigurationError):
        policy(min_sources=bad)


@pytest.mark.parametrize("bad", ["abcd", ["a"], ["a", "b", "c", " "], ["a", "b", "c", 3]])
def test_invalid_source_ids_do_not_reach_provider(bad):
    provider = PricedProvider()
    with pytest.raises(ValidationError):
        run(provider, ids=bad)
    assert not provider.requests


def test_adaptive_requires_goal_and_does_not_change_defaults():
    with Pruner(PricedProvider(), policy=policy()) as p:
        with pytest.raises(ConfigurationError, match="goal"):
            p.prune(TEXT)
        with pytest.raises(ValidationError):
            p.prune(TEXT, policy=PruningPolicy.for_goal(), source_ids=IDS, goal=GOAL)
    with pytest.raises(ConfigurationError):
        PruningPolicy.cleanup(granularity="adaptive")
    with pytest.raises(ConfigurationError):
        PruningPolicy.for_goal(min_sources=2)
    assert PruningPolicy.for_goal().granularity == "two_stage"


def test_unlimited_adaptive_has_no_deferred_work_and_keeps_whole_sources():
    text = "Main fact. Noise goes.\n\nBridge fact. Weak claim.\n\nUnrelated detail."
    provider = PricedProvider(keep_scores={**SCORES, "Noise": 0.001, "Weak": 0.002})
    with Pruner(provider, policy=policy()) as p:
        plan = p.plan(text, goal=GOAL)
        assert not plan.deferred_stages and plan.estimated_cost_usd is not None
        assert not provider.requests
        result = p.prune(text, goal=GOAL)
    validate_mapping(text, result.text, result.source_map)
    assert result.text.rstrip() == text.rsplit("\n\n", 1)[0]
    assert result.stats.attempts == 1
    assert not audit(result)["refined"] and audit(result)["paragraph_fit"]
    assert audit(result)["min_sources"] == 2
    assert audit(result)["rescued_source_ids"] == ["p00002"]
    assert audit(result)["lost_to_budget"] == []
    assert "budget_pruning" not in result.provenance
    assert not any(w.startswith("budget_") for w in result.warnings)


@pytest.mark.parametrize("mode", ["adaptive", "selective", "evidence"])
def test_unlimited_rag_preserves_grouping_and_per_call_budget_override(mode):
    with Pruner(
        PricedProvider(keep_scores=SCORES),
        policy=PruningPolicy.for_goal(granularity=mode),
        target=TARGET,
    ) as p:
        unlimited = p.prune(TEXT, goal=GOAL, source_ids=IDS)
        limited = p.prune(TEXT, goal=GOAL, source_ids=IDS, max_output_tokens=3)
        again = p.prune(TEXT, goal=GOAL, source_ids=IDS)
    assert unlimited.text == "Main fact.\n\nBridge fact.\n"
    assert audit(unlimited)["retained_source_ids"] == ["private-a", "private-b"]
    assert audit(unlimited)["rescued_source_ids"] == ["private-b"]
    assert limited.provenance["budget_pruning"]["target_tokens"] == 3
    assert not audit(limited)["paragraph_fit"]
    assert "budget_pruning" not in again.provenance
    assert again.text == unlimited.text and again.source_map == unlimited.source_map


def test_chunk_helper_preserves_document_identity_across_paragraphs_and_fences():
    chunks = [
        ("A", "Main fact.\n\nRelated note."),
        ("A", "~~~python\nprint('hi')\n\n~~~"),
        ("B", "Bridge fact."),
    ]
    text, ids = prepare_rag_context(iter(chunks))
    assert text == "\n\n".join(chunk for _, chunk in chunks)
    assert ids == ("A", "A", "A", "B")
    result = run(PricedProvider(keep_scores={**SCORES, "print": 0.44}), text=text, ids=ids)
    assert audit(result)["rescued_source_ids"] == ["B"]
    assert audit(result)["retained_source_ids"] == ["A", "B"]
    assert "print" not in result.text


@pytest.mark.parametrize(
    "chunks",
    [
        [("", "Main.")],
        [("x", " ")],
        [("x", "~~~\ncode"), ("y", "More.")],
    ],
)
def test_bad_chunk_boundaries_are_rejected(chunks):
    with pytest.raises(ValidationError):
        prepare_rag_context(chunks)


def test_one_available_source_never_duplicates_chunks_to_meet_minimum():
    result = run(PricedProvider(keep_scores=SCORES), ids=("doc",) * 4)
    assert result.text.strip() == "Main fact."
    assert audit(result)["available_sources"] == 1
    assert audit(result)["rescued_source_ids"] == []


def test_rollback_does_not_report_dropped_sources_as_missing_from_original():
    class UnusualCounter(WordCounter):
        def count(self, text):
            return 1 if text == TEXT else 2

    result = run(PricedProvider(keep_scores=SCORES), target=TargetProfile(UnusualCounter()))
    assert result.reason == "token_expansion"
    assert result.text == TEXT
    assert "adaptive" not in result.provenance["coverage"]
    assert result.provenance["passage_pruning"]["output_rolled_back"]


@pytest.mark.parametrize("mode", ["adaptive", "selective", "evidence"])
def test_adaptive_http_and_demo_receive_source_ids_and_validate_options(monkeypatch, mode):
    import httpx
    from fastapi.testclient import TestClient
    from test_perplexity_provider import _make_perplexity_handler

    from lessiswise.api import create_app
    from lessiswise.web import WebApplication, create_demo_app

    seen = []
    handler = _make_perplexity_handler(
        drop_instructions={f"Classify <s{i}>." for i in range(2, 5)}, seen=seen
    )

    async def handle(self, request):
        return handler(request)

    monkeypatch.setenv("PERPLEXITY_API_KEY", "pplx-test-key")
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)
    monkeypatch.setattr(
        httpx.HTTPTransport, "handle_request", lambda self, request: handler(request)
    )
    payload = dict(text=TEXT, goal=GOAL, granularity=mode, source_ids=IDS, max_output_tokens=4)
    web = WebApplication(target=TARGET)
    web.add_perplexity(default=True)
    with (
        TestClient(create_app(backend="perplexity", target=TARGET)) as client,
        TestClient(create_demo_app(web, port=8088), base_url="http://127.0.0.1:8088") as demo,
    ):
        for invalid in (
            {"goal": None},
            {"max_output_tokens": 0},
            {"max_output_tokens": -1},
            {"max_output_tokens": True},
            {"source_ids": ["bad"]},
            {"min_sources": True},
            {"granularity": "paragraph"},
            {"min_sources": -1},
        ):
            assert client.post("/v1/prune", json={**payload, **invalid}).status_code == 422
        assert demo.post("/api/clean", json={**payload, "goal": None}).status_code == 400
        assert demo.post("/api/clean", json={**payload, "max_output_tokens": 0}).status_code == 400
        assert not seen
        api = client.post("/v1/prune", json=payload).json()
        ui = demo.post("/api/clean", json=payload).json()
        assert api["text"] == ui["text"]
        assert api["coverage"]["adaptive"] == ui["coverage"]["adaptive"]
        assert api["coverage"]["adaptive"]["rescued_source_ids"] == ["private-b"]
        assert len(seen) == 2 and "private-" not in json.dumps(seen)
        single = client.post("/v1/prune", json={**payload, "min_sources": 1}).json()
        assert single["text"].strip() == "Main fact."
        payload.pop("max_output_tokens")
        for endpoint, route in ((client, "/v1/prune"), (demo, "/api/clean")):
            for options in ({}, {"max_output_tokens": None}):
                response = endpoint.post(route, json={**payload, **options})
                assert response.status_code == 200
                data = response.json()
                assert data["text"] == api["text"] and data.get("budget_pruning") is None
                assert data["coverage"]["adaptive"]["min_sources"] == 2
                assert data["coverage"]["adaptive"]["rescued_source_ids"] == ["private-b"]


@pytest.mark.parametrize("capped", [True, False])
@pytest.mark.parametrize("mode", ["adaptive", "selective", "evidence"])
def test_adaptive_cli_plan_and_prune_use_same_source_metadata(
    monkeypatch, tmp_path, capsys, mode, capped
):
    from lessiswise.cli import main

    provider = PricedProvider(keep_scores=SCORES)
    monkeypatch.setattr("lessiswise.cli._provider", lambda args: provider)
    path = tmp_path / "sample.txt"
    path.write_text(TEXT, "utf8")
    args = [
        str(path),
        "--provider",
        "perplexity",
        "--policy-profile",
        "model-v1",
        "--mode",
        "task-focused",
        "--goal",
        GOAL,
        "--granularity",
        mode,
    ]
    if capped:
        args.extend(["--max-output-tokens", "30", "--min-sources", "2"])
    assert main(["plan", *args, "--source-id", "one"]) == 2
    capsys.readouterr()
    for key in IDS:
        args.extend(["--source-id", key])
    assert main(["plan", *args]) == 0
    plan = json.loads(capsys.readouterr().out)
    expected = ["sentence_refinement"] if capped or mode != "adaptive" else []
    if mode == "evidence":
        expected.append("evidence_verification")
    assert plan["deferred_stages"] == expected and not provider.requests
    report = tmp_path / "report.json"
    assert main(["prune", *args, "--report", str(report)]) == 0
    assert capsys.readouterr().out.strip().splitlines() == ["Main fact.", "", "Bridge fact."]
    provenance = json.loads(report.read_bytes())["provenance"]
    assert ("budget_pruning" in provenance) is capped
    info = provenance["coverage"]["adaptive"]
    assert info["min_sources"] == 2
    assert info["rescued_source_ids"] == ["private-b"]


def test_evidence_scoring_requires_exact_answer_normalization_and_paired_differences():
    from benchmarks.adaptive_rag import paired_delta, quality

    assert quality("The Amazon!", "Amazon") == (1, 1.0)
    assert quality("yes, an answer", "yes") == (0, 0.0)
    assert quality("green tea", "green") == (0, pytest.approx(2 / 3))
    assert paired_delta([1, 0, 1], [1, 1, 1])["wins"] == 1
