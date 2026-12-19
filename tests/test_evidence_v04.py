"""Regression cases for the four opt-in Evidence changes and the paired benchmark."""

import asyncio
from dataclasses import asdict

import pytest
from test_evidence_rag import GOAL, IDS, SCORES, TEXT, Judge, prune, rag
from test_selective_rag import WORDS

from lessiswise import AsyncPruner, ExecutionLimits, PruningPolicy, evidence

LOW = TEXT.replace("No sports.", "Local sports.")


@pytest.mark.parametrize("cap", [40, None])
def test_low_risk_cuts_do_not_schedule_an_empty_wave(cap):
    judge = Judge(veto="direct")
    result = prune(judge, LOW, cap=cap, limits=ExecutionLimits(max_provider_requests=2))
    assert result.text == LOW.replace(" Local sports.", "")
    assert result.stats.attempts == len(judge.requests) == 2
    assert result.provenance["coverage"]["complete"]
    assert rag(result)["low_risk_cuts"] == 1
    assert rag(result)["verification_requests"] == rag(result)["verified_sentences"] == 0
    assert all("direct" not in dict(d.probabilities) for d in result.decisions)


@pytest.mark.parametrize("cap,thorough", [(6, False), (None, True)])
def test_overflow_and_thorough_never_bypass_evidence_checks(cap, thorough):
    result = prune(Judge(veto="bridge"), LOW, cap=cap, thorough=thorough)
    assert result.text == LOW
    assert rag(result)["low_risk_cuts"] == 0
    assert rag(result)["evidence_vetoes"] == rag(result)["verified_sentences"] == 1


def test_mix_of_low_risk_and_conditional_deletions_only_spends_checks_on_risk():
    text = LOW.replace("Local sports.", "Local sports. No sports. Unless sports resume.")
    judge = Judge(veto="dependency")
    result = prune(judge, text)
    assert result.text == text.replace(" Local sports.", "")
    assert rag(result)["verified_sentences"] == 2
    assert rag(result)["low_risk_cuts"] == 1
    assert rag(result)["verification_requests"] == 1
    assert len(judge.requests[-1].questions) == 6
    assert {q.unit_id for q in judge.requests[-1].questions} == {"u00004", "u00005"}


def test_packed_verification_respects_provider_question_limit():
    judge = Judge(max_questions=10)
    text = "A river flows. No sports. No sports. No sports. No sports.\n\nDelta."
    result = prune(judge, text)
    batches = [r for r in judge.requests if r.state.startswith("Review evidence")]
    assert [len(r.questions) for r in batches] == [10, 2]
    assert len({q.name for r in batches for q in r.questions}) == 12
    assert rag(result)["verified_sentences"] == 4


def test_fallback_keeps_best_body_lead_number_goal_link_and_negation():
    text = (
        "Atlas\nIntroduction. Closest clue. A river bends. Count 1973. No sports. "
        "Linked to Delta. Local sports.\n\nDelta\nThe river ends here."
    )
    scores = {
        "Atlas": 0.99,
        "Closest": 0.64,
        "Introduction": 0.002,
        "Count": 0.002,
        "river bends": 0.002,
        "Linked": 0.002,
        "sports": 0.002,
    }
    result = prune(Judge(keep_scores=scores), text, cap=None)
    assert result.text == text.replace(" Local sports.", "")
    assert [d.reason for d in result.decisions[0:7]] == [
        "evidence_title",
        "evidence_lead",
        "evidence_strongest",
        "evidence_guard",
        "evidence_guard",
        "evidence_guard",
        "evidence_link",
    ]
    assert rag(result)["retained_source_ids"] == list(IDS)


def test_graph_keeps_two_hops_and_antecedent_but_releases_repeated_mention():
    text = (
        "Aster Observatory\nA local landmark. Its designer was Mei Tan. "
        "Advertisements mention Mei Tan.\n\n"
        "Mei Tan\nAn engineer. The architect relocated. She worked in New Taipei.\n\n"
        "New Taipei\nA city in Taiwan."
    )
    scores = {
        "Aster Observatory": 0.99,
        "Mei Tan\n": 0.98,
        "designer": 0.015,
        "Advertisements": 0.001,
        "relocated": 0.002,
        "She worked": 0.002,
    }
    result = prune(
        Judge(keep_scores=scores),
        text,
        ids=("a", "m", "t"),
        cap=None,
        goal="Which country houses the workplace of the designer of Aster Observatory?",
    )
    assert result.text == text.replace(" Advertisements mention Mei Tan.", "")
    assert [d.reason for d in result.decisions].count("evidence_link") == 2
    assert any(d.reason == "evidence_antecedent" for d in result.decisions)
    assert rag(result)["verified_sentences"] == 1


def test_graph_preserves_both_comparison_roots_even_under_budget_pressure():
    text = (
        "Atlas\nAtlas is a port. Built in 1890. Near Delta.\n\n"
        "Delta\nDelta is a port. Built in 1880. Near Atlas."
    )
    scores = {"Built in": 0.96, "is a port": 0.001, "Near": 0.001}
    result = prune(Judge(keep_scores=scores), text, goal="Is Atlas older than Delta?", cap=3)
    assert result.text == text
    assert rag(result)["retained_source_ids"] == list(IDS)
    assert not result.provenance["budget_pruning"]["budget_met"]


def test_graph_can_release_a_redundant_lead_but_keeps_independent_fact():
    text = "Atlas\nPromotional introduction. A river flows.\n\nDelta\nA town."
    result = prune(Judge(keep_scores={**SCORES, "Promotional": 0.001}), text)
    assert result.text == text.replace("Promotional introduction. ", "")
    assert any(d.reason == "evidence_strongest" for d in result.decisions)
    assert rag(result)["retained_source_ids"] == list(IDS)


@pytest.mark.parametrize(
    "veto,threshold,kept", [(None, 0.55, False), ("direct", 0.55, True), (None, 0.97, True)]
)
def test_disconnected_aside_requires_verification_and_respects_user_threshold(
    veto, threshold, kept
):
    judge = Judge(keep_scores={"A river": 0.98, "sports": 0.06}, veto=veto)
    result = prune(judge, LOW, passage_threshold=threshold)
    assert ("Local sports." in result.text) == kept
    assert rag(result)["verified_sentences"] == int(threshold < 0.94)
    assert not rag(result)["low_risk_cuts"]


def test_graph_cannot_delete_a_disconnected_aside_on_failed_verification():
    judge = Judge(keep_scores={"A river": 0.98, "sports": 0.06})
    result = prune(judge, LOW, limits=ExecutionLimits(max_provider_requests=2))
    assert result.text == LOW
    assert result.provenance["coverage"]["verification_skip_reason"] == "request_budget"


@pytest.fixture
def targeted_recovery():
    from benchmarks.evidence_v04 import configuration

    with configuration("combined"):
        yield


@pytest.mark.parametrize("cap", [None, 20])
def test_candidate_restores_only_title_and_lead_even_with_a_later_match(cap):
    text = "Harbor\nDocks opened. Mei Tan won the architecture prize.\n\n" + LOW
    result = prune(
        Judge(keep_scores={**SCORES, "Harbor": 0.12}),
        text,
        cap=cap,
        ids=("third", *IDS),
        goal="Who won the architecture prize at Harbor?",
    )
    assert result.text == "Harbor\nDocks opened.\n\n" + LOW.replace(" Local sports.", "")
    assert rag(result)["recovered_source_ids"] == ["third"]
    assert rag(result)["low_risk_cuts"] == 1
    assert result.stats.attempts == 2


@pytest.mark.parametrize("cap", [None, 20])
def test_experimental_recovery_selects_a_later_fact_and_its_antecedent(cap, targeted_recovery):
    text = (
        "Harbor\nUnrelated introduction. Mei Tan built the docks. "
        "She won the architecture prize. Local festival.\n\n" + LOW
    )
    judge = Judge(keep_scores={**SCORES, "Harbor": 0.12})
    result = prune(
        judge,
        text,
        cap=cap,
        ids=("third", *IDS),
        goal="Who won the architecture prize at Harbor?",
    )
    assert result.text == (
        "Harbor\nMei Tan built the docks. She won the architecture prize.\n\n"
        + LOW.replace(" Local sports.", "")
    )
    assert rag(result)["recovered_source_ids"] == ["third"]
    assert len(result.decisions) == len({d.unit_id for d in result.decisions})
    assert result.stats.attempts == 2


def test_targeted_recovery_never_inserts_an_orphan_or_evicts_an_existing_source(targeted_recovery):
    text = LOW + "\n\nHarbor\nIntroduction. Mei Tan arrived. She won the architecture prize."
    result = prune(
        Judge(keep_scores={**SCORES, "Harbor": 0.12}),
        text,
        ids=(*IDS, "third"),
        goal="Who won the architecture prize at Harbor?",
        cap=16,
    )
    assert result.text.rstrip() == LOW.replace(" Local sports.", "")
    assert rag(result)["recovered_source_ids"] == []


def test_recovery_ranks_missing_facts_before_paragraph_score_and_stops_at_two(targeted_recovery):
    text = (
        "Harbor\nA nearby town.\n\n"
        "Summit\nA local landmark. Mei won the design prize.\n\n"
        "Valley\nAn old village. Lee won the sculpture prize.\n\n" + LOW
    )
    judge = Judge(keep_scores={**SCORES, "Harbor": 0.3, "Summit": 0.12, "Valley": 0.2})
    result = prune(
        judge,
        text,
        ids=("h", "s", "v", *IDS),
        goal="Compare the design prize and sculpture prize at Harbor, Summit and Valley.",
        cap=None,
    )
    assert set(rag(result)["recovered_source_ids"]) == {"s", "v"}
    assert "Harbor" not in result.text
    assert result.text.index("Mei won") < result.text.index("Lee won") < result.text.index("Atlas")
    assert result.stats.attempts == 2


def test_fallback_does_not_trim_caller_protected_evidence():
    from lessiswise import SourceRange

    text = LOW.replace("Local sports.", "Local sports. A town.")
    start = text.index("Local sports.")
    scores = {"Atlas": 0.99, "A river": 0.67, "Local sports": 0.001, "A town": 0.001}
    result = prune(
        Judge(keep_scores=scores), text, protected=(SourceRange(start, start + 1),), cap=None
    )
    assert "Local sports." in result.text
    assert any(d.reason == "caller_protected" for d in result.decisions)


def test_sync_and_async_skip_the_same_low_risk_checks():
    async def execute():
        async with AsyncPruner(Judge(), target=WORDS) as engine:
            return await engine.prune(
                LOW,
                goal=GOAL,
                source_ids=IDS,
                policy=PruningPolicy.for_goal(granularity="evidence"),
            )

    sync = prune(Judge(), LOW, cap=None)
    asynchronous = asyncio.run(execute())
    assert asynchronous.provenance == sync.provenance
    assert asynchronous.source_map == sync.source_map
    assert asynchronous.stats.attempts == sync.stats.attempts == 2


def test_ablation_isolation_and_restoration():
    from benchmarks import evidence_v04 as study
    from benchmarks.targeted_recovery import targeted_candidates

    defaults = evidence.FEATURES
    original = evidence._recovery_candidates
    assert set(asdict(defaults)) == set(study.FEATURES)
    assert all(asdict(defaults).values())
    assert study.BUDGETS == (256, 384, 512, None)
    for name in study.FEATURES:
        with study.configuration(name):
            assert [k for k, v in asdict(evidence.FEATURES).items() if v] == [name]
        assert evidence.FEATURES is defaults
    with study.configuration("combined"):
        assert evidence.FEATURES is defaults
        assert evidence._recovery_candidates is targeted_candidates
    with study.configuration("recovery"):
        assert not any(asdict(evidence.FEATURES).values())
        assert evidence._recovery_candidates is targeted_candidates
    with study.configuration("candidate"):
        assert evidence.FEATURES is defaults
        assert evidence._recovery_candidates is original
    with pytest.raises(ValueError):
        with study.configuration("baseline"):
            pass
