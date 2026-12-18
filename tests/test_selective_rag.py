"""Selective sentence scoring, source survival, and paired evidence metrics."""

import asyncio
from decimal import Decimal

import pytest
from test_inline_limits import PricedProvider
from test_inline_pruning import WordCounter

from benchmarks.selective_rag import aggregate, evidence, exact_f1_test, paired
from lessiswise import (
    AsyncPruner,
    ExecutionLimits,
    Pruner,
    PruningPolicy,
    SourceRange,
    TargetProfile,
)
from lessiswise.models import SourceMapEntry
from lessiswise.rendering import validate_mapping

DENSE = "River data. Flow peaked. Sports news. Bridge opened. Rain fell."
BRIDGE = "The two banks are connected."
GOAL = "Identify the bridge and its river."
SCORES = {"River": 0.95, "Sports": 0.005, "two banks": 0.22, "Other": 0.05}
TEXT = "\r\n\r\n".join([DENSE, BRIDGE, "Other details."])
IDS = ("river", "crossing", "extra")
WORDS = TargetProfile(WordCounter())


def select(
    provider,
    text=TEXT,
    *,
    mode="selective",
    cap=40,
    ids=IDS,
    limits=None,
    target=WORDS,
    protected=(),
    **options,
):
    policy = PruningPolicy.for_goal(granularity=mode, **options)
    with Pruner(provider, policy=policy, target=target, limits=limits) as p:
        result = p.prune(
            text, goal=GOAL, max_output_tokens=cap, source_ids=ids, protected_ranges=protected
        )
    validate_mapping(text, result.text, result.source_map, protected)
    return result


def rag(result):
    return result.provenance["coverage"]["adaptive"]


def test_selective_under_budget_only_marks_target_paragraph_and_keeps_rescue():
    provider = PricedProvider(keep_scores=SCORES)
    result = select(provider)
    assert result.stats.attempts == 2
    assert rag(result)["paragraph_fit"] and rag(result)["refined"]
    assert rag(result)["target_paragraph_ids"] == ["p00001"]
    assert rag(result)["refinement_trigger"] == "selective"
    assert rag(result)["rescued_source_ids"] == ["crossing"]
    assert rag(result)["retained_source_ids"] == ["river", "crossing"]
    assert BRIDGE in provider.requests[1].state
    assert len(provider.requests[1].questions) == 10
    assert "Sports news." not in result.text and BRIDGE in result.text
    assert result.decisions[-1].reason == "stage1_paragraph_removed"
    assert result.decisions[-2].reason == "source_minimum"
    assert result.provenance["budget_pruning"]["extra_spans_dropped"] == 0
    baseline = select(PricedProvider(keep_scores=SCORES), mode="adaptive")
    assert baseline.stats.attempts == 1 and "Sports news." in baseline.text


def test_unlimited_selective_still_refines_mixed_paragraphs_without_a_tokenizer():
    result = select(PricedProvider(keep_scores=SCORES), cap=None, target=None)
    assert rag(result)["refinement_trigger"] == "selective"
    assert rag(result)["target_paragraph_ids"] == ["p00001"]
    assert rag(result)["retained_source_ids"] == ["river", "crossing"]
    assert rag(result)["rescued_source_ids"] == ["crossing"]
    assert "Sports news." not in result.text and BRIDGE in result.text
    assert "budget_pruning" not in result.provenance


@pytest.mark.parametrize(
    "count,keep,refine", [(2, 0.6, False), (3, 0.79, True), (4, 0.8, False), (5, 0.95, True)]
)
def test_density_and_confidence_gate(count, keep, refine):
    text = " ".join(["First sentence."] + ["Another fact."] * (count - 1))
    result = select(PricedProvider(keep_scores={"First": keep}), text, ids=None)
    assert result.text == text and rag(result)["refined"] is refine
    assert result.stats.attempts == 1 + int(refine)


def test_no_strong_sentence_means_no_discretionary_cut():
    scores = {**SCORES, "River": 0.7, "Flow": 0.62, "Bridge": 0.5, "Rain": 0.55}
    result = select(PricedProvider(keep_scores=scores))
    assert DENSE in result.text
    assert result.decisions[0].reason == "no_confident_sentence"
    assert rag(result)["lost_to_refinement"] == []


def test_long_rescue_and_protected_paragraph_stay_whole():
    text = "\n\n".join([DENSE, "Protected text. " + DENSE, "Rescue text. " + DENSE])
    provider = PricedProvider(keep_scores={"Rescue": 0.2, **SCORES})
    start = text.index("Protected")
    result = select(provider, text, protected=(SourceRange(start, start + 4),))
    assert rag(result)["target_paragraph_ids"] == ["p00001"]
    assert rag(result)["rescued_source_ids"] == ["extra"]
    assert "Rescue text. " + DENSE in result.text and "Protected text. " + DENSE in result.text
    assert result.text.count("Sports news.") == 2


def test_optional_refinement_honors_information_veto():
    provider = PricedProvider(keep_scores=SCORES, info_veto=("Sports",))
    result = select(provider, thorough=True)
    assert DENSE in result.text
    assert any(d.reason == "concrete_information" for d in result.decisions)


def test_two_chunks_from_one_source_do_not_satisfy_the_minimum():
    text = "\n\n".join([DENSE, "Additional river details.", BRIDGE, "Other details."])
    result = select(
        PricedProvider(keep_scores=SCORES), text, ids=("river", "river", "crossing", "extra")
    )
    assert rag(result)["min_sources"] == 2
    assert rag(result)["rescued_source_ids"] == ["crossing"]
    assert rag(result)["retained_source_ids"] == ["river", "crossing"]
    assert "Sports news." not in result.text and BRIDGE in result.text


@pytest.mark.parametrize("keep,cut", [(0.02, False), (0.019, True)])
def test_optional_cut_requires_strictly_more_than_98_percent_drop(keep, cut):
    result = select(PricedProvider(keep_scores={**SCORES, "Sports": keep}))
    assert ("Sports news." not in result.text) is cut


@pytest.mark.parametrize(
    "limit,reason",
    [
        (ExecutionLimits(max_provider_requests=1), "request_budget"),
        (
            ExecutionLimits(max_attempts_per_batch=1, max_estimated_cost_usd=Decimal("0.00015")),
            "estimated_cost_limit",
        ),
    ],
)
def test_optional_refinement_respects_remaining_limits(limit, reason):
    result = select(PricedProvider(keep_scores=SCORES), limits=limit)
    assert result.stats.attempts == 1
    assert DENSE in result.text and BRIDGE in result.text and "Other" not in result.text
    assert result.provenance["coverage"]["refinement_skip_reason"] == reason
    assert not rag(result)["refined"]


def test_overflow_reuses_full_adaptive_refinement():
    def run(mode):
        return select(PricedProvider(keep_scores=SCORES), mode=mode, cap=10)

    previous = run("adaptive")
    current = run("selective")
    assert rag(current)["refinement_trigger"] == "overflow"
    assert current.text == previous.text and current.source_map == previous.source_map
    assert current.decisions == previous.decisions
    assert current.stats.attempts == previous.stats.attempts
    assert current.provenance["budget_pruning"]["budget_met"]


def test_optional_refinement_cannot_turn_a_fit_into_an_overflow():
    class BoundaryCounter(WordCounter):
        def count(self, text):
            if "Other" in text:
                return 15
            return 10 if "Sports" in text else 11

    target = TargetProfile(BoundaryCounter())
    result = select(PricedProvider(keep_scores=SCORES), target=target, cap=10)
    baseline = select(PricedProvider(keep_scores=SCORES), mode="adaptive", target=target, cap=10)
    assert result.stats.attempts == 2 and result.stats.output_tokens == 10
    assert result.text == baseline.text and result.source_map == baseline.source_map
    assert result.decisions == baseline.decisions
    assert result.provenance["budget_pruning"]["budget_met"]
    assert rag(result)["refinement_rollback_reason"] == "token_expansion"
    assert rag(result)["retained_source_ids"] == ["river", "crossing"]


def test_async_selective_matches_sync():
    async def execute():
        async with AsyncPruner(
            PricedProvider(keep_scores=SCORES),
            policy=PruningPolicy.for_goal(granularity="selective"),
            target=WORDS,
        ) as p:
            return await p.prune(TEXT, goal=GOAL, max_output_tokens=40, source_ids=IDS)

    result = asyncio.run(execute())
    sync = select(PricedProvider(keep_scores=SCORES))
    assert result.text == sync.text and result.provenance == sync.provenance


def test_evidence_counts_partial_sentences_but_only_credits_complete_gold():
    text = "T\nGood. Noise. Some evidence."
    offsets = {0: (2, 7), 1: (8, 14), 2: (15, len(text)), 3: (len(text), len(text))}
    # All of the title, Good. and Noise., then only the word Some.
    mapping = (SourceMapEntry(SourceRange(0, 19), SourceRange(0, 19)),)
    measured = evidence(text, offsets, {0, 2}, mapping)
    assert measured == dict(
        facts=2, support=1, complete=0, kept=3, partial=1, gold_chars=9, output_chars=16
    )
    empty = evidence(text, offsets, {0, 2}, ())
    assert empty["support"] == empty["kept"] == empty["output_chars"] == 0


def test_evidence_precision_uses_corpus_counts_and_comparisons_pair_questions():
    common = dict(
        method="two_stage",
        partial=0,
        gold_chars=1,
        output_chars=2,
        calls=1,
        tokens=4,
        provider_tokens=6,
        prompt_tokens=8,
        budget=10,
        finish="stop",
        refined=False,
    )
    a = dict(**common, id="a", hash="a", facts=1, kept=1, support=1, complete=1, em=1, f1=1)
    b = dict(**common, id="b", hash="b", facts=3, kept=5, support=2, complete=0, em=0, f1=0.5)
    result = aggregate([a, b])
    assert result["evidence_precision"] == 50 and result["evidence_recall"] == 75
    assert result["evidence_f1"] == 60 and result["answer_f1"] == 75
    with pytest.raises(AssertionError):
        paired([a, b], [b, a])
    same = paired([a, b], [a, b])
    assert all(bounds == [0, 0] for bounds in same["delta_95_pp"].values())
    assert same["answer_f1_permutation_p"] == 1
    assert exact_f1_test([(b, a), (b, a), (a, a)]) == 0.5
