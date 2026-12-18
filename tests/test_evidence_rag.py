"""Evidence anchors, dependency checks and recovery across the RAG interfaces."""

import asyncio
from dataclasses import replace
from decimal import Decimal

import pytest
from test_inline_limits import PricedProvider
from test_selective_rag import WORDS

from lessiswise import AsyncPruner, ExecutionLimits, Pruner, PruningPolicy, SourceRange
from lessiswise.rendering import validate_mapping

TEXT = "Atlas\nA river flows. Sports results.\n\nDelta\nThe river ends here."
IDS = ("private-river", "private-mouth")
GOAL = "Where does the river end?"
SCORES = {"A river": 0.96, "Sports": 0.005}


class Judge(PricedProvider):
    def __init__(self, *, veto=None, keep_scores=None, **options):
        self.veto = veto
        super().__init__(keep_scores=keep_scores or SCORES, **options)

    def evaluate(self, request, **kwargs):
        response = super().evaluate(request, **kwargs)
        if request.state.startswith("Review evidence"):
            answers = {
                q.name: 0.50 if q.name.rsplit(".", 1)[-1] == self.veto else 0.01
                for q in request.questions
            }
            return replace(response, answers=answers)
        return response


def prune(provider, text=TEXT, *, ids=IDS, cap=40, goal=GOAL, limits=None, protected=(), **kw):
    policy = PruningPolicy.for_goal(granularity="evidence", **kw)
    with Pruner(provider, policy=policy, target=WORDS, limits=limits) as p:
        result = p.prune(
            text, goal=goal, max_output_tokens=cap, source_ids=ids, protected_ranges=protected
        )
    validate_mapping(text, result.text, result.source_map, protected)
    return result


def rag(result):
    return result.provenance["coverage"]["adaptive"]


def test_two_sentence_paragraph_gets_three_checks_in_context():
    judge = Judge()
    result = prune(judge)
    assert result.text == TEXT.replace(" Sports results.", "")
    assert result.stats.attempts == 3
    assert rag(result)["target_paragraph_ids"] == ["p00001"]
    assert rag(result)["verified_sentences"] == 1
    assert rag(result)["evidence_vetoes"] == 0
    assert [q.name.split(".")[-1] for q in judge.requests[2].questions] == [
        "direct",
        "bridge",
        "dependency",
    ]
    assert "The river ends here." in judge.requests[2].state
    assert all("private-" not in request.state for request in judge.requests)
    assert rag(result)["retained_source_ids"] == list(IDS)
    assert PruningPolicy.for_goal().granularity == "two_stage"


@pytest.mark.parametrize("role", ["direct", "bridge", "dependency"])
@pytest.mark.parametrize("cap", [40, 4])
def test_any_verifier_veto_binds_even_when_over_budget(role, cap):
    result = prune(Judge(veto=role), cap=cap)
    assert result.text == TEXT
    assert rag(result)["evidence_vetoes"] == 1
    dec = next(d for d in result.decisions if d.reason == f"evidence_{role}")
    assert dec.keep and dict(dec.probabilities)[role] == 0.5
    assert result.provenance["budget_pruning"]["budget_met"] == (cap == 40)


def test_opening_title_bridge_and_abbreviation_are_atomic():
    text = (
        "Catalog\r\nThe degree is a Ph.D. in geography. Built by River Works. "
        "Atlas located it. Optional aside.\r\n\r\nRiver Works\r\nA company."
    )
    scores = {"Atlas": 0.95, "Catalog": 0.001, "degree": 0.001, "Built": 0.001, "Optional": 0.001}
    result = prune(Judge(keep_scores=scores), text)
    assert result.text == text.replace(" Optional aside.", "")
    assert [dec.reason for dec in result.decisions[:3]] == [
        "evidence_title",
        "evidence_lead",
        "evidence_link",
    ]
    lead = result.decisions[1].source
    assert text[lead.start : lead.end] == "The degree is a Ph.D. in geography."


def test_untitled_first_sentence_and_protected_paragraph():
    text = "Opening fact. A river flows. Sports results.\n\n" + TEXT.split("\n\n")[0]
    scores = {**SCORES, "Opening": 0.001}
    protected = (SourceRange(text.index("Atlas"), text.index("Atlas") + 1),)
    result = prune(Judge(keep_scores=scores), text, protected=protected)
    assert result.text.startswith("Opening fact. A river flows.")
    assert result.text.count("Sports results.") == 1
    assert result.decisions[0].reason == "evidence_lead"


def test_title_alone_cannot_authorize_an_optional_cut():
    scores = {"Atlas": 0.99, "A river": 0.65, "Sports": 0.001}
    result = prune(Judge(keep_scores=scores))
    assert result.text == TEXT and result.stats.attempts == 2
    assert result.decisions[0].reason == "no_confident_sentence"


@pytest.mark.parametrize(
    "limit,reason",
    [
        (ExecutionLimits(max_provider_requests=2), "request_budget"),
        (
            ExecutionLimits(max_attempts_per_batch=1, max_estimated_cost_usd=Decimal("0.00025")),
            "estimated_cost_limit",
        ),
    ],
)
def test_no_unverified_deletions_when_verification_cannot_start(limit, reason):
    result = prune(Judge(), limits=limit, cap=6)
    assert result.text == TEXT and result.stats.attempts == 2
    assert result.provenance["coverage"]["verification_skip_reason"] == reason
    assert not result.provenance["coverage"]["complete"]
    assert rag(result)["verified_sentences"] == 0


def test_verify_skipped_on_small_context():
    class Limited(Judge):
        def estimate_request_tokens(self, request):
            if request.state.startswith("Review evidence"):
                return 100000
            return super().estimate_request_tokens(request)

    result = prune(Limited())
    assert result.text == TEXT
    assert result.provenance["coverage"]["verification_skip_reason"] == "context_limit"


def test_budget_candidates_are_checked_and_ranked_after_vetoes():
    result = prune(Judge(keep_scores={"A river": 0.95, "Sports": 0.2}), cap=9)
    assert "Sports results." not in result.text
    assert rag(result)["verified_sentences"] == 1
    assert result.provenance["budget_pruning"]["extra_spans_dropped"] == 1
    assert rag(result)["retained_source_ids"] == list(IDS)


def test_verification_still_respects_thorough_information_guard():
    result = prune(Judge(info_veto=("Sports",)), thorough=True)
    assert result.text == TEXT and rag(result)["verified_sentences"] == 0
    assert any(d.reason == "concrete_information" for d in result.decisions)


@pytest.mark.parametrize("cap", [40, None])
def test_async_uses_same_dependencies_and_mapping(cap):
    async def execute():
        async with AsyncPruner(Judge(), target=WORDS) as p:
            return await p.prune(
                TEXT,
                goal=GOAL,
                source_ids=IDS,
                policy=PruningPolicy.for_goal(granularity="evidence", max_output_tokens=cap),
            )

    result = asyncio.run(execute())
    sync = prune(Judge(), cap=cap)
    assert result.provenance == sync.provenance and result.source_map == sync.source_map


@pytest.mark.parametrize("cap", [12, None])
def test_recover_named_article_in_source_order_after_optional_cuts(cap):
    text = "Harbor\nDocks opened. Boat races.\n\n" + TEXT
    ids = ("private-third", *IDS)
    judge = Judge(keep_scores={**SCORES, "Harbor": 0.05})
    result = prune(judge, text, ids=ids, cap=cap, goal="Where is Harbor on the river?")
    assert ("budget_pruning" in result.provenance) is (cap is not None)
    assert rag(result)["verified_sentences"] == 1
    assert result.text == "Harbor\nDocks opened.\n\n" + TEXT.replace(" Sports results.", "")
    assert result.decisions[0].reason == "evidence_recovery"
    assert result.decisions[1].reason == "stage1_paragraph_removed"
    assert rag(result)["recovered_source_ids"] == ["private-third"]
    assert set(rag(result)["retained_source_ids"]) == set(ids)
    assert result.stats.output_tokens == 12
    assert all("private-" not in req.state for req in judge.requests)
    assert len({d.unit_id for d in result.decisions}) == len(result.decisions)


def test_unlimited_evidence_preserves_vetoes_and_skips_budget_only_checks():
    vetoed = prune(Judge(veto="dependency"), cap=None)
    assert vetoed.text == TEXT and rag(vetoed)["evidence_vetoes"] == 1
    uncertain = prune(Judge(keep_scores={"A river": 0.95, "Sports": 0.2}), cap=None)
    assert uncertain.text == TEXT and rag(uncertain)["verified_sentences"] == 0
    assert rag(uncertain)["refinement_trigger"] == "evidence"
    assert "budget_pruning" not in uncertain.provenance


@pytest.mark.parametrize(
    "title,goal,recovered",
    [
        ("Harbor", "Where is Harbor?", True),
        ("HARBOR", "Where is Harbor?", True),
        ("Harbor (film)", "Compare Harbor and Lagoon.", True),
        ("Harbor", "Why is Harborside closed?", False),
        ("Harbor", "Compare two rivers.", False),
    ],
)
def test_title_boundaries_and_disambiguation(title, goal, recovered):
    text = TEXT + f"\n\n{title}\nDocks opened. Boat races."
    result = prune(
        Judge(keep_scores={**SCORES, "Docks": 0.2}), text, ids=(*IDS, "third"), goal=goal
    )
    assert ("Docks opened." in result.text) is recovered
    assert "Boat races." not in result.text


def test_recovery_never_displaces_another_source_to_fit():
    text = TEXT + "\n\nHarbor\nDocks opened. Boat races."
    result = prune(
        Judge(keep_scores={**SCORES, "Docks": 0.2}),
        text,
        ids=(*IDS, "third"),
        goal="Where is Harbor?",
        cap=11,
    )
    assert result.text.rstrip() == TEXT.replace(" Sports results.", "")
    assert rag(result)["recovered_source_ids"] == []
    assert result.provenance["budget_pruning"]["budget_met"]


def test_reciprocal_bridge_recovery_without_goal_match():
    text = "Atlas\nA river flows to Delta.\n\nFloods\nJune flood.\n\nDelta\nThe Atlas mouth. Other."
    result = prune(Judge(keep_scores={"Atlas mouth": 0.15}), text, ids=("a", "f", "d"))
    assert rag(result)["recovered_source_ids"] == ["d"]
    assert result.text.endswith("The Atlas mouth.")


def test_same_document_cannot_be_recovered_twice():
    text = TEXT + "\n\nHarbor\nDocks opened.\n\nOther Port\nFerries sailed."
    result = prune(
        Judge(keep_scores={**SCORES, "Docks": 0.2, "Ferries": 0.1}),
        text,
        ids=(*IDS, "third", "third"),
        goal="Compare Harbor with Other Port.",
    )
    assert rag(result)["recovered_source_ids"] == ["third"]
    assert result.text.rstrip().endswith("Docks opened.")


def test_rescued_paragraph_is_left_whole_in_optional_pass():
    result = prune(Judge(keep_scores={"A river": 0.15, "Sports": 0.001}))
    assert rag(result)["rescued_source_ids"] == [IDS[0]]
    assert rag(result)["target_paragraph_ids"] == [] and result.text == TEXT
    assert result.stats.attempts == 1


def test_small_provider_batches_still_ask_all_three_questions_per_candidate():
    judge = Judge(max_questions=4)
    text = "A river flows. Sports results. Sports again.\n\nDelta."
    result = prune(judge, text)
    assert result.text == "A river flows.\n\nDelta."
    assert all(len(req.questions) <= 4 for req in judge.requests)
    assert rag(result)["verified_sentences"] == 2
    assert rag(result)["verification_requests"] >= 2


def test_equal_fact_totals_can_hide_a_loss_and_a_recovery():
    from benchmarks.evidence_rag import transitions

    a = dict(id="one", budget=256, credited=[0], facts=2, support=1, complete=0, em=0, f1=0)
    b = dict(a, credited=[1])
    c = dict(a, id="two")
    stats = transitions([a, c], [b, c])
    assert stats["lost_facts"] == stats["recovered_facts"] == 1
    assert stats["regression_rate"] == stats["recovery_rate"] == 50
    assert stats["both"] == 1
    with pytest.raises(AssertionError):
        transitions([a, c], [c, b])


def test_unlimited_benchmark_uses_default_two_stage_and_counts_newly_complete_answers():
    from benchmarks.evidence_rag import transitions, unlimited_cases

    titles = ["Atlas", "Delta"]
    cases = list(unlimited_cases({"context": {"title": titles}}))
    assert cases[0] == (PruningPolicy.for_goal(), {}, None)
    assert [policy.granularity for policy, _, _ in cases[1:]] == [
        "adaptive",
        "selective",
        "evidence",
    ]
    for policy, kwargs, cap in cases[1:]:
        assert policy.min_sources == 2 and kwargs == {"source_ids": titles}
        assert policy.max_output_tokens is cap is None

    before = dict(id="one", budget=None, credited=[0], facts=2, support=1, complete=0, em=1, f1=1)
    after = dict(before, credited=[0, 1], support=2, complete=1)
    stats = transitions([before], [after])
    assert stats["f1_on_newly_complete"] == {"wins": 0, "ties": 1, "losses": 0}


def test_budget_uses_strength_of_non_vetoed_evidence():
    class Graded(Judge):
        def evaluate(self, request, **kwargs):
            result = super().evaluate(request, **kwargs)
            if request.state.startswith("Review evidence"):
                return replace(result, answers={**result.answers, "u00003.bridge": 0.48})
            return result

    text = "Atlas\nA river flows. Sports results. Extra sentences.\n\nDelta\nThe river ends here."
    result = prune(Graded(keep_scores={"A river": 0.95, "Sports": 0.1, "Extra": 0.2}), text, cap=11)
    assert result.text == TEXT
    assert rag(result)["verified_sentences"] == 2
    assert result.provenance["budget_pruning"]["extra_spans_dropped"] == 1


def test_invalid_verification_response_falls_back_to_input():
    class Broken(Judge):
        def evaluate(self, request, **kwargs):
            response = super().evaluate(request, **kwargs)
            if request.state.startswith("Review evidence"):
                return replace(response, answers={})
            return response

    result = prune(Broken())
    assert result.status == "fallback" and result.text == TEXT
    assert "adaptive" not in result.provenance.get("coverage", {})


def test_recovery_cannot_use_an_opaque_identifier_as_a_title():
    result = prune(
        Judge(keep_scores={**SCORES, "Unrelated": 0.2}),
        text=TEXT + "\n\nUnrelated source. Road closures.",
        ids=(*IDS, "secret-id"),
        goal="Look up secret-id.",
    )
    assert "Unrelated" not in result.text
    assert not rag(result)["recovered_source_ids"]


def test_verification_uses_three_distinct_remote_predicates():
    import httpx
    from test_perplexity_provider import _make_perplexity_handler

    from lessiswise.providers import PerplexityDecisionsProvider

    seen = []
    handler = _make_perplexity_handler(seen=seen)

    def respond(request):
        result = handler(request)
        payload = result.json()
        for name, spec in seen[-1]["questions"].items():
            if spec["instructions"] == "Classify <s3>.":
                payload["answers"][name].update(
                    choice="drop", probabilities={"keep": 0.005, "drop": 0.995}
                )
        return httpx.Response(200, json=payload)

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        provider = PerplexityDecisionsProvider(
            api_key="pplx-test-key", model="pplx-decider-flash-v1.3", client=client
        )
        result = prune(provider)
    assert result.text == TEXT.replace(" Sports results.", "")
    checks = seen[-1]["questions"].values()
    assert len({q["instructions"] for q in checks}) == 3 and all(
        q["type"] == "noul" for q in checks
    )
