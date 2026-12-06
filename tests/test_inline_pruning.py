"""Contract tests for inline-marked (<sN>) pruning, windowing, task_focused, and budget ranking."""

from __future__ import annotations

import re
from decimal import Decimal
from typing import Any

import pytest

from lessiswise import (
    GOALS,
    ConfigurationError,
    ExecutionLimits,
    Pruner,
    PruningPolicy,
    SourceRange,
    Status,
    TargetProfile,
)
from lessiswise.api import PruneRequest
from lessiswise.models import (
    DecisionRequest,
    DecisionResponse,
    ProviderCapabilities,
    ProviderUsage,
)
from lessiswise.providers.flash import FlashScoringProvider
from lessiswise.providers.openai_decisions import OpenAIDecisionsProvider

_SPAN_RE = re.compile(r"<s(\d+)>(.*?)</s\1>", re.DOTALL)


class InlineMockProvider:
    """Deterministic categorical decider over inline-marked (<sN>) windows."""

    name = "inline-mock"
    model = "inline-mock-v1"
    pricing = None

    def __init__(
        self,
        *,
        drop_phrases: tuple[str, ...] = (),
        contact_phrases: tuple[str, ...] = (),
        keep_scores: dict[str, float] | None = None,
        review_windows: set[int] | None = None,
        info_veto: tuple[str, ...] = (),
        intent_veto: tuple[str, ...] = (),
        max_context_tokens: int = 32_000,
        max_questions: int = 256,
        max_concurrency: int = 1,
    ) -> None:
        self.drop_phrases = drop_phrases
        self.contact_phrases = contact_phrases
        self.keep_scores = keep_scores or {}
        self.review_windows = review_windows or set()
        self.info_veto = info_veto
        self.intent_veto = intent_veto
        self.capabilities = ProviderCapabilities(
            max_request_tokens=max_context_tokens,
            max_context_tokens=max_context_tokens,
            max_questions=max_questions,
            supports_choice_readout=True,
            supports_shared_scoring=True,
            max_concurrency=max_concurrency,
        )
        self.requests: list[DecisionRequest] = []

    def evaluate(
        self, request: DecisionRequest, *, timeout: float, max_response_bytes: int
    ) -> DecisionResponse:
        self.requests.append(request)
        spans = {int(m.group(1)): m.group(2) for m in _SPAN_RE.finditer(request.state)}
        answers: dict[str, float] = {}
        by_unit: dict[str, list[Any]] = {}
        for q in request.questions:
            by_unit.setdefault(q.unit_id, []).append(q)

        for unit_id, qs in by_unit.items():
            if unit_id.endswith(".document_review"):
                win_idx = int(unit_id.split(".", 1)[0][1:])
                answers[qs[0].name] = 0.95 if win_idx in self.review_windows else 0.02
                continue
            num_match = re.search(r"<s(\d+)>", qs[0].instructions)
            assert num_match is not None
            span_text = spans[int(num_match.group(1))]
            if not qs[0].options:
                # Verification guard predicates
                for q in qs:
                    if q.name.endswith(".information"):
                        answers[q.name] = (
                            0.92 if any(p in span_text for p in self.info_veto) else 0.05
                        )
                    elif q.name.endswith(".author_intent"):
                        answers[q.name] = (
                            0.88 if any(p in span_text for p in self.intent_veto) else 0.04
                        )
                continue

            options = qs[0].options
            custom_keep = next(
                (score for phrase, score in self.keep_scores.items() if phrase in span_text), None
            )
            if custom_keep is not None:
                rem = round(1.0 - custom_keep, 6)
                dist = (
                    {"keep": custom_keep, "drop": rem}
                    if options == ("keep", "drop")
                    else {"keep": custom_keep, "drop": rem, "contact": 0.0}
                )
            elif any(p in span_text for p in self.contact_phrases) and "contact" in options:
                dist = {"keep": 0.05, "drop": 0.05, "contact": 0.90}
            elif any(p in span_text for p in self.drop_phrases):
                dist = (
                    {"keep": 0.05, "drop": 0.95}
                    if options == ("keep", "drop")
                    else {"keep": 0.05, "drop": 0.90, "contact": 0.05}
                )
            else:
                dist = (
                    {"keep": 0.95, "drop": 0.05}
                    if options == ("keep", "drop")
                    else {"keep": 0.94, "drop": 0.04, "contact": 0.02}
                )
            for q in qs:
                assert q.option_index is not None
                answers[q.name] = dist[options[q.option_index]]
        return DecisionResponse(
            answers,
            self.model,
            ProviderUsage(
                input_tokens=100, output_tokens=0, model_evaluations=1, decision_slots=len(by_unit)
            ),
        )


class WordCounter:
    """Exact whitespace-word counter for deterministic budget-pruning tests."""

    basis = "test_words"
    exact = True

    def count(self, text: str) -> int:
        return len(text.split())


def test_inline_preserve_facts_protects_fences_caller_ranges_and_escapes_markers():
    code = "```yaml\nretries: 0\n```"
    source = (
        "🧪 Hello team!\r\n\r\n"
        f"{code}\r\n\r\n"
        "The backup failed with <s9> error.\r\n"
        "Call me at 555-0100.\r\n"
        "Thanks so much!"
    )
    protected = SourceRange(source.index("Thanks"), len(source))
    provider = InlineMockProvider(
        drop_phrases=("Hello team!", "Thanks so much!"),
        contact_phrases=("555-0100",),
    )
    policy = PruningPolicy.cleanup(remove_boilerplate=True, remove_contact_details=False)
    assert policy.passage_strategy == "inline"
    assert policy.delete_threshold == 0.55

    with Pruner(provider, policy=policy) as pruner:
        result = pruner.prune(source, protected_ranges=(protected,))

    assert result.status == Status.PRUNED
    assert len(provider.requests) == 1
    wire = provider.requests[0].state
    assert "&lt;s9>" in wire
    assert "<s1>🧪 Hello team!</s1>" in wire
    # Fenced block and caller-protected text must never be tagged <sN>.
    assert "<s" not in wire[wire.index("```yaml") : wire.index("```", wire.index("```yaml") + 3)]
    assert "Hello team!" not in result.text
    assert code in result.text
    assert "The backup failed with <s9> error." in result.text
    assert "555-0100" in result.text  # contact cleanup disabled
    assert "Thanks so much!" in result.text  # caller protected
    assert result.provenance["coverage"]["complete"] is True
    assert result.provenance["coverage"]["windows_total"] == 1

    # Now enable contact cleanup and verify 555-0100 is dropped.
    policy_contacts = PruningPolicy.cleanup(remove_boilerplate=True, remove_contact_details=True)
    with Pruner(provider, policy=policy_contacts) as pruner:
        res2 = pruner.prune(source, protected_ranges=(protected,))
    assert "555-0100" not in res2.text
    assert code in res2.text
    assert "Thanks so much!" in res2.text


def test_inline_thorough_runs_compact_guards_only_on_proposed_deletions():
    source = (
        "Hello everyone!\n"
        "We moved the rack yesterday.\n"
        "Could you also recommend a dock?\n"
        "Server R6 failed with E-42."
    )
    provider = InlineMockProvider(
        drop_phrases=("Hello everyone!", "moved the rack", "recommend a dock"),
        info_veto=("moved the rack",),
        intent_veto=("recommend a dock",),
    )
    policy = PruningPolicy.cleanup(
        passage_strategy="inline", thorough=True, remove_boilerplate=True
    )
    assert policy.verify_removals is True
    with Pruner(provider, policy=policy) as pruner:
        result = pruner.prune(source)

    assert len(provider.requests) == 2
    # Wave 2 must reuse the exact same marked state and only guard the 3 proposed spans.
    assert provider.requests[1].state == provider.requests[0].state
    assert len(provider.requests[1].questions) == 6
    assert "Hello everyone!" not in result.text
    assert "We moved the rack yesterday." in result.text
    assert "Could you also recommend a dock?" in result.text
    assert "Server R6 failed with E-42." in result.text
    reasons = {source[d.source.start : d.source.end]: d.reason for d in result.decisions}
    assert reasons["We moved the rack yesterday."] == "concrete_information"
    assert reasons["Could you also recommend a dock?"] == "author_intent"


def test_task_focused_pruning_drops_unrelated_topics_and_irrelevant_fenced_blocks():
    irrelevant_code = "```sql\nSELECT * FROM lunch_menu;\n```"
    relevant_code = "```yaml\ntls_renew: true\n```"
    source = (
        "Coffee machine is fixed.\n\n"
        f"{irrelevant_code}\n\n"
        "Cert-manager failed on prod-west-1.\n\n"
        f"{relevant_code}"
    )
    provider = InlineMockProvider(drop_phrases=("Coffee machine", "lunch_menu"))
    policy = PruningPolicy.cleanup(mode="task_focused")

    with pytest.raises(ConfigurationError, match="requires a goal"):
        Pruner(provider, policy=policy).prune(source)

    with Pruner(provider, policy=policy) as pruner:
        result = pruner.prune(source, goal="Fix TLS certificate renewal")

    assert result.status == Status.PRUNED
    assert "Coffee machine" not in result.text
    assert "lunch_menu" not in result.text
    assert "Cert-manager failed on prod-west-1." in result.text
    assert relevant_code in result.text
    assert "Goal: Fix TLS certificate renewal" in provider.requests[0].state


def test_automatic_paragraph_windowing_uses_untagged_overlap_and_exact_global_map():
    paras = [
        f"Paragraph {i}: Filler greeting here. "
        f"Substantive fact {i} is critical for production ops and diagnostics."
        for i in range(8)
    ]
    source = "\n\n".join(paras)
    provider = InlineMockProvider(drop_phrases=("Filler greeting here.",))
    policy = PruningPolicy.cleanup(remove_boilerplate=True, window_chars=260)

    with Pruner(
        provider, policy=policy, limits=ExecutionLimits(max_provider_requests=32)
    ) as pruner:
        result = pruner.prune(source)

    assert result.status == Status.PRUNED
    assert len(provider.requests) >= 3
    cov = result.provenance["coverage"]
    assert cov["complete"] is True
    assert cov["windows_total"] == cov["windows_assessed"] == len(provider.requests)
    assert cov["assessed_chars"] > 0

    # Every tagged span across all windows must appear in exactly one window.
    all_tagged: list[str] = []
    for idx, req in enumerate(provider.requests):
        tagged = [m.group(2) for m in _SPAN_RE.finditer(req.state)]
        all_tagged.extend(tagged)
        # Middle windows must carry untagged read-only overlap context.
        if 0 < idx < len(provider.requests) - 1:
            assert "read-only context" in req.state
    assert len(all_tagged) == len(set(all_tagged))

    # Every filler greeting dropped, every substantive fact preserved verbatim!
    assert "Filler greeting here." not in result.text
    for i in range(8):
        assert (
            f"Substantive fact {i} is critical for production ops and diagnostics." in result.text
        )


def test_window_document_review_guard_on_window_zero_protects_entire_document():
    source = "Please review this entire draft.\n\n" + "\n\n".join(
        f"Filler line {i} should stay intact because window zero asked for review "
        "of the entire document."
        for i in range(8)
    )
    provider = InlineMockProvider(drop_phrases=("Filler line",), review_windows={0})
    policy = PruningPolicy.cleanup(remove_boilerplate=True, window_chars=260)

    with Pruner(
        provider, policy=policy, limits=ExecutionLimits(max_provider_requests=16)
    ) as pruner:
        result = pruner.prune(source)

    assert result.status == Status.UNCHANGED
    assert result.text == source
    assert all(d.reason == "protected_review_task" for d in result.decisions)


def test_budget_pruning_ranks_by_keep_probability_and_honors_safety_floor():
    source = (
        "Alpha critical outage on db-1.\n"
        "Beta useful diagnostic timing note.\n"
        "Gamma minor background detail here.\n"
        "Delta low value contextual remark."
    )
    provider = InlineMockProvider(
        keep_scores={
            "Alpha": 0.96,  # >= 0.85 safety floor -> NEVER dropped
            "Beta": 0.80,
            "Gamma": 0.65,
            "Delta": 0.50,  # lowest -> dropped first
        }
    )
    target = TargetProfile(WordCounter(), Decimal("2.00"))
    policy = PruningPolicy.cleanup(
        remove_boilerplate=True,
        max_output_tokens=11,
        min_keep_probability=0.85,
    )
    with Pruner(provider, policy=policy, target=target) as pruner:
        result = pruner.prune(source)

    assert result.status == Status.PRUNED
    # Delta (0.50) and Gamma (0.65) dropped; Alpha (0.96) and Beta (0.80) kept (10 words <= 11).
    assert "Alpha critical outage on db-1." in result.text
    assert "Beta useful diagnostic timing note." in result.text
    assert "Gamma" not in result.text
    assert "Delta" not in result.text
    bp = result.provenance["budget_pruning"]
    assert bp["budget_met"] is True
    assert bp["achieved_tokens"] <= 11
    assert bp["extra_spans_dropped"] == 2
    assert bp["exact_counter"] is True
    assert not any("budget_tokens_estimated" in w for w in result.warnings)

    # Now demand an impossible 2-word budget: Alpha (0.96 >= 0.85) MUST survive!
    with Pruner(provider, policy=policy, target=target) as pruner:
        tight = pruner.prune(source, max_output_tokens=2)
    assert "Alpha critical outage on db-1." in tight.text
    assert "Beta" not in tight.text
    assert tight.provenance["budget_pruning"]["budget_met"] is False


def test_budget_pruning_without_target_uses_estimated_counter_with_warning():
    source = (
        "Essential error E-42 on primary node.\n"
        "Optional secondary context sentence one.\n"
        "Optional secondary context sentence two."
    )
    provider = InlineMockProvider(
        keep_scores={"Essential": 0.95, "sentence one": 0.70, "sentence two": 0.55}
    )
    policy = PruningPolicy.cleanup(remove_boilerplate=True)
    with Pruner(provider, policy=policy) as pruner:
        result = pruner.prune(source, max_output_tokens=12)

    assert "Essential error E-42 on primary node." in result.text
    assert "sentence two" not in result.text
    assert result.provenance["budget_pruning"]["exact_counter"] is False
    assert any("budget_tokens_estimated" in w for w in result.warnings)


def test_flash_and_openai_decisions_wire_parity_on_inline_requests():
    class FlashRef(FlashScoringProvider):
        name = "flash"
        model = "flash-ref"

    flash = FlashRef(None)
    openai = OpenAIDecisionsProvider()
    assert flash.capabilities.max_concurrency == 1
    assert openai.capabilities.max_concurrency == 8

    policy = PruningPolicy.cleanup(mode="task_focused")
    source = "Coffee was great.\nTLS cert expires Friday."
    plan_f = Pruner(flash, policy=policy).plan(source, goal="Check TLS expiry")
    plan_o = Pruner(openai, policy=policy).plan(source, goal="Check TLS expiry")
    assert plan_f.requests == plan_o.requests
    req = plan_f.requests[0]
    assert req.shared_edit_context is False
    f_wire, _ = flash.wire(req)
    o_payload = openai.payload(req)
    assert o_payload["input"] == f_wire["context"]
    assert len(o_payload["questions"]) == len(f_wire["questions"]) == 2
    assert [q["instructions"] for q in o_payload["questions"]] == [
        q["instructions"] for q in f_wire["questions"]
    ]


def test_api_request_schema_accepts_goal_and_max_output_tokens():
    req = PruneRequest(
        text="Hello! Backup failed.",
        goal="Diagnose backup",
        max_output_tokens=128,
        min_keep_probability=0.8,
    )
    policy = req.policy()
    assert policy.mode == "task_focused"
    assert policy.passage_strategy == "inline"
    assert policy.max_output_tokens == 128
    assert policy.min_keep_probability == 0.8

    with pytest.raises(ValueError, match="Goal"):
        PruneRequest(text="Hello!", goal="   ")
    with pytest.raises(ValueError, match="passages mode"):
        PruneRequest(text="Hello!", mode="words", goal="Diagnose")
    with pytest.raises(ValueError, match="passages mode"):
        PruneRequest(text="Hello!", mode="words", max_output_tokens=50)


def test_for_goal_factory_and_builtin_goal_presets():
    assert set(GOALS) >= {"support_ticket", "facts", "technical"}
    policy = PruningPolicy.for_goal(max_output_tokens=300, min_keep_probability=0.9)
    assert policy.mode == "task_focused"
    assert policy.passage_strategy == "inline"
    assert policy.delete_threshold == 0.55
    assert policy.max_output_tokens == 300
    assert policy.min_keep_probability == 0.9

    provider = InlineMockProvider(drop_phrases=("Coffee machine",))
    with Pruner(provider, policy=policy) as pruner:
        res = pruner.prune(
            "Coffee machine is great.\nBackup job failed with error E-42.",
            goal=GOALS["support_ticket"],
        )
    assert res.text == "Backup job failed with error E-42."
    assert GOALS["support_ticket"] in provider.requests[0].state


def test_paragraph_granularity_scores_whole_blocks_and_defaults_to_large_window():
    articles = [
        f"Article {i}\nDistractor topic {i} sentence one. Distractor topic {i} sentence two."
        for i in range(6)
    ]
    articles[1] = "Bridge Entity\nRoger served under President Nixon. Extra bio fluff."
    articles[5] = "President Nixon\nNixon served from 1969 until 1974. Another extra detail."
    source = "\n\n".join(articles)

    policy = PruningPolicy.for_goal(granularity="paragraph")
    assert policy.granularity == "paragraph"
    assert policy.window_chars == 16_000

    provider = InlineMockProvider(drop_phrases=("Distractor topic",))
    with Pruner(provider, policy=policy) as pruner:
        result = pruner.prune(source, goal="Find what years Roger's president served.")

    # Entire 6-article context scored in ONE request with only 6 paragraph questions (not 18).
    assert len(provider.requests) == 1
    tagged = [m.group(2) for m in _SPAN_RE.finditer(provider.requests[0].state)]
    assert len(tagged) == 6
    assert "Roger served under President Nixon." in result.text
    assert "Nixon served from 1969 until 1974." in result.text
    assert "Distractor topic" not in result.text


def test_two_stage_granularity_filters_paragraphs_globally_then_refines_sentences():
    distractors = [
        f"Distractor {i}\nUnrelated article {i} line one. Unrelated article {i} line two."
        for i in range(6)
    ]
    gold1 = (
        "Gold Hop One\n"
        "Brown State Fishing Lake is in Brown County.\n"
        "Borderline context sentence about local geography.\n"
        "Fluff sentence about picnic tables."
    )
    gold2 = (
        "Gold Hop Two\nThe 2010 county population was 9,984.\nFluff sentence about local parade."
    )
    source = "\n\n".join([gold1, *distractors[:4], gold2, *distractors[4:]])
    # Caller-protect one phrase inside a distractor paragraph to verify Stage 1 honors protections.
    prot_phrase = "Unrelated article 0 line one."
    prot = SourceRange(source.index(prot_phrase), source.index(prot_phrase) + len(prot_phrase))

    provider = InlineMockProvider(
        drop_phrases=("Unrelated article",),
        keep_scores={
            "9,984": 0.99,
            "Brown County": 0.95,
            "Borderline context": 0.15,  # 0.85 drop (< 0.98 Stage 2 floor) -> retained
            "Fluff sentence": 0.01,  # 0.99 drop (> 0.98 Stage 2 floor) -> dropped
        },
    )
    policy = PruningPolicy.for_goal(granularity="two_stage", window_chars=300)

    with Pruner(provider, policy=policy) as pruner:
        result = pruner.prune(
            source,
            goal="What is the population of the county containing Brown State Fishing Lake?",
            protected_ranges=(prot,),
        )

    # Stage 1 saw ALL 8 paragraphs together in 1 request; Stage 2 refined only surviving paragraphs.
    assert len(provider.requests) >= 2
    stage1_spans = [m.group(2) for m in _SPAN_RE.finditer(provider.requests[0].state)]
    assert len(stage1_spans) == 7  # 8 paragraphs minus 1 caller-protected paragraph
    assert "Brown State Fishing Lake is in Brown County." in result.text
    assert "Borderline context sentence about local geography." in result.text
    assert "The 2010 county population was 9,984." in result.text
    assert prot_phrase in result.text
    assert "Fluff sentence" not in result.text
    assert "Unrelated article 3" not in result.text
    cov = result.provenance["coverage"]
    assert cov["stage1_windows"] == 1
    assert cov["stage1_paragraphs_dropped"] == 5
    assert cov["complete"] is True


def test_two_stage_short_document_uses_single_sentence_pass():
    source = "Hello! Server SRV-01 failed at 02:30."
    provider = InlineMockProvider(drop_phrases=("Hello!",))
    policy = PruningPolicy.for_goal(granularity="two_stage")
    with Pruner(provider, policy=policy) as pruner:
        result = pruner.prune(source, goal="Keep server failures.")
    assert len(provider.requests) == 1
    assert result.text == "Server SRV-01 failed at 02:30."


def test_oversized_single_paragraph_splits_respecting_window_chars():
    # Simulate a MeetingBank-style wall-of-text transcript with ZERO blank lines.
    sentences = [
        f"Sentence {i}: Good morning council members, let us discuss item {i} in detail today."
        for i in range(40)
    ]
    source = " ".join(sentences)
    assert "\n" not in source
    assert len(source) > 3000

    provider = InlineMockProvider(drop_phrases=("Sentence 0:",))
    policy = PruningPolicy.for_goal(window_chars=600)
    with Pruner(
        provider, policy=policy, limits=ExecutionLimits(max_provider_requests=32)
    ) as pruner:
        result = pruner.prune(source, goal="Keep substantive council items.")

    # Must split into ~6 windows respecting window_chars=600 instead of 1 giant 40-span window.
    assert len(provider.requests) >= 4
    assert all(len(req.questions) // 2 <= 12 for req in provider.requests)
    assert "Sentence 0:" not in result.text
    assert "Sentence 39:" in result.text
    assert result.provenance["coverage"]["complete"] is True


def test_granularity_validation_errors():
    with pytest.raises(ConfigurationError, match="granularity"):
        PruningPolicy(granularity="invalid")  # type: ignore[arg-type]
    with pytest.raises(ConfigurationError, match="inline"):
        PruningPolicy.cleanup(granularity="paragraph", passage_strategy="guarded")
    with pytest.raises(ValueError, match="passages mode"):
        PruneRequest(text="Hello!", mode="words", granularity="paragraph")
