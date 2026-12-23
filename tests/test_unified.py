"""Behavioral contracts for the public Unified planner."""

import asyncio
from dataclasses import fields

import pytest
from test_inline_limits import PricedProvider
from test_inline_pruning import WordCounter

from lessiswise import AsyncPruner, Pruner, PruningPolicy, SourceRange, TargetProfile
from lessiswise.api import PruneRequest
from lessiswise.cli import main
from lessiswise.rendering import validate_mapping

TARGET = TargetProfile(WordCounter())
GOAL = "Keep the relevant facts."


@pytest.mark.parametrize(
    "name,value",
    [
        ("mode", "task-focused"),
        ("granularity", "adaptive"),
        ("passage_strategy", "guarded"),
        ("policy_profile", "model-v1"),
        ("shared_scoring", True),
    ],
)
def test_retired_arguments_fail_closed(name, value):
    assert name not in {f.name for f in fields(PruningPolicy)}
    with pytest.raises(TypeError):
        PruningPolicy(**{name: value})
    with pytest.raises(ValueError):
        PruneRequest(text="Hello!", **{name: value})
    # In particular argparse must never treat --mode as an abbreviation of --model.
    with pytest.raises(SystemExit) as exc:
        main(["plan", "-", "--provider", "perplexity", "--" + name.replace("_", "-"), str(value)])
    assert exc.value.code == 2


def test_reusing_pruner_never_leaks_the_previous_goal_or_selection():
    provider = PricedProvider(drop_phrases=("Dinner",))
    text = "Dinner at six. Build failed."
    with Pruner(provider, target=TARGET) as p:
        focused = p.prune(text, goal=GOAL, source_ids=["article"])
        clean = p.prune(text)
        assert not p.plan(text, goal=GOAL).deferred_stages
    assert focused.text == "Build failed."
    assert focused.provenance["mode"] == clean.provenance["mode"] == "unified"
    assert focused.provenance["coverage"]["selection"]["retained_source_ids"] == ["article"]
    assert focused.provenance["coverage"]["stage2_windows"] == 0
    assert "selection" not in clean.provenance["coverage"]
    first, second = provider.requests
    assert GOAL in first.state and GOAL not in second.state
    assert len(first.questions[0].options) == 2 and len(second.questions[0].options) == 3


def test_document_paragraphs_do_not_invent_additional_sources():
    text = "Alpha.\n\nBeta.\n\nGamma."
    with Pruner(PricedProvider(keep_scores={"Alpha": 0.9, "Beta": 0.2, "Gamma": 0.1})) as p:
        plain = p.prune(text, goal=GOAL)
        grouped = p.prune(text, goal=GOAL, source_ids=["x", "y", "z"])
        explicit = p.prune(text, goal=GOAL, policy=PruningPolicy(min_sources=2))
    assert plain.text.strip() == "Alpha."
    assert plain.provenance["coverage"]["selection"]["available_sources"] == 1
    assert grouped.text.strip() == explicit.text.strip() == "Alpha.\n\nBeta."
    assert grouped.provenance["coverage"]["selection"]["rescued_source_ids"] == ["y"]


@pytest.mark.parametrize("cap", [None, 20])
def test_local_antecedent_is_restored_without_extra_inference(cap):
    text = "Noise. Ada founded the lab. She ran it for decades."
    provider = PricedProvider(drop_phrases=("Ada", "Noise"))
    result = Pruner(provider, target=TARGET).prune(text, goal=GOAL, max_output_tokens=cap)
    assert result.text == "Ada founded the lab. She ran it for decades."
    assert result.decisions[1].reason == "local_dependency"
    assert result.stats.attempts == 1
    assert result.provenance["coverage"]["selection"]["paragraph_tokens"] == 9
    validate_mapping(text, result.text, result.source_map)


def test_refinement_is_local_and_keeps_context_read_only():
    text = "Archive.\n\nAda designed it. She filed it. Noise. Facts. More."
    provider = PricedProvider(
        keep_scores={"Archive": 0.05, "Ada": 0.01, "Noise": 0.01, "She": 0.99}
    )
    # First pass scores the whole block, then only its sentences.
    provider.keep_scores = {"Ada designed it. She": 0.96, **provider.keep_scores}
    result = Pruner(provider, target=TARGET).prune(
        text,
        goal=GOAL,
        source_ids=["a", "b"],
        policy=PruningPolicy(min_sources=1),
        max_output_tokens=8,
    )
    info = result.provenance["coverage"]["selection"]
    assert info["refinement_trigger"] == "overflow" and result.stats.attempts == 2
    assert result.text == "Ada designed it. She filed it. Facts. More."
    assert "Archive" not in provider.requests[1].state
    validate_mapping(text, result.text, result.source_map)


@pytest.mark.parametrize("cap", [None, 4, 20])
def test_mixed_block_already_fitting_is_kept_whole_without_refinement(cap):
    text = "Keep. Noise. More.\n\nSecond."
    provider = PricedProvider(
        keep_scores={"Keep. Noise": 0.62, "Keep": 0.65, "Noise": 0.01, "More": 0.42}
    )
    with Pruner(provider, target=TARGET) as p:
        if cap is None:
            assert not p.plan(text, goal=GOAL).deferred_stages
        result = p.prune(text, goal=GOAL, max_output_tokens=cap)
    assert result.stats.attempts == 1 and result.text == text
    assert result.provenance["coverage"]["selection"]["refinement_trigger"] == "none"


def test_skip_extra_work_after_a_selective_first_pass():
    text = "First. Second. Third. Fourth. Fifth.\n\nDiscard " + "background. " * 20
    provider = PricedProvider(drop_phrases=("Discard",))
    result = Pruner(provider).prune(text, goal=GOAL)
    assert result.stats.attempts == 1
    assert result.provenance["coverage"]["selection"]["refinement_trigger"] == "none"
    assert result.text.strip() == text.split("\n\n")[0]


@pytest.mark.parametrize("atomic", ["Item | Value | Units. Details.", "~~~py\nprint(42)\n~~~"])
def test_indivisible_records_report_overflow_instead_of_silent_empty_fit(atomic):
    provider = PricedProvider()
    result = Pruner(provider, target=TARGET).prune(atomic, goal=GOAL, max_output_tokens=1)
    assert result.text == atomic
    assert result.stats.attempts == 1
    assert result.provenance["coverage"]["budget_rescue"] == "p00001"
    assert result.provenance["budget_pruning"]["budget_status"] == "exceeded"
    assert result.decisions[0].keep
    validate_mapping(atomic, result.text, result.source_map)


def test_overflow_never_returns_empty_if_refinement_rejects_all_sentences():
    text = "Alpha. Beta.\n\nDiscard."
    provider = PricedProvider(
        keep_scores={"Alpha. Beta.": 0.98, "Alpha": 0.01, "Beta": 0.01, "Discard": 0.01}
    )
    result = Pruner(provider, target=TARGET).prune(text, goal=GOAL, max_output_tokens=1)
    info = result.provenance["coverage"]["selection"]
    assert info["refinement_rollback_reason"] == "empty_selection"
    assert result.text.strip() == "Alpha. Beta."
    assert not result.provenance["budget_pruning"]["budget_met"]
    validate_mapping(text, result.text, result.source_map)


def test_tight_budget_backfills_a_fitting_unit_before_an_oversized_one():
    text = "Extremely long important sentence. Short."
    result = Pruner(
        PricedProvider(keep_scores={"Extremely": 0.99, "Short": 0.53}), target=TARGET
    ).prune(text, goal=GOAL, max_output_tokens=1)
    assert result.text == "Short." and result.provenance["budget_pruning"]["budget_met"]
    validate_mapping(text, result.text, result.source_map)


def test_async_structured_records_and_protections_have_identical_offsets():
    text = "Field | Price | USD.\r\n\r\nNoise. Keep this."
    protected = (SourceRange(0, 5),)
    options = dict(goal=GOAL, max_output_tokens=2, protected_ranges=protected)

    def judge():
        return PricedProvider(keep_scores={"Noise. Keep": 0.8, "Noise": 0.01, "Keep": 0.95})

    async def execute():
        async with AsyncPruner(judge(), target=TARGET) as p:
            return await p.prune(text, **options)

    a = asyncio.run(execute())
    b = Pruner(judge(), target=TARGET).prune(text, **options)
    assert a.text == b.text and a.text.startswith("Field | Price | USD.")
    assert a.source_map == b.source_map and a.decisions == b.decisions
    assert not a.provenance["budget_pruning"]["budget_met"]
    validate_mapping(text, a.text, a.source_map, protected)
