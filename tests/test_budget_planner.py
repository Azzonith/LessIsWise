"""Regression tests for Unified's local selection and capacity decisions."""

import asyncio

import pytest
from test_inline_limits import PricedProvider
from test_inline_pruning import WordCounter

from lessiswise import AsyncPruner, Pruner, PruningPolicy, SourceRange, TargetProfile
from lessiswise.rendering import validate_mapping

TARGET = TargetProfile(WordCounter())
GOAL = "Find the launch date."


def prune(text, cap=None, *, goal=GOAL, provider=None, **options):
    with Pruner(provider or PricedProvider(), target=TARGET) as p:
        result = p.prune(text, goal=goal, max_output_tokens=cap, **options)
    validate_mapping(text, result.text, result.source_map, options.get("protected_ranges", ()))
    assert result.status in ("pruned", "unchanged")
    if cap is not None:
        report = result.provenance["budget_pruning"]
        assert report["achieved_tokens"] == len(result.text.split())
        assert report["budget_met"] == (len(result.text.split()) <= cap)
    return result


def test_long_unlimited_blocks_keep_first_selection_and_known_call_cost():
    text = "One. Two. Three. Four. Five.\n\nSix. Seven. Eight. Nine. Ten."
    provider = PricedProvider()
    with Pruner(provider, target=TARGET) as p:
        plan = p.plan(text, goal=GOAL)
        assert plan.estimated_cost_usd is not None and not plan.deferred_stages
        assert not provider.requests
        result = p.prune(text, goal=GOAL)
    assert result.text == text and result.stats.attempts == 1
    assert result.provenance["coverage"]["stage2_windows"] == 0


def test_whole_block_fit_skips_weak_competing_prose():
    text = "Launch Monday. Site Berlin.\n\nMaybe later. Background noise."
    result = prune(text, 4, provider=PricedProvider(keep_scores={"Maybe": 0.53}))
    assert result.text.strip() == "Launch Monday. Site Berlin."
    info = result.provenance["coverage"]["selection"]
    assert not info["paragraph_fit"] and info["whole_block_tokens"] == 4
    assert not info["target_paragraph_ids"] and result.stats.attempts == 1


def test_dropping_a_duplicate_whole_block_needs_no_more_inference():
    text = "Launch Monday. Site Berlin.\n\nLAUNCH MONDAY. Site   Berlin."
    result = prune(text, 4)
    assert result.text.strip() == "Launch Monday. Site Berlin."
    assert result.stats.attempts == 1
    assert result.provenance["coverage"]["selection"]["target_paragraph_ids"] == []


def test_refinement_only_sends_competing_blocks_and_projects_correct_offsets():
    text = "Fixed.\r\n\r\nLaunch Monday. Noise here.\r\n\r\nAside. Extra detail."
    provider = PricedProvider(keep_scores={"Launch": 0.98, "Noise": 0.005, "Aside": 0.52})
    result = prune(text, 3, provider=provider, protected_ranges=(SourceRange(0, 5),))
    assert result.stats.attempts == 2
    assert result.provenance["coverage"]["selection"]["target_paragraph_ids"] == ["p00002"]
    state = provider.requests[1].state
    assert "Fixed." not in state and "Aside." not in state
    assert "Launch Monday." in state
    assert result.text.strip() == "Fixed.\r\n\r\nLaunch Monday."


def test_no_refinement_when_binding_protection_already_exceeds_target():
    text = "Keep this intact.\n\nLaunch Monday. Noise here."
    result = prune(text, 1, protected_ranges=(SourceRange(0, 4),))
    assert result.text.strip() == "Keep this intact."
    assert result.stats.attempts == 1
    assert result.provenance["coverage"]["budget_constraint"] == "fixed_content"
    assert not result.provenance["budget_pruning"]["budget_met"]


def test_refinement_stops_after_enough_competing_blocks_have_been_selected():
    text = "Strong. Intact.\n\nMiddle. Padding.\n\nExtra."
    provider = PricedProvider(
        keep_scores={"Strong": 0.99, "Middle": 0.91, "Extra": 0.84, "Padding": 0.005}
    )
    result = prune(text, 4, provider=provider)
    assert result.stats.attempts == 2
    assert result.provenance["coverage"]["selection"]["target_paragraph_ids"] == ["p00002"]
    assert "Strong" not in provider.requests[1].state
    assert result.text == "Strong. Intact.\n\nMiddle.\n\nExtra."


def test_unsplittable_record_above_cap_cannot_benefit_from_refining_other_blocks():
    text = "Keep. Intact.\n\nName | Value | Units"
    result = prune(text, 2)
    assert result.text.strip() == "Keep. Intact."
    assert result.stats.attempts == 1


@pytest.mark.parametrize("goal", [GOAL, None])
def test_shorter_passages_cannot_outvote_the_strongest_fitting_passage(goal):
    text = "Alpha one two three four.\n\nBeta two.\n\nGamma three four."
    provider = PricedProvider(keep_scores={"Alpha": 0.96, "Beta": 0.92, "Gamma": 0.90})
    result = prune(text, 5, goal=goal, provider=provider)
    assert result.text.strip() == "Alpha one two three four."
    assert result.stats.attempts == 1
    assert [d.keep for d in result.decisions] == [True, False, False]


def test_gap_refill_skips_oversize_items_without_evicting_stronger_evidence():
    text = "Primary server offline.\n\nExtra detail here.\n\nLaunch date."
    provider = PricedProvider(keep_scores={"Primary": 0.96, "Extra": 0.95, "Launch": 0.7})
    result = prune(text, 5, provider=provider)
    assert result.text == "Primary server offline.\n\nLaunch date."
    assert result.stats.attempts == 1


def test_refill_finds_a_short_eligible_unit_beyond_the_trial_limit():
    text = "\n\n".join([f"Long record {i}." for i in range(70)] + ["OK."])
    result = prune(text, 1, provider=PricedProvider(keep_scores={"OK.": 0.7}))
    assert result.text == "OK."
    assert result.provenance["budget_pruning"]["budget_met"]
    assert result.stats.attempts == 1


def test_tie_breakers_never_override_a_higher_unique_score():
    text = "Monday morning.\n\nBerlin office.\n\nLaunch date."
    provider = PricedProvider(keep_scores={"Monday": 0.98, "Berlin": 0.91, "Launch": 0.90})
    result = prune(text, 4, provider=provider, source_ids=["a", "a", "b"])
    assert result.text.strip() == "Monday morning.\n\nBerlin office."
    assert result.provenance["coverage"]["selection"]["lost_to_budget"] == ["b"]


@pytest.mark.parametrize("goal", [GOAL, "Check facts"])
def test_distinct_sources_break_score_ties(goal):
    text = "Launch announced.\n\nLaunch planned.\n\nDate Monday."
    result = prune(text, 4, goal=goal, source_ids=["a", "a", "b"])
    assert result.text == "Launch announced.\n\nDate Monday."
    assert result.provenance["coverage"]["selection"]["retained_source_ids"] == ["a", "b"]


def test_repeated_passages_are_discounted_even_when_their_scores_are_higher():
    text = "Service recovered.\n\nSERVICE   recovered.\n\nRestart pending."
    provider = PricedProvider(keep_scores={"Restart": 0.78})
    result = prune(text, 4, provider=provider)
    assert result.text == "Service recovered.\n\nRestart pending."


def test_exact_rendering_charges_separators_and_keeps_distinct_information():
    class JoinCounter(WordCounter):
        def count(self, text):
            return len(text.split()) + text.count("\n\n")

    text = "Primary server offline.\n\nQueue full.\n\nQueue full."
    with Pruner(PricedProvider(), target=TargetProfile(JoinCounter())) as p:
        result = p.prune(text, goal="Server", max_output_tokens=7)
    assert result.text.strip() == "Primary server offline.\n\nQueue full."
    assert result.stats.output_tokens == 6 and result.provenance["budget_pruning"]["budget_met"]
    validate_mapping(text, result.text, result.source_map)


@pytest.mark.parametrize(
    "context,dependent",
    [
        ("Action: deploy build 18.", "Observation: successful."),
        ("What changed?", "The launch moved to Monday."),
        ("¿Qué día?", "El lunes."),
        ("# Release calendar", "Monday at noon."),
        ("If the server fails.", "Then restart it."),
        ("Error E-42.", "Resolution for E-42 is a restart."),
        ("Failure E-42.", "E-42 requires a restart."),
        ("Name | Cost", "Backup | 450"),
        ("Ada joined in April.", "She runs the lab."),
    ],
)
def test_local_structure_restores_a_missing_predecessor_without_rescoring(context, dependent):
    text = context + "\r\n\r\n" + dependent
    result = prune(text, provider=PricedProvider(drop_phrases=(context,)))
    assert result.text == text and result.stats.attempts == 1
    assert result.decisions[0].reason == "local_dependency"
    rows = result.provenance["passage_pruning"]["role_passages"]
    assert rows[1]["depends_on"] == rows[0]["id"]


def test_recovery_stops_after_one_link_and_never_crosses_source_ids():
    text = "# Older task\n\nAction: deploy.\n\nObservation: successful."
    provider = PricedProvider(drop_phrases=("# Older", "Action:"))
    restored = prune(text, provider=provider)
    assert restored.text == "Action: deploy.\n\nObservation: successful."
    separate = prune(
        text,
        provider=provider,
        source_ids=["one", "one", "two"],
        policy=PruningPolicy(min_sources=1),
    )
    assert separate.text == "Observation: successful."


def test_packing_cannot_orphan_an_observation_or_lock_the_pair_in_place():
    text = "Action: deploy build 17.\n\nObservation: successful.\n\nFallback available."
    provider = PricedProvider(keep_scores={"Action": 0.01, "Observation": 0.99, "Fallback": 0.6})
    roomy = prune(text, 6, provider=provider)
    assert roomy.text.strip() == "Action: deploy build 17.\n\nObservation: successful."
    tight = prune(text, 2, provider=provider)
    assert tight.text == "Fallback available."
    assert [d.reason for d in tight.decisions[:2]] == ["budget_ranked_removal"] * 2
    assert tight.provenance["passage_pruning"]["role_passages"][1]["dependency_kind"] == "hard"


@pytest.mark.parametrize(
    "context,dependent",
    [
        ("# Release calendar", "Monday at noon."),
        ("When is deployment?", "Monday at noon."),
        ("Ada joined in April.", "She runs the lab."),
        ("Failure E-42.", "E-42 requires a restart."),
    ],
)
def test_soft_dependencies_split_to_preserve_the_stronger_passage(context, dependent):
    text = context + "\n\n" + dependent
    result = prune(
        text, len(dependent.split()), provider=PricedProvider(keep_scores={context: 0.65})
    )
    assert result.text == dependent
    assert result.stats.attempts == 1
    rows = result.provenance["passage_pruning"]["role_passages"]
    assert rows[1]["dependency_kind"] == "soft" and rows[0]["budget_removed"]


def test_soft_links_prefer_related_context_on_equal_scores():
    text = "General notes.\n\n# Calendar\n\nMonday morning."
    assert prune(text, 2).text == "Monday morning."
    assert prune(text, 4).text == "# Calendar\n\nMonday morning."


def test_rescued_context_only_fills_space_when_its_dependent_survives():
    text = "# Release\n\nMonday at noon.\n\nAdditional background details here."
    provider = PricedProvider(drop_phrases=("# Release",), keep_scores={"Additional": 0.6})
    roomy = prune(text, 5, provider=provider)
    assert roomy.text.strip() == "# Release\n\nMonday at noon."
    assert roomy.decisions[0].reason == "local_dependency"
    tight = prune(text, 2, provider=provider)
    assert tight.text.strip() == "Monday at noon."
    assert tight.provenance["coverage"]["budget_constraint"] == "no_fitting_unit"


def test_soft_context_never_expands_a_fixed_dependent_beyond_the_budget():
    text = "# History\n\nMonday morning."
    policy = PruningPolicy(min_keep_probability=0.9)
    result = prune(text, 2, provider=PricedProvider(drop_phrases=("# History",)), policy=policy)
    assert result.text == "Monday morning."
    assert result.provenance["budget_pruning"]["budget_met"]


def test_fixed_observation_preserves_its_explicit_action_even_on_overrun():
    text = "Action: deploy build 18.\n\nObservation: successful."
    provider = PricedProvider(drop_phrases=("Action:",))
    result = prune(text, 2, provider=provider, policy=PruningPolicy(min_keep_probability=0.9))
    assert result.text == text
    assert result.provenance["coverage"]["budget_constraint"] == "fixed_content"
    assert result.decisions[0].reason == "local_dependency"


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Weather continues; launch on Tuesday.", "launch on Tuesday."),
        ("Weather continues — launch on Tuesday.", "launch on Tuesday."),
        ("Weather continues, launch on Tuesday.", "launch on Tuesday."),
        ("«Forecast remains unsettled. Launch next week.»", "Launch next week."),
        ("“Extra detail. Launch next week.”", "Launch next week."),
        ("Forecast pending；launch on Tuesday.", "launch on Tuesday."),
        ("Forecast pending؛ launch on Tuesday.", "launch on Tuesday."),
    ],
)
def test_oversized_prose_fits_at_original_boundaries_without_another_call(text, expected):
    result = prune(text, 3)
    assert result.text == expected and result.stats.attempts == 1
    assert result.provenance["coverage"]["clause_parent"] == "u00001"
    rows = result.provenance["passage_pruning"]["role_passages"]
    assert {row["inherited_from"] for row in rows} == {"u00001"}
    assert len({d.unit_id for d in result.decisions}) == len(result.decisions)
    assert sum(d.keep for d in result.decisions) == 1
    assert next(d.reason for d in result.decisions if d.keep) == "budget_clause"
    assert result.provenance["budget_pruning"]["budget_met"]


@pytest.mark.parametrize(
    "text",
    [
        "Do not launch, unless authorized.",
        "If the sensor fails, shut down.",
        "The invoice is 3,000 EUR.",
        "Release version 13, revision 7.",
        "Use the command \x60echo hello; exit\x60.",
        "Status | launch ready; next window.",
        "~~~python\nlaunch(); return True\n~~~",
        "The message said «launch now; cancel later».",
    ],
)
def test_unsafe_breaks_preserve_nonempty_original_with_explicit_overrun(text):
    result = prune(text, 2)
    assert result.text == text
    assert "clause_parent" not in result.provenance["coverage"]
    assert result.provenance["coverage"]["budget_constraint"] == "no_fitting_unit"
    assert result.provenance["budget_pruning"]["budget_status"] == "exceeded"


def test_probability_floor_and_review_veto_prevent_clause_fitting():
    text = "Background note; launch Monday."
    strong = prune(text, 2, policy=PruningPolicy(min_keep_probability=0.9))
    vetoed = prune(text, 2, goal=None, provider=PricedProvider(review_windows={0}))
    for result in (strong, vetoed):
        assert result.text == text
        assert not result.provenance["budget_pruning"]["budget_met"]
    assert prune(text, 2).text == "launch Monday."


@pytest.mark.parametrize(
    "text,goal",
    [
        ("Background note; launch Monday.", None),
        ("Weather forecast; sunny Monday.", GOAL),
        ("The weather; rainy Monday.", GOAL),
        ("Question here; other details.", "Answer the question."),
        ("Launch Monday; launch Tuesday.", GOAL),
        ("Launch planned; date uncertain.", GOAL),
        ("Background note; launch date.", GOAL),
        ("Background note; 42 credits.", "Find record 42."),
        ("Launch planned, pending approval.", GOAL),
        ("In 2030, launch begins.", GOAL),
        ("Launch planned; budget €2500.", GOAL),
        ("Forecast pending; launch only.", GOAL),
        ("Launch Monday; but canceled.", GOAL),
        ("“Extra detail; launch Monday.”", GOAL),
        ("“Launch Monday. Launch Tuesday.”", GOAL),
        ("“Launch Monday. That was never confirmed.”", GOAL),
    ],
)
def test_uncertain_clauses_report_an_overrun_instead_of_guessing(text, goal):
    result = prune(text, 2, goal=goal)
    assert result.text == text and result.stats.attempts == 1
    assert result.provenance["coverage"]["budget_constraint"] == "no_fitting_unit"
    assert "clause_parent" not in result.provenance["coverage"]
    assert not result.provenance["budget_pruning"]["budget_met"]


def test_non_english_clause_requires_a_distinctive_match():
    result = prune(
        "Weitere Details; Veröffentlichung Montag.", 2, goal="Wann ist die Veröffentlichung?"
    )
    assert result.text == "Veröffentlichung Montag."


def test_weak_parent_score_cannot_justify_a_clause_cut():
    text = "Forecast pending; launch Monday."
    result = prune(text, 2, provider=PricedProvider(keep_scores={"Forecast": 0.6}))
    assert result.text == text
    assert result.provenance["coverage"]["budget_constraint"] == "no_fitting_unit"


def test_a_fitting_fragment_of_weaker_prose_cannot_replace_the_best_passage():
    text = "The launch moved to July.\n\nOld plans; launch Monday."
    provider = PricedProvider(keep_scores={"The launch": 0.98, "Old": 0.85})
    result = prune(text, 2, provider=provider)
    assert result.text.strip() == "The launch moved to July."
    assert result.provenance["coverage"]["budget_constraint"] == "no_fitting_unit"
    assert result.stats.attempts == 1


def test_indivisible_top_ranked_unit_does_not_hide_a_safe_alternative():
    text = "Key | Value | Units\n\nUnrelated note; launch Monday.\n\nDiscard; launch Friday."
    provider = PricedProvider(keep_scores={"Key": 0.99, "Unrelated": 0.9, "Discard": 0.01})
    result = prune(text, 2, provider=provider)
    assert result.text.strip() == "launch Monday."
    assert result.provenance["coverage"]["clause_parent"] == "p00002"
    assert result.decisions[-1].reason == "stage1_paragraph_removed"
    assert result.stats.attempts == 1


def test_clause_projection_after_refinement_has_identical_sync_and_async_source_maps():
    text = "Discard.\r\n\r\nWeather continues; launch on Tuesday. Noise follows."
    options = dict(goal=GOAL, max_output_tokens=3)

    def judge():
        return PricedProvider(keep_scores={"Discard": 0.01, "Weather": 0.95, "Noise": 0.01})

    async def execute():
        async with AsyncPruner(judge(), target=TARGET) as p:
            return await p.prune(text, **options)

    sync = prune(text, 3, provider=judge())
    other = asyncio.run(execute())
    assert sync.text == other.text == "launch on Tuesday."
    assert sync.decisions == other.decisions and sync.source_map == other.source_map
    assert sync.stats.attempts == other.stats.attempts == 2
    assert sync.provenance["coverage"]["stage2_windows"] == 1
