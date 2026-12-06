"""Shared scoring, exact edit formatting, and decision audits."""

import asyncio
import json
from dataclasses import replace

import pytest
from hypothesis import given
from hypothesis import strategies as st
from test_boilerplate_scope import ScopedProvider

from lessiswise import AsyncPruner, ConfigurationError, Pruner, PruningPolicy, SourceRange
from lessiswise.models import DecisionRequest, Question
from lessiswise.providers.flash import FlashScoringProvider
from lessiswise.providers.shared import compact_edit, edit_excerpt, format_shared_questions
from lessiswise.rendering import validate_mapping


@given(st.text(max_size=100), st.text(max_size=100))
def test_compact_hunk_matches_source_boundaries_and_reconstructs_unicode(original, edited):
    hunk = compact_edit(original, edited)
    start, end = hunk["start"], hunk["end"]
    assert original[:start] + hunk["replacement"] + original[end:] == edited
    assert hunk["deleted"] == original[start:end]
    # Longest common prefix takes precedence over a repeated common suffix.
    expected_start = 0
    while expected_start < min(len(original), len(edited)):
        if original[expected_start] != edited[expected_start]:
            break
        expected_start += 1
    assert start == expected_start
    tail = 0
    while tail < min(len(original), len(edited)) - start:
        if original[-1 - tail] != edited[-1 - tail]:
            break
        tail += 1
    assert end == len(original) - tail


def request():
    state = {
        "original": "🙂 Case stays.\r\nGeneric notice.",
        "edits": [
            {
                "id": "r1",
                "after": "🙂 Case stays.\r\n",
                "selected": "Generic notice.",
                "assessment": "passage_role_edit",
            },
            {
                "id": "r2",
                "after": "Generic notice.",
                "selected": "🙂 Case stays.",
                "assessment": "passage_role_edit",
            },
        ],
    }
    options = ("case", "preamble", "ancillary", "review")
    qs = tuple(
        Question(f"r1.role{i}", "r1", "filler", "Classify the passage.", options, i)
        for i in range(4)
    ) + (Question("r2.safe", "r2", "filler", "Does deletion lose facts?"),)
    return DecisionRequest(json.dumps(state), qs)


def test_shared_wire_copies_source_once_and_deduplicates_categorical_readouts():
    wire, readouts = format_shared_questions(request(), max_questions=256)
    assert [slot for _, slot, _ in readouts] == [0, 0, 0, 0, 1]
    assert wire["context"].count("🙂 Case stays.") == 1
    assert len(wire["questions"]) == 2
    assert wire["questions"][0]["options"] == ["case", "preamble", "ancillary", "review"]
    assert "Generic notice." in wire["questions"][0]["instructions"]
    assert "Classify the passage." in wire["questions"][0]["instructions"]
    assert "after" not in wire["context"]


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("🙂 A\r\nB\r\n", "🙂 B\r\n"),
        ("one two one", "one one"),
        ("a,b", "a b"),
        ("same", "same"),
        ("all", ""),
        ("é🙂", "é"),
    ],
)
def test_compact_edit_exactly_represents_unicode_deletions_and_separator_changes(before, after):
    edit = compact_edit(before, after)
    assert before[: edit["start"]] + edit["replacement"] + before[edit["end"] :] == after
    assert before[edit["start"] : edit["end"]] == edit["deleted"]


def test_word_slots_show_exact_local_edits_and_share_the_role_distribution():
    provider = ScopedProvider()
    plan = Pruner(provider, policy=PruningPolicy.word_pruning()).plan(
        "🙂 Keep it, optional?\r\nNext."
    )
    request = plan.requests[0]
    wire, _ = format_shared_questions(request, max_questions=256)
    assert "Independent proposed edits" not in wire["context"]
    assert all(
        "Before:" in q["instructions"] and "After:" in q["instructions"] for q in wire["questions"]
    )
    assert all(len(q["options"]) == 3 for q in wire["questions"])
    assert len(wire["questions"]) * 3 == len(request.questions)
    assert 'Keep it?\\r"' in " ".join(q["instructions"] for q in wire["questions"])
    before, after = edit_excerpt(
        "🙂 A\r\nB x.\r\nC", compact_edit("🙂 A\r\nB x.\r\nC", "🙂 A\r\nB.\r\nC")
    )
    assert (before, after) == ("B x.\r", "B.\r")


def test_joint_policy_has_one_passage_stage_with_both_cleanup_options():
    provider = ScopedProvider(["A notice.", "Email: reporter@example.test"])
    provider.capabilities = replace(
        provider.capabilities, max_questions=256, supports_shared_scoring=True
    )
    text = "🙂 Case stays.\r\nA notice.\r\nEmail: reporter@example.test"
    policy = PruningPolicy.model_driven(
        shared_scoring=True, remove_boilerplate=True, remove_contact_details=True
    )
    result = Pruner(provider, policy=policy).prune(text)
    assert result.text == "🙂 Case stays.\r\n"
    audit = result.provenance["word_pruning"]
    assert len(audit["role_stages"]) == 1 and audit["role_stages"][0]["name"] == "joint"
    assert audit["role_names"] == ("keep", "remove", "redundant_contact")
    assert audit["removal_rule"] == "span_action_and_author_intent"
    assert len(provider.calls) == 3  # Roles, guards for possible removals, final material check.
    assert audit["role_stages"][0]["guarded_passages"] == 2
    validate_mapping(text, result.text, result.source_map)


def test_shared_engine_async_path_keeps_the_same_single_policy_stage():
    async def exercise():
        provider = ScopedProvider(["A notice."])
        provider.capabilities = replace(provider.capabilities, supports_shared_scoring=True)
        async with AsyncPruner(
            provider,
            policy=PruningPolicy.model_driven(
                shared_scoring=True,
                remove_boilerplate=True,
                remove_contact_details=True,
            ),
        ) as pruner:
            return await pruner.prune("Keep case.\nA notice.")

    result = asyncio.run(exercise())
    assert result.text == "Keep case.\n"
    assert len(result.provenance["word_pruning"]["role_stages"]) == 1


@pytest.mark.parametrize(
    "boilerplate,contacts", [(False, False), (True, False), (False, True), (True, True)]
)
def test_shared_categories_map_to_only_the_enabled_cleanup_actions(boilerplate, contacts):
    notice, contact = "A reusable notice.", "Email: sender@example.test"
    text = "Incident E-19 stays.\n" + notice + "\n" + contact
    provider = ScopedProvider([notice], contacts=[contact])
    provider.capabilities = replace(provider.capabilities, supports_shared_scoring=True)
    result = Pruner(
        provider,
        policy=PruningPolicy.model_driven(
            shared_scoring=True,
            remove_boilerplate=boilerplate,
            remove_contact_details=contacts,
        ),
    ).prune(text)
    assert (notice not in result.text) is boilerplate
    assert (contact not in result.text) is contacts
    assert "Incident E-19 stays." in result.text
    assert len(result.provenance["word_pruning"]["role_stages"]) == 1
    validate_mapping(text, result.text, result.source_map)


def test_document_review_guard_overrides_bad_passage_labels_in_the_same_batch():
    class ReviewedSource(ScopedProvider):
        def evaluate(self, request, **kwargs):
            response = super().evaluate(request, **kwargs)
            if "document_review.context_required" in response.answers:
                return replace(
                    response,
                    answers=dict(response.answers)
                    | {
                        "document_review.context_required": 0.9,
                    },
                )
            return response

    text = "A supplied notice."
    provider = ReviewedSource([text])  # Deliberately mislabel the supplied material as removable.
    provider.capabilities = replace(provider.capabilities, supports_shared_scoring=True)
    result = Pruner(
        provider,
        policy=PruningPolicy.word_pruning(
            shared_scoring=True, remove_boilerplate=True, remove_contact_details=True
        ),
    ).prune(text)
    assert result.text == text and len(provider.calls) == 1
    audit = result.provenance["word_pruning"]
    assert audit["review_task_check"]["protected_document"]
    assert not audit["scope_removals"] and not audit["approved_edits"]
    assert audit["stages"]["words"]["candidate_count"] == 0
    assert audit["role_passages"][0]["removal_probability"] > 0.7
    assert audit["role_passages"][0]["preservation_checks"] == "not_scored"
    assert not audit["role_passages"][0]["removed"]


def test_joint_policy_requires_shared_backend_offline_and_respects_exact_protections():
    provider = ScopedProvider(["A notice."])
    policy = PruningPolicy.word_pruning(shared_scoring=True, remove_boilerplate=True)
    with pytest.raises(ConfigurationError, match="shared edit scoring"):
        Pruner(provider, policy=policy).plan("A notice.")
    assert not provider.calls
    provider.capabilities = replace(provider.capabilities, supports_shared_scoring=True)
    text = "A notice."
    result = Pruner(provider, policy=policy).prune(
        text, protected_ranges=(SourceRange(0, len(text)),)
    )
    assert result.text == text


@pytest.mark.parametrize("thorough,requests", [(False, 1), (True, 2)])
def test_web_reports_evaluations_without_fake_generated_tokens(thorough, requests):
    from lessiswise.web import WebApplication

    batches = []

    class FakeFlash:
        last_profile = {"decode_calls": 2}

        def score_joint(self, context, questions):
            batches.append(questions)
            assert len(questions) == 2
            vectors = (
                [[0.01, 0.98, 0.01], [0.99, 0.01]]
                if len(batches) == 1
                else [[0.99, 0.01], [0.01, 0.01, 0.98]]
            )
            return vectors, 123

    class FlashProvider(FlashScoringProvider):
        name = "flash-test"
        model = "flash-test"

    app = WebApplication(lambda: FlashProvider(FakeFlash()))
    result = app.clean(
        "A routine notice.",
        mode="sentences",
        thorough=thorough,
        remove_boilerplate=True,
        remove_contact_details=True,
    )
    assert result["shared_scoring"] and result["text"] == ""
    assert len(batches) == requests
    assert result["work"]["model_evaluations"] == 2 * requests
    assert result["work"]["decision_slots"] == 2 * requests
    assert result["work"]["model_prompts"] == 0
    assert len(result["word_pruning"]["role_stages"]) == 1
