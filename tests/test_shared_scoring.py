"""Shared scoring, exact edit formatting, and decision audits."""

import json

import pytest
from hypothesis import given
from hypothesis import strategies as st

from lessiswise.models import DecisionRequest, Question
from lessiswise.providers.shared import compact_edit, edit_excerpt, format_shared_questions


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


def test_compact_edit_and_excerpt_preserve_crlf():
    before, after = edit_excerpt(
        "🙂 A\r\nB x.\r\nC", compact_edit("🙂 A\r\nB x.\r\nC", "🙂 A\r\nB.\r\nC")
    )
    assert (before, after) == ("B x.\r", "B.\r")
