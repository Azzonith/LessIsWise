"""Syntax, independent span decisions, and exact source rendering contracts."""

from dataclasses import replace

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from test_boilerplate_scope import ScopedProvider

from lessiswise import Pruner, PruningPolicy, SourceRange
from lessiswise.passage_spans import deletion_groups, partition_passages
from lessiswise.rendering import validate_mapping
from lessiswise.staged_pruning import passage_removal, role_units
from lessiswise.word_pruning import render_deletions


def test_mixed_sentence_keeps_only_the_selected_clause_and_original_period():
    original = (
        "The system moved into another room, and frankly, "
        "the artwork looks rather pretty, although the seats are uncomfortable."
    )
    parents = role_units(original, ())
    units = partition_passages(original, parents)
    assert len(units) == 3
    removed = deletion_groups(parents, units, {unit.id for unit in units[1:]})
    output, mapping = render_deletions(original, tuple(source for source, _ in removed))
    assert output == "The system moved into another room."
    validate_mapping(original, output, mapping)


@pytest.mark.parametrize(
    ("text", "second"),
    [
        (
            "We changed the layout last month, which is unrelated to this incident.",
            "which is unrelated to this incident",
        ),
        (
            "A colleague suggested a cabling fault, but the trace does not support that.",
            "but the trace does not support that",
        ),
        (
            "If the vendor replaces the device, we can restart the tests.",
            "we can restart the tests",
        ),
        ("We checked the failed job, and we had lunch afterward.", "and we had lunch afterward"),
    ],
)
def test_qualifications_and_coordination_are_separate_candidates(text, second):
    units = partition_passages(text, role_units(text, ()))
    assert len(units) == 2
    assert text[units[1].source.start : units[1].source.end] == second


@pytest.mark.parametrize(
    "literal",
    ['"retry, then stop. Next step"', "«сбой, повтор. Дальше»", "`x, y. z`", "*first, then. next*"],
)
def test_delimiters_keep_their_contents_without_blocking_adjacent_cleanup(literal):
    kept = f"Журнал этой операции содержит запись {literal}"
    text = f"{kept}, а за окном идёт снег."
    result = clean_passages(text, ["а за окном идёт снег"])
    assert result.text == kept + "."
    validate_mapping(text, result.text, result.source_map)


def test_deleting_the_first_clause_preserves_the_markdown_prefix():
    text = "- As a short friendly aside, the internal service restarted unexpectedly."
    result = clean_passages(text, ["As a short friendly aside"])
    assert result.text == "- the internal service restarted unexpectedly."
    validate_mapping(text, result.text, result.source_map)


@pytest.mark.parametrize("protected", [False, True])
def test_protected_parent_is_not_split_or_trimmed(protected):
    text = "A meaningful observation here, an unrelated conversational aside here."
    ranges = (SourceRange(4, 14),) if protected else ()
    units = partition_passages(text, role_units(text, ranges))
    assert len(units) == (1 if protected else 2)
    if protected:
        assert not units[0].eligible


def test_removing_a_later_sentence_never_removes_its_predecessor():
    text = "Keep this concrete observation. Remove this sentence. Next topic."
    parents = role_units(text, ())
    source = passage_removal(text, parents[1].source, ())
    output, mapping = render_deletions(text, (source,))
    assert output == "Keep this concrete observation. Next topic."
    validate_mapping(text, output, mapping)


def test_removed_span_cannot_protect_neighbouring_filler():
    text = "The system moved into another room, and frankly, the artwork looks rather pretty."
    parents = role_units(text, ())
    units = partition_passages(text, parents)
    aside = text[units[1].source.start : units[1].source.end]
    provider = ScopedProvider([aside])
    provider.capabilities = replace(provider.capabilities, supports_shared_scoring=True)
    result = Pruner(
        provider,
        policy=PruningPolicy.model_driven(
            shared_scoring=True,
            remove_boilerplate=True,
        ),
    ).prune(text)
    assert result.text == "The system moved into another room."
    validate_mapping(text, result.text, result.source_map)


@pytest.mark.parametrize(
    "request_vote,information,kept", [(0.9, 0.0, True), (0.0, 0.9, True), (0.1, 0.4, False)]
)
def test_preservation_votes_apply_only_to_their_selected_span(request_vote, information, kept):
    class ExplicitVotes(ScopedProvider):
        def evaluate(self, decision_request, **kwargs):
            response = super().evaluate(decision_request, **kwargs)
            answers = dict(response.answers)
            for q in decision_request.questions:
                if q.name == "r00001.author_intent":
                    answers[q.name] = request_vote
                if q.name == "r00001.information":
                    answers[q.name] = information
            return replace(response, answers=answers)

    original = "A selected candidate span."
    provider = ExplicitVotes([original])
    provider.capabilities = replace(provider.capabilities, supports_shared_scoring=True)
    result = Pruner(
        provider,
        policy=PruningPolicy.model_driven(
            shared_scoring=True,
            remove_boilerplate=True,
        ),
    ).prune(original)
    assert result.text == (original if kept else "")


def clean_passages(text, removed, protected=()):
    provider = ScopedProvider(removed)
    provider.capabilities = replace(provider.capabilities, supports_shared_scoring=True)
    return Pruner(
        provider,
        policy=PruningPolicy.model_driven(shared_scoring=True, remove_boilerplate=True),
    ).prune(text, protected_ranges=protected)


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r"])
def test_deleting_every_sentence_in_a_paragraph_removes_its_empty_lines(newline):
    text = newline.join(["Subject: Test", "", "Drop one. Drop two.", "", "Keep the issue."])
    result = clean_passages(text, ["Drop one.", "Drop two."])
    assert result.text == newline.join(["Subject: Test", "", "Keep the issue."])
    validate_mapping(text, result.text, result.source_map)


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r"])
def test_deleting_last_sentence_in_a_paragraph_leaves_no_trailing_space(newline):
    text = f"Keep the observation. Drop this sentence. \t{newline}{newline}Keep the request."
    result = clean_passages(text, ["Drop this sentence."])
    assert result.text == f"Keep the observation.{newline}{newline}Keep the request."
    validate_mapping(text, result.text, result.source_map)


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r"])
@pytest.mark.parametrize("terminal_newline", [False, True])
def test_deleted_tail_does_not_leave_blank_lines(newline, terminal_newline):
    text = f"Keep the request.{newline}{newline}Drop one. Drop two."
    if terminal_newline:
        text += newline
    result = clean_passages(text, ["Drop one.", "Drop two."])
    assert result.text == "Keep the request." + newline
    validate_mapping(text, result.text, result.source_map)


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_deleted_opening_drops_padding_but_keeps_code_indentation(newline):
    text = f"{newline}{newline}Drop one. Drop two.{newline}{newline}    print('🙂'){newline}"
    result = clean_passages(text, ["Drop one.", "Drop two."])
    assert result.text == f"    print('🙂'){newline}"
    validate_mapping(text, result.text, result.source_map)


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_partial_paragraph_deletions_do_not_join_distinct_paragraphs(newline):
    text = f"Keep the observation. Drop one.{newline}{newline}Drop two. Keep the request."
    result = clean_passages(text, ["Drop one.", "Drop two."])
    assert result.text == f"Keep the observation.{newline}{newline}Keep the request."
    validate_mapping(text, result.text, result.source_map)


def test_caller_protected_whitespace_survives_sentence_removal():
    text = "Drop one. \tDrop two.\n\nKeep the request."
    start = text.index(" \t")
    protected = (SourceRange(start, start + 2),)
    result = clean_passages(text, ["Drop one.", "Drop two."], protected)
    assert " \t" in result.text
    validate_mapping(text, result.text, result.source_map, protected)


def test_untouched_spacing_lists_and_code_stay_exact():
    retained = "```text\n    first  \n\n    second\n```\n\n- Keep A\n- Keep B\n"
    text = "Drop one. Drop two.\n\n" + retained
    result = clean_passages(text, ["Drop one.", "Drop two."])
    assert result.text == retained
    validate_mapping(text, result.text, result.source_map)


def test_no_deletions_does_not_reformat_the_input():
    text = "\n\nKeep this.  \n\n\n    Keep this too.\n\n"
    result = clean_passages(text, [])
    assert result.text == text
    validate_mapping(text, result.text, result.source_map)


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_several_deleted_tail_paragraphs_keep_one_original_line_break(newline):
    text = newline.join(["Keep the request.", "", "Drop one.", "", "Drop two.", ""])
    result = clean_passages(text, ["Drop one.", "Drop two."])
    assert result.text == "Keep the request." + newline
    validate_mapping(text, result.text, result.source_map)


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_deleted_tail_preserves_existing_markdown_hard_break(newline):
    text = f"Keep this formatting.  {newline}{newline}Drop this sentence."
    result = clean_passages(text, ["Drop this sentence."])
    assert result.text == f"Keep this formatting.  {newline}"
    validate_mapping(text, result.text, result.source_map)


@settings(max_examples=40, deadline=None)
@given(
    st.lists(
        st.tuples(st.booleans(), st.sampled_from([" ", "\n", "\r\n", "\n\n", "\r\n\r\n"])),
        min_size=1,
        max_size=10,
    )
)
def test_whitespace_ownership_never_changes_the_kept_nonwhitespace(layout):
    sentences = [f"Item {index} stays." for index in range(len(layout))]
    text = "".join(
        sentence + separator for sentence, (_, separator) in zip(sentences, layout, strict=True)
    )
    removed = [sentence for sentence, (drop, _) in zip(sentences, layout, strict=True) if drop]
    expected = "".join(sentence for sentence in sentences if sentence not in removed)
    result = clean_passages(text, removed)
    assert "".join(result.text.split()) == "".join(expected.split())
    validate_mapping(text, result.text, result.source_map)
