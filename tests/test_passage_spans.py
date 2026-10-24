"""Syntax, independent span decisions, and exact source rendering contracts."""

from dataclasses import replace

import pytest
from test_boilerplate_scope import ScopedProvider

from lesswise import Pruner, PruningPolicy, SourceRange
from lesswise.passage_spans import deletion_groups, partition_passages
from lesswise.rendering import validate_mapping
from lesswise.staged_pruning import passage_removal, role_units
from lesswise.word_pruning import render_deletions


def test_mixed_sentence_keeps_only_the_selected_clause_and_original_period():
    original = (
        "The system moved into another room, and frankly, "
        "the artwork looks rather pretty, although the seats are uncomfortable."
    )
    parents = role_units(original, ())
    units = partition_passages(original, parents)
    assert len(units) == 2
    removed = deletion_groups(parents, units, {unit.id for unit in units[1:]})
    output, mapping = render_deletions(original, tuple(source for source, _ in removed))
    assert output == "The system moved into another room."
    validate_mapping(original, output, mapping)


def test_relative_qualification_stays_with_its_antecedent():
    original = (
        "We changed some furniture last month, which is unrelated to this incident, "
        "but mention it in passing."
    )
    units = partition_passages(original, role_units(original, ()))
    assert len(units) == 1
    assert "which is unrelated" in original[units[0].source.start : units[0].source.end]


def test_contrastive_qualification_stays_with_its_claim():
    text = "A colleague suggested a cabling fault, but the trace does not support that."
    units = partition_passages(text, role_units(text, ()))
    assert len(units) == 1
    assert units[0].source == SourceRange(0, len(text))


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
