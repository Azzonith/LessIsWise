"""Mechanical controls for the isolated keep-probability benchmark, not model quality."""

import json
from dataclasses import replace

import pytest
from test_boilerplate_scope import ScopedProvider

from benchmarks.keep_probability import prune_binary
from lessiswise import PruningPolicy, SourceRange
from lessiswise.rendering import validate_mapping


class KeepProvider(ScopedProvider):
    def __init__(self, *args, keep_probability=0.01, reject_final=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.keep_probability = keep_probability
        self.reject_final = reject_final

    def evaluate(self, request, **kwargs):
        result = super().evaluate(request, **kwargs)
        answers = dict(result.answers)
        entries = {e["id"]: e for e in json.loads(request.state)["edits"]}
        for q in request.questions:
            if q.name.endswith(".keep_probability"):
                selected = entries[q.unit_id]["selected"].strip()
                answers[q.name] = self.keep_probability if selected in self.boilerplate else 0.99
            if q.unit_id == "material_check" and self.reject_final:
                answers[q.name] = 0.98 if q.option_index == 2 else 0.01
        return replace(result, answers=answers)


def policy():
    return PruningPolicy.model_driven(shared_scoring=True, remove_boilerplate=True)


def test_binary_trial_uses_source_rendering_and_honors_exact_protections():
    text = "🙂 Keep this case.\r\nGeneric notice.\r\nID: AB-42"
    protected = (SourceRange(text.index("AB-42"), len(text)),)
    provider = KeepProvider(["Generic notice.", "ID: AB-42"])
    result = prune_binary(text, provider, policy(), protected_ranges=protected)
    assert result.text == "🙂 Keep this case.\r\nID: AB-42"
    validate_mapping(text, result.text, result.source_map, protected)


def test_binary_trial_keeps_supplied_wording_when_document_review_is_detected():
    text = "Generic notice."
    result = prune_binary(text, KeepProvider([text], meta_review=True), policy())
    assert result.text == text and result.requests == 1


def test_binary_trial_final_material_check_can_restore_the_complete_input():
    text = "Keep this case.\nGeneric notice."
    result = prune_binary(text, KeepProvider(["Generic notice."], reject_final=True), policy())
    assert result.text == text and result.final_review_passed is False
    validate_mapping(text, result.text, result.source_map)


@pytest.mark.parametrize("score,removed", [(0.3, False), (0.29, True)])
def test_binary_trial_applies_a_strict_keep_cutoff(score, removed):
    text = "Generic notice."
    result = prune_binary(text, KeepProvider([text], keep_probability=score), policy())
    assert result.text == ("" if removed else text)
