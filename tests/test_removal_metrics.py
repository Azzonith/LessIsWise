"""A broken substring is not evidence that an unwanted passage was removed."""

from benchmarks.flash_regression import remaining_target_words
from lessiswise import SourceRange
from lessiswise.rendering import render_deletions


def test_partial_target_deletion_still_counts_retained_unwanted_words():
    text = "Some irrelevant introductory wording. Useful observation."
    target = "Some irrelevant introductory wording."
    output, mapping = render_deletions(text, (SourceRange(0, 5),))
    assert target not in output
    assert remaining_target_words(text, target, mapping) == 3
    _, mapping = render_deletions(text, (SourceRange(0, len(target) + 1),))
    assert remaining_target_words(text, target, mapping) == 0
