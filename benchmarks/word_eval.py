"""Metrics for labeled word-removal targets in the regression suite."""

from lessiswise.word_pruning import WORDS


def remaining_target_words(text: str, phrase: str, source_map) -> int:
    """Score source-word coverage, not whether one deletion broke a substring."""
    if text.count(phrase) != 1:
        raise ValueError("Removal target must identify one source occurrence")
    start = text.index(phrase)
    return sum(
        any(
            entry.source is not None
            and start + word.start() < entry.source.end
            and entry.source.start < start + word.end()
            for entry in source_map
        )
        for word in WORDS.finditer(phrase)
    )
