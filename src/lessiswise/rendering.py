"""Render exact source slices and validate their provenance."""

from typing import Any

from .errors import InvariantError
from .models import SourceMapEntry, SourceRange, SpanDecision, merge_ranges

type PassageOutcome = tuple[
    tuple[SpanDecision, ...],
    tuple[str, tuple[SourceMapEntry, ...]],
    dict[str, Any],
]


def identity_map(text: str) -> tuple[SourceMapEntry, ...]:
    return (SourceMapEntry(SourceRange(0, len(text)), SourceRange(0, len(text))),) if text else ()


def render(
    original: str,
    retained: tuple[SourceRange, ...],
    protected: tuple[SourceRange, ...] = (),
) -> tuple[str, tuple[SourceMapEntry, ...]]:
    ranges = list(merge_ranges(retained + protected, len(original)))
    if not ranges:
        return "", ()
    if original[: ranges[0].start].isspace():
        ranges[0] = SourceRange(0, ranges[0].end)
    if original[ranges[-1].end :].isspace():
        ranges[-1] = SourceRange(ranges[-1].start, len(original))
    pieces: list[str] = []
    mapping: list[SourceMapEntry] = []
    position = 0

    def append(value: str, source: SourceRange | None) -> None:
        nonlocal position
        if value:
            mapping.append(SourceMapEntry(SourceRange(position, position + len(value)), source))
            position += len(value)
            pieces.append(value)

    previous: SourceRange | None = None
    for item in ranges:
        if previous is not None and item.start > previous.end:
            gap = original[previous.end : item.start]
            if gap.isspace():
                append(gap, SourceRange(previous.end, item.start))
            elif not original[previous.end - 1].isspace() and not original[item.start].isspace():
                append("\n\n" if "\n" in gap or "\r" in gap else "\n", None)
        append(original[item.start : item.end], item)
        previous = item
    output = "".join(pieces)
    validate_mapping(original, output, tuple(mapping), protected)
    return output, tuple(mapping)


def validate_mapping(
    original: str,
    output: str,
    mapping: tuple[SourceMapEntry, ...],
    protected: tuple[SourceRange, ...] = (),
) -> None:
    position = 0
    previous_source_end = 0
    copied: list[SourceRange] = []
    for item in mapping:
        if item.output.start != position or item.output.end > len(output):
            raise InvariantError("Source map does not cover output contiguously.")
        value = output[item.output.start : item.output.end]
        if item.source is None:
            if not value.isspace():
                raise InvariantError("Generated content must be whitespace.")
        else:
            if item.source.start < previous_source_end or item.source.end > len(original):
                raise InvariantError("Source ranges overlap, are unordered, or exceed input.")
            if original[item.source.start : item.source.end] != value:
                raise InvariantError("Output differs from its source.")
            copied.append(item.source)
            previous_source_end = item.source.end
        position = item.output.end
    if position != len(output):
        raise InvariantError("Source map does not cover all output.")
    merged = merge_ranges(tuple(copied), len(original))
    for protected_item in protected:
        if not any(
            copy.start <= protected_item.start and copy.end >= protected_item.end for copy in merged
        ):
            raise InvariantError("A protected range was removed.")
    if len(output) > len(original):
        raise InvariantError("Output contains more characters than input.")


def render_deletions(
    original: str,
    deletions: tuple[SourceRange, ...],
    protected: tuple[SourceRange, ...] = (),
) -> tuple[str, tuple[SourceMapEntry, ...]]:
    removed = merge_ranges(deletions, len(original))
    if not removed:
        return original, identity_map(original)
    copied = []
    start = 0
    for item in removed:
        if start < item.start:
            copied.append(SourceRange(start, item.start))
        start = item.end
    if start < len(original):
        copied.append(SourceRange(start, len(original)))
    parts: list[str] = []
    mapping: list[SourceMapEntry] = []
    offset = 0
    for item in copied:
        value = original[item.start : item.end]
        if parts and parts[-1][-1].isalnum() and value[0].isalnum():
            parts.append(" ")
            mapping.append(SourceMapEntry(SourceRange(offset, offset + 1), None))
            offset += 1
        parts.append(value)
        mapping.append(SourceMapEntry(SourceRange(offset, offset + len(value)), item))
        offset += len(value)
    output = "".join(parts)
    if output and not output.strip() and not protected:
        return "", ()
    validate_mapping(original, output, tuple(mapping), protected)
    return output, tuple(mapping)
