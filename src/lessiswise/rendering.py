"""Render exact source slices and validate their provenance."""

import re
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


PASSAGE_RENDERER_VERSION = "source-passage-whitespace-v1"


def passage_removal(
    text: str, source: SourceRange, protected: tuple[SourceRange, ...]
) -> SourceRange:
    """Own whitespace left by a deleted sentence, respecting exact protections."""
    if not text[source.end :].strip():
        # A deleted tail must not strand paragraph separators. Preserve one
        # original line break, and pre-existing trailing spaces on the
        # previous retained line (which may be significant Markdown/code).
        whitespace = re.search(r"[ \t\r\n]*\Z", text[: source.start])
        assert whitespace is not None
        start = whitespace.start()
        first_break = re.search(r"\r\n|\r|\n", whitespace.group())
        if start and first_break:
            start += first_break.end()
        terminal = re.search(r"(?:\r\n|\r|\n)\Z", text)
        end = terminal.start() if terminal and not first_break else len(text)
        expanded = SourceRange(start, max(source.end, end))
        if not any(expanded.start < p.end and p.start < expanded.end for p in protected):
            return expanded
    start = max(text.rfind("\n", 0, source.start), text.rfind("\r", 0, source.start)) + 1
    newline = re.search(r"\r\n|\r|\n", text[source.end :])
    end = source.end + newline.start() if newline else len(text)
    after = source.end + newline.end() if newline else len(text)
    if not text[start : source.start].strip() and not text[source.end : end].strip():
        # Blank separators owned by a deleted standalone passage need not
        # accumulate in the output. Retained paragraphs keep their separators.
        blank = re.match(r"(?:[ \t]*(?:\r\n|\r|\n))+", text[after:])
        if blank:
            after += blank.end()
        expanded = SourceRange(0 if not text[:start].strip() else start, after)
        if not any(expanded.start < p.end and p.start < expanded.end for p in protected):
            return expanded
    else:
        # Removing a sentence also owns its following horizontal separator.
        after = source.end
        while after < len(text) and text[after] in " \t":
            after += 1
        left = source.start
        if not text[source.end : end].strip():
            while left > start and text[left - 1] in " \t":
                left -= 1
        expanded = SourceRange(left, after)
        if not any(expanded.start < p.end and p.start < expanded.end for p in protected):
            return expanded
    return source


def passage_removals(
    text: str, sources: tuple[SourceRange, ...], protected: tuple[SourceRange, ...]
) -> tuple[SourceRange, ...]:
    """Combine whole-sentence deletions on a line before assigning its padding."""
    groups: list[SourceRange] = []
    for source in merge_ranges(sources, len(text)):
        if groups:
            gap = SourceRange(groups[-1].end, source.start)
            if not text[gap.start : gap.end].strip(" \t") and not any(
                gap.start < p.end and p.start < gap.end for p in protected
            ):
                groups[-1] = SourceRange(groups[-1].start, source.end)
                continue
        groups.append(source)
    removed = list(
        merge_ranges(
            tuple(passage_removal(text, source, protected) for source in groups), len(text)
        )
    )
    # Owning blank lines may join several deleted paragraphs into one tail.
    # Re-evaluate that combined tail without consuming another kept paragraph.
    if removed and not text[removed[-1].end :].strip():
        removed[-1] = passage_removal(text, removed[-1], protected)
    return merge_ranges(tuple(removed), len(text))
