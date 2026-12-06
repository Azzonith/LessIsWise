"""Punctuation-based clause candidates and source-only deletion ranges."""

import re

from .models import SourceRange, Unit
from .segmentation import inline_ranges

# Internal punctuation keeps identifiers, contractions, decimals, and paths atomic.
WORDS = re.compile(r"\w+(?:[.'’:/@\\-]\w+)*", re.UNICODE)

SPAN_SEGMENTER = "delimited-source-clauses-v2"
_PREFIX = re.compile(r"[ \t]*(?:>[ \t]*)*(?:(?:[-+*]|\d+[.)]|#{1,6})[ \t]+)?")
_BRACKETS = dict(zip("([{（［｛【", ")]}）］｝】", strict=True))


def _ranges(text: str, parent: Unit) -> list[SourceRange]:
    if not parent.eligible:
        return [parent.source]
    start, end = parent.source.start, parent.source.end
    prefix = _PREFIX.match(text, start, end)
    if prefix is not None:
        start = prefix.end()
    if text[start : start + 1] == "|" and text[end - 1] == "|":
        return [parent.source]
    # Terminal punctuation belongs to the sentence, not its final clause.
    body_end = end
    while body_end > start and text[body_end - 1] in ".!?。！？؟":
        body_end -= 1
    boundaries = []
    brackets: list[str] = []
    inline = iter(inline_ranges(text, parent.source))
    current = next(inline, None)
    for position in range(start, body_end):
        while current is not None and current.end <= position:
            current = next(inline, None)
        if current is not None and current.start <= position < current.end:
            continue
        char = text[position]
        if char in _BRACKETS:
            brackets.append(_BRACKETS[char])
        elif brackets and char == brackets[-1]:
            brackets.pop()
        elif char in ",;，；、،؛" and not brackets:
            if not (
                text[position - 1 : position].isdigit()
                and text[position + 1 : position + 2].isdigit()
            ):
                boundaries.append(position)
    if not boundaries:
        return [parent.source]
    pieces: list[SourceRange] = []
    left = start
    for right in (*boundaries, body_end):
        a, b = left, right
        while a < b and text[a].isspace():
            a += 1
        while b > a and text[b - 1].isspace():
            b -= 1
        if a < b:
            pieces.append(SourceRange(a, b))
        left = right + 1
    # Short introductions/appositives remain attached to their neighbouring
    # clause. This avoids scoring a bare name or discourse prefix in isolation.
    groups: list[SourceRange] = []
    pending = None
    for piece in pieces:
        selected = text[piece.start : piece.end]
        current = SourceRange(pending.start, piece.end) if pending else piece
        if len(WORDS.findall(selected)) < 4:
            pending = current
        else:
            groups.append(current)
            pending = None
    if pending:
        if groups:
            groups[-1] = SourceRange(groups[-1].start, pending.end)
        else:
            groups.append(pending)
    return groups if len(groups) > 1 else [parent.source]


def partition_passages(text: str, parents: tuple[Unit, ...]) -> tuple[Unit, ...]:
    units = []
    for parent in parents:
        spans = _ranges(text, parent)
        if len(spans) == 1:
            units.append(parent)
        else:
            units.extend(
                Unit(f"{parent.id}c{index:03d}", source, parent.block, "clause")
                for index, source in enumerate(spans, 1)
            )
    return tuple(units)


def deletion_groups(
    parents: tuple[Unit, ...], units: tuple[Unit, ...], dropped: set[str]
) -> tuple[tuple[SourceRange, bool], ...]:
    """Return ranges and whether a range removes its complete parent sentence."""
    result = []
    for parent in parents:
        children = [unit for unit in units if unit.block == parent.block]
        if not children or not any(unit.id in dropped for unit in children):
            continue
        if all(unit.id in dropped for unit in children):
            result.append((parent.source, True))
            continue
        index = 0
        while index < len(children):
            if children[index].id not in dropped:
                index += 1
                continue
            first = index
            while index + 1 < len(children) and children[index + 1].id in dropped:
                index += 1
            last = index
            if first == 0:
                source = SourceRange(children[0].source.start, children[last + 1].source.start)
            else:
                source = SourceRange(children[first - 1].source.end, children[last].source.end)
            result.append((source, False))
            index += 1
    return tuple(result)
