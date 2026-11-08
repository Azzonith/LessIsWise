"""Conservative English clause boundaries and source-only deletion ranges.

These rules group syntax, never decide whether any wording is expendable.
"""

import re

from .models import SourceRange, Unit
from .word_pruning import WORDS

SPAN_SEGMENTER = "english-source-clauses-v1"
REFERENCE_SEGMENTER = "english-source-references-v1"

_DEPENDENT_START = re.compile(r"(?i)^(?:if|unless|until|when|while|because|although|provided)\b")
_STRUCTURED = re.compile(r"^(?:[-+*]\s|\d+[.)]\s|#{1,6}\s|[\w -]+:\s)")


def _ranges(text: str, parent: Unit, preserve_references: bool = False) -> list[SourceRange]:
    start, end = parent.source.start, parent.source.end
    value = text[start:end]
    if (
        not parent.eligible
        or _DEPENDENT_START.match(value)
        or _STRUCTURED.match(value)
        or any(mark in value for mark in ('"', "“", "”", "`", "**", "__", "|"))
    ):
        return [parent.source]
    # Terminal punctuation belongs to the sentence, not its final clause.
    body_end = end
    while body_end > start and text[body_end - 1] in ".!?":
        body_end -= 1
    boundaries = []
    depth = 0
    for position in range(start, body_end):
        char = text[position]
        if char in "([{":
            depth += 1
        elif char in ")]}":
            depth = max(0, depth - 1)
        elif char in ",;" and not depth:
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
            # Relative, contrastive and conditional continuations stay with
            # their antecedent; the relationship cannot survive independently.
            reference_continuation = preserve_references and (
                re.match(r"(?i)^so\b", text[a:b])
                or (
                    re.match(r"(?i)^(?:and|or)\b", text[a:b])
                    and re.search(
                        r"(?i)\b(?:it|its|they|them|their|he|him|his|she|her|hers)\b", text[a:b]
                    )
                )
            )
            if pieces and (
                reference_continuation
                or re.match(
                    r"(?i)^(?:which|that|who|whom|whose|where|but|although|though|however|yet|"
                    r"whereas|except|unless|until|provided|when|if|because)\b",
                    text[a:b],
                )
            ):
                pieces[-1] = SourceRange(pieces[-1].start, b)
            else:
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
    if len(groups) == 2:
        # Repeated-subject coordination is kept as one construction.
        first = WORDS.match(text, groups[0].start)
        second = re.match(
            r"(?i)(?:and|or|but)\s+(\w+(?:['’]\w+)?)", text[groups[1].start : groups[1].end]
        )
        if first and second and first.group().casefold() == second[1].casefold():
            return [parent.source]
    return groups if len(groups) > 1 else [parent.source]


def partition_passages(
    text: str, parents: tuple[Unit, ...], *, preserve_references: bool = False
) -> tuple[Unit, ...]:
    units = []
    for parent in parents:
        spans = _ranges(text, parent, preserve_references)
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
                source = SourceRange(parent.source.start, children[last + 1].source.start)
            else:
                source = SourceRange(children[first - 1].source.end, children[last].source.end)
            result.append((source, False))
            index += 1
    return tuple(result)
