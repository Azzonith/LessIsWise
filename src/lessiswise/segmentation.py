"""Conservative English sentence segmentation without offset normalization."""

import json
import re

from .models import SourceRange, Unit

SEGMENTER_VERSION = "english-conservative-v3"
_ABBREVIATIONS = {
    "mr",
    "mrs",
    "ms",
    "dr",
    "prof",
    "sr",
    "jr",
    "st",
    "vs",
    "etc",
    "e.g",
    "i.e",
    "approx",
    "fig",
    "no",
    "dept",
    "inc",
    "ltd",
    "u.s",
    "u.k",
}
_STRUCTURE = re.compile(
    r"(?m)^(?: {0,3}(?:#{1,6}\s|>\s?|[-+*]\s|\d+[.)]\s|[-=_*]{3,}\s*$)"
    r"| {4}\S|\t\S)|[`|]|!?\[[^\]]*\]\(|<[/!A-Za-z]"
    r"|(?m:^\s*[\w-]+:\s+\S)"
)
_INLINE = re.compile(
    r"(?<!\\)(?<!`)(?P<code>`+)(?!`).*?(?<!`)(?P=code)(?!`)"
    r'|(?<!\\)"(?:\\.|[^"\\])*"'
    r"|“[^”]*”|‘[^’]*’|«[^»]*»|‹[^›]*›|„[^“]*“|「[^」]*」|『[^』]*』"
    r"|(?<!\\)(?<!\w)'(?:\\.|[^'\\])*'(?!\w)"
    r"|(?<![\\*_~])(?P<em>\*{1,3}|_{1,3}|~~)(?![*_~])(?=\S)"
    r".*?(?<=\S)(?P=em)(?![*_~])"
)


def inline_ranges(text: str, source: SourceRange) -> tuple[SourceRange, ...]:
    """Return matched inline delimiters that should stay with their contents."""
    return tuple(
        SourceRange(match.start(), match.end())
        for match in _INLINE.finditer(text, source.start, source.end)
    )


def _trim(text: str, start: int, end: int) -> SourceRange | None:
    indented = (start == 0 or text[start - 1] in "\r\n") and bool(
        re.match(r"(?: {4,}|\t)\S", text[start:end])
    )
    if not indented:
        while start < end and text[start].isspace():
            start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return SourceRange(start, end) if start < end else None


def sentence_ranges(text: str, source: SourceRange, *, evidence: bool = False) -> list[SourceRange]:
    """Syntactic sentence candidates, without a semantic or structural keep rule."""
    spans: list[SourceRange] = []
    start = source.start
    inline = iter(inline_ranges(text, source))
    current = next(inline, None)
    for match in re.finditer(
        r'[.!?。！？؟]+["”’»›」』)]*(?=\s|$)|[。！？](?=\S)', text[source.start : source.end]
    ):
        end = source.start + match.end()
        boundary = source.start + match.start()
        while current is not None and current.end <= boundary:
            current = next(inline, None)
        if current is not None and current.start <= boundary < current.end and end < current.end:
            continue
        punctuation = text[boundary]
        before = text[start:boundary]
        word_match = re.search(r"([\w.]+)$", before)
        word = word_match.group(1).lower() if word_match else ""
        # Ambiguous abbreviations and initials stay attached to their following text.
        if punctuation == "." and (
            word in _ABBREVIATIONS
            or (evidence and word in {"ph.d", "ed.d", "d.phil", "m.sc", "b.sc", "m.phil"})
            or re.fullmatch(r"[a-z]", word)
            or re.fullmatch(r"(?:[a-z]\.)+[a-z]?", word)
        ):
            continue
        span = _trim(text, start, end)
        if span:
            spans.append(span)
        start = end
    remainder = _trim(text, start, source.end)
    if remainder:
        spans.append(remainder)
    return spans


_CLAUSE_BREAK = re.compile(r"[;:،؛,](?=\s)|[，；：]|(?<=\s)[—–-](?=\s)")
_SCOPE = re.compile(
    r"\b(?:not|never|unless|except|provided|without|only|if|until|neither|nor|"
    r"but|however|although|otherwise|instead|despite|rather than|subject to|"
    r"nicht|kein|wenn|außer|no|sin|salvo|excepto|si)\b|n['’]t\b",
    re.I,
)
_QUOTES = {'"': '"', "'": "'", "“": "”", "„": "“", "«": "»", "「": "」", "『": "』"}


def clause_ranges(text: str, source: SourceRange) -> list[SourceRange]:
    """Last-resort prose boundaries, always in original coordinates.

    Split outer quotations only between sentences. Leave scoped statements,
    nested quotations and records intact.
    """
    a, b = source.start, source.end
    quoted = b - a > 2 and _QUOTES.get(text[a]) == text[b - 1]
    if quoted:
        a, b = a + 1, b - 1
    body = text[a:b]
    if _SCOPE.search(body) or re.search(r"[\n\r|{}\[\]\x60]|^\s*(?:#|>|<|~~~)", body):
        return []
    sentences = sentence_ranges(text, SourceRange(a, b), evidence=True)
    if quoted:
        return sentences if 2 <= len(sentences) <= 32 else []
    pieces: list[SourceRange] = []
    for sentence in sentences:
        value = text[sentence.start : sentence.end]
        if re.search(r"[()]", value):
            pieces.append(sentence)
            continue
        inline = inline_ranges(text, sentence)
        start = sentence.start
        for boundary in _CLAUSE_BREAK.finditer(text, sentence.start, sentence.end):
            if any(r.start < boundary.end() < r.end for r in inline):
                continue
            # Do not sever dates, measurements or grouped numbers.
            if text[boundary.start() - 1].isdigit() and boundary.group() in ",،，:":
                continue
            left = _trim(text, start, boundary.end())
            if left and any(c.isalnum() for c in text[left.start : left.end]):
                pieces.append(left)
                start = boundary.end()
            if len(pieces) > 32:
                return []
        last = _trim(text, start, sentence.end)
        if last:
            pieces.append(last)
    return pieces if 2 <= len(pieces) <= 32 else []


def _blocks(text: str) -> list[tuple[SourceRange, bool]]:
    lines = list(re.finditer(r"[^\r\n]+(?:\r\n|\r|\n)?|(?:\r\n|\r|\n)", text))
    blocks: list[tuple[SourceRange, bool]] = []
    start: int | None = None
    fence_char: str | None = None
    fence_length = 0
    fence_start = 0
    for line in lines:
        content = line.group().rstrip("\r\n")
        fence = re.match(r" {0,3}([`~]{3,})(.*)$", content)
        if fence_char is not None:
            if (
                fence
                and set(fence[1]) == {fence_char}
                and len(fence[1]) >= fence_length
                and not fence[2].strip()
            ):
                blocks.append((SourceRange(fence_start, line.end()), True))
                fence_char = None
            continue
        if fence and len(set(fence[1])) == 1:
            if start is not None:
                span = _trim(text, start, line.start())
                if span:
                    blocks.append((SourceRange(start, line.start()), False))
                start = None
            fence_char, fence_length, fence_start = fence[1][0], len(fence[1]), line.start()
        elif not content.strip():
            if start is not None:
                span = _trim(text, start, line.start())
                if span:
                    blocks.append((SourceRange(start, line.start()), False))
                start = None
        elif start is None:
            start = line.start()
    if fence_char is not None:
        blocks.append((SourceRange(fence_start, len(text)), True))
    elif start is not None:
        span = _trim(text, start, len(text))
        if span:
            blocks.append((SourceRange(start, len(text)), False))

    return blocks


def fenced_ranges(text: str) -> tuple[SourceRange, ...]:
    return tuple(source for source, fenced in _blocks(text) if fenced)


def segment(text: str, protected: tuple[SourceRange, ...] = ()) -> tuple[Unit, ...]:
    units: list[Unit] = []
    for block_id, (source, fenced) in enumerate(_blocks(text)):
        content = text[source.start : source.end]
        is_heading = bool(re.match(r" {0,3}#{1,6}(?:\s|$)", content)) or bool(
            re.search(r"(?m)^ {0,3}(?:={3,}|-{3,})\s*$", content)
        )
        # Keep the heading itself. Its following prose can be classified with
        # the complete indexed document (including the heading) as context.
        structure = fenced or bool(_STRUCTURE.search(content)) or is_heading
        if content.lstrip().startswith(("{", "[")):
            try:
                json.loads(content)
                structure = True
            except ValueError:
                structure = True  # Ambiguous structured-looking input stays intact.
        structure |= any(mark in content for mark in ('"', "“", "”"))
        spans = [source] if structure else sentence_ranges(text, source)
        for span in spans:
            reasons = []
            if structure:
                reasons.append("structure")
            if any(span.start < item.end and item.start < span.end for item in protected):
                reasons.append("caller_protected")
            units.append(
                Unit(
                    f"s{len(units) + 1:05d}",
                    span,
                    block_id,
                    "block" if structure else "sentence",
                    tuple(reasons),
                )
            )
    return tuple(units)
