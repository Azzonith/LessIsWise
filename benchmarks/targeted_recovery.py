"""Targeted sentence recovery for the v0.4.0 benchmark only."""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import replace

from lessiswise import evidence_graph as graph
from lessiswise.evidence import MAX_RECOVERY_TRIALS, Article, Layout
from lessiswise.evidence_graph import words as _words
from lessiswise.inline_pruning import _ScoredSpan
from lessiswise.models import SourceRange


def _best_sentence(
    text: str, article: Article, layout: Layout, context_terms: set[str]
) -> tuple[int, int]:
    """Prefer unexplained query terms, then explicit bridges and answer cues."""
    query = layout.query - graph.terms(article.title)
    date = re.search(r"\b(?:when|year|born|older|earlier|later|died)\b", layout.goal, re.I)
    place = re.search(r"\b(?:where|location|city|country)\b", layout.goal, re.I)
    best = (0, 0)
    for i, source in enumerate(article.body):
        sentence = text[source.start : source.end]
        shared = query & graph.terms(sentence)
        normalized = _words(sentence)
        link = any(t in normalized for t in layout.titles)
        cue = bool(
            (date and re.search(r"\b\d{3,4}\b", sentence))
            or (place and re.search(r"\b(?:located|based|situated|born) in\b", sentence, re.I))
        )
        score = 2 * len(shared) + len(shared - context_terms) + 2 * link + cue
        if score > best[0]:
            best = (score, i)
    # A single weak match need not displace a named source's introduction.
    if best[0] <= 2 and article.title in _words(layout.goal):
        return best[0], 0
    return best


def _restore(
    text: str, span: _ScoredSpan, article: Article, index: int, query: set[str]
) -> tuple[_ScoredSpan, ...]:
    """Partition a dropped paragraph into disjoint original ranges, without reordering."""
    unit = span.unit
    end = article.body[index].end
    while index and graph.reference(text[article.body[index].start : article.body[index].end]):
        index -= 1
    parts = []

    def add(suffix: str, start: int, stop: int, keep: bool) -> None:
        part = replace(unit, id=unit.id + suffix, source=SourceRange(start, stop))
        reason = "evidence_recovery" if keep else None
        parts.append(replace(span, unit=part, removed=not keep, retained_by=reason))

    if index:
        lead = article.body[0]
        keep_lead = bool(
            (query - graph.terms(article.title)) & graph.terms(text[lead.start : lead.end])
        )
        if keep_lead:
            add("", unit.source.start, lead.end, True)
        else:
            heading = text[unit.source.start : article.body_start].rstrip()
            add("", unit.source.start, unit.source.start + len(heading), True)
        if index > int(keep_lead):
            add("_before", article.body[int(keep_lead)].start, article.body[index - 1].end, False)
        add("_fact", article.body[index].start, end, True)
    else:
        add("", unit.source.start, end, True)
    if end < unit.source.end:
        add("_tail", end, unit.source.end, False)
    return tuple(parts)


def targeted_candidates(
    text: str,
    spans: tuple[_ScoredSpan, ...],
    layout: Layout,
    retained_text: str,
    present: set[str],
) -> Iterator[tuple[int, tuple[_ScoredSpan, ...]]]:
    articles = layout.articles
    goal_words = _words(layout.goal)
    context = _words(retained_text)
    context_terms = graph.terms(retained_text)
    candidates = []
    for i, span in enumerate(spans):
        article = articles.get(span.unit.id)
        if not span.removed or not article or not article.title or span.source_id in present:
            continue
        title = article.title
        score = span.probabilities["keep"]
        # Exact title mentions are strongest. Also handle disambiguated titles
        # and reciprocal links, without treating a common word as a link.
        source = span.unit.source
        short = article.alias
        direct = title in goal_words
        alias = short != title and len(short.strip()) >= 4 and short in goal_words
        linked = len(title.strip()) >= 4 and title in context
        body = _words(text[article.body_start : source.end])
        reverse = any(t in body for t in layout.titles)
        # A name already visible in retained text is weak evidence for adding
        # a whole new article. Require some independent paragraph support.
        relevance, index = _best_sentence(text, article, layout, context_terms)
        alias_link = len(short.strip()) >= 4 and short in context
        if direct and (not linked or score >= 0.1 or reverse or relevance >= 6):
            priority = 0
        elif (alias and score >= 0.1) or (linked and reverse and score >= 0.1):
            priority = 1
        elif (linked or (alias_link and relevance >= 4)) and score >= 0.25:
            priority = 2
        elif reverse and score >= 0.25 and relevance >= 6:
            priority = 3
        else:
            continue
        candidates.append((priority, -relevance, -score, i, index))
    for _, _, _, i, index in sorted(candidates)[:MAX_RECOVERY_TRIALS]:
        span = spans[i]
        yield i, _restore(text, span, articles[span.unit.id], index, layout.query)
