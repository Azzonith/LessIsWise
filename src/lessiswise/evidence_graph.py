"""Lexical evidence paths over article headings and sentence offsets."""

from __future__ import annotations

import re
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .models import SourceRange

if TYPE_CHECKING:
    from .evidence import Article
    from .inline_pruning import _ScoredSpan

_STOP = frozenset(
    "what which when where that this there from both with were does also same have whose "
    "these about first name most keep only facts needed answer question".split()
)
_REFERENCE = re.compile(
    r"^[\s\"'“‘(]*(?:he|she|his|her|it|its|they|their|this|that|these|those|such|"
    r"the (?:former|latter)|however|instead|respectively)\b",
    re.I,
)
_CONDITION = re.compile(
    r"\b(?:not|no|never|neither|nor|except|unless|without|provided that|only if|if)\b|n['’]t\b",
    re.I,
)


def terms(text: str) -> set[str]:
    return {
        w
        for w in re.findall(r"[^\W_]+", text.casefold())
        if (len(w) >= 4 or w.isdecimal()) and w not in _STOP
    }


def words(text: str) -> str:
    """Pad normalized names so a title can only match at word boundaries."""
    normalized = " ".join(re.findall(r"\w+", text.casefold()))
    return f" {normalized} " if normalized else ""


def reference(sentence: str) -> bool:
    return bool(_REFERENCE.search(sentence))


def condition(sentence: str) -> bool:
    return bool(_CONDITION.search(sentence))


@dataclass(frozen=True, slots=True)
class Graph:
    mentions: dict[SourceRange, set[str]]
    paths: set[SourceRange]
    roots: set[str]


def build(
    text: str, goal: str, articles: list[Article], parts: dict[str, list[_ScoredSpan]]
) -> Graph:
    """Find a strongest grounding sentence per reachable source-to-source link.

    Treat links as undirected for reachability (a biography can mention a work
    or vice versa). Rank competing mentions in their original direction. Keep
    separate roots for comparisons and preserve links if the query has no root.
    """
    titles = {a.title for a in articles if len(a.title.strip()) >= 4}
    query = words(goal)
    query_terms = terms(goal)
    roots = {title for title in titles if title in query}
    # A unique short name can also identify a disambiguated heading.
    names = {title: title for title in titles}
    aliases: dict[str, set[str]] = defaultdict(set)
    for article in articles:
        if article.title in titles and article.alias and len(article.alias.strip()) >= 4:
            aliases[article.alias].add(article.title)
    for name, matches in aliases.items():
        if len(matches) == 1 and name not in titles:
            names[name] = next(iter(matches))
            if name in query:
                roots.add(names[name])

    keep = {
        span.unit.source: span.probabilities.get("keep", 0.0)
        for group in parts.values()
        for span in group
    }
    mentions: dict[SourceRange, set[str]] = {}
    neighbors: dict[str, set[str]] = defaultdict(set)
    best: dict[tuple[str, str], tuple[float, int, int, SourceRange]] = {}
    for article in articles:
        title = article.title
        for source in article.body:
            sentence = text[source.start : source.end]
            normalized = words(sentence)
            links = {
                other for name, other in names.items() if other != title and name in normalized
            }
            if not links:
                continue
            mentions[source] = links
            for other in links:
                if not title:
                    continue
                neighbors[title].add(other)
                neighbors[other].add(title)
                shared = (query_terms - terms(title) - terms(other)) & terms(sentence)
                rank = (keep.get(source, 0.0), len(shared), -source.start, source)
                key = (title, other)
                if key not in best or rank > best[key]:
                    best[key] = rank

    reached = set(roots)
    pending = deque(roots)
    while pending:
        for adjacent in neighbors[pending.popleft()] - reached:
            reached.add(adjacent)
            pending.append(adjacent)
    paths = {v[-1] for (title, _), v in best.items() if not roots or title in reached}
    # Untitled passages cannot be connected safely by heading.
    paths.update(s for a in articles if not a.title for s in a.body if s in mentions)
    return Graph(mentions, paths, roots)
