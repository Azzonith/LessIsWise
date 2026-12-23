"""Relevance-first budget selection. Only the rendered extract determines whether a plan fits."""

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from .accounting import TokenCounter, count_tokens

_REFILL_TRIALS = 64


def terms(text: str) -> set[str]:
    return {w for w in re.findall(r"\w+", text.casefold()) if len(w) >= 3 or w.isdecimal()}


def normalized(text: str) -> str:
    return " ".join(text.casefold().split())


@dataclass(frozen=True, slots=True)
class Candidate:
    """One unit or a linked pair that must travel together."""

    ids: tuple[str, ...]
    text: str
    score: float
    source: str | None
    prefers: str | None = None
    # Restored context may only travel with the passage that justified it.
    context_for: str | None = None


@dataclass(frozen=True, slots=True)
class Fit:
    dropped: set[str]
    tokens: int
    fixed_tokens: int
    rescue: str | None = None


def _ranked(items: Sequence[Candidate], fixed: Sequence[Candidate], goal: str) -> list[Candidate]:
    """Rank distinct passages by confidence. Break ties deterministically."""
    seen = {normalized(item.text) for item in fixed}
    sources = {item.source for item in fixed if item.source}
    query = terms(goal)
    for item in fixed:
        query.difference_update(terms(item.text))

    preferred = {item.prefers for item in (*fixed, *items) if item.prefers}

    def priority(item: Candidate) -> tuple[float, int, int]:
        matches = len(query & terms(item.text)) if query else 0
        # At equal relevance, prefer a dependent, then its context.
        link = 2 if item.prefers else int(item.ids[0] in preferred)
        return -item.score, -matches, -link

    # Find the best representative of each source before breaking score ties.
    ranked: list[tuple[bool, float, bool, Candidate]] = []
    for item in sorted(items, key=priority):
        key = normalized(item.text)
        duplicate = key in seen
        repeated_source = bool(item.source and item.source in sources)
        ranked.append((duplicate, -item.score, repeated_source, item))
        seen.add(key)
        if item.source and not duplicate:
            sources.add(item.source)
    ranked.sort(key=lambda row: row[:3])
    return [row[3] for row in ranked]


def fit(
    items: Sequence[Candidate],
    fixed: Sequence[Candidate],
    cap: int,
    goal: str,
    counter: TokenCounter,
    recount: Callable[[set[str]], int],
) -> Fit:
    """Keep the highest-scored prefix, then fill gaps without displacing it."""
    initial = recount(set())
    if initial <= cap or not items:
        return Fit(set(), initial, initial if not items else 0)
    all_ids = {key for item in items for key in item.ids}
    minimum = recount(all_ids)
    if minimum >= cap and fixed:
        return Fit(all_ids, minimum, minimum)

    ranked = _ranked([item for item in items if not item.context_for], fixed, goal)
    # Exact renders include whitespace, protected material and tokenizer joins.
    # A binary search keeps full-document counts logarithmic before refill.
    lo, hi = 0, len(ranked) + 1
    dropped, tokens = all_ids, minimum
    while hi - lo > 1:
        mid = (lo + hi) // 2
        trial = all_ids.difference(key for item in ranked[:mid] for key in item.ids)
        size = recount(trial)
        if size <= cap:
            lo, dropped, tokens = mid, trial, size
        else:
            hi = mid

    # Skip oversized gaps. For very long tails, prioritize plausible fits
    # within the trial limit, but always recount before accepting one.
    omitted = ranked[lo:]
    if len(omitted) > _REFILL_TRIALS and tokens < cap:
        omitted.sort(key=lambda item: count_tokens(counter, item.text) > cap - tokens)
    # Give restored neighbours spare space only if their dependents survived.
    context = [item for item in items if item.context_for]
    for item in (omitted + context)[:_REFILL_TRIALS]:
        if tokens >= cap:
            break
        if item.context_for and item.context_for in dropped:
            continue
        trial = dropped.difference(item.ids)
        size = recount(trial)
        if size <= cap:
            dropped, tokens = trial, size

    if dropped == all_ids and not fixed:
        # Never meet a cap by deleting the entire useful selection.
        best = ranked[0]
        dropped = all_ids.difference(best.ids)
        return Fit(dropped, recount(dropped), minimum, best.ids[0])
    return Fit(dropped, tokens, minimum)
