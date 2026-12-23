"""Independent paired check after freezing the revised v0.6.0 planner."""

import json
from collections import Counter
from dataclasses import replace
from itertools import chain, islice
from pathlib import Path

from . import cases as cx
from . import fresh, transfer
from .sources import DIRECTORY, SOURCES, canonical, digest, prepare

ROOT = DIRECTORY.parent / "unified-v060-holdout"
LOCK = json.loads(Path(__file__).with_name("holdout.json").read_bytes())
N = 160
EXPECTED = "66fcc2649c53b61cb9a3edf71e8857720961a48b4537b887fc5609f89ee65ee9"


def meeting_cases(prior):
    """Keep contiguous excerpts, with no long turn repeated across studies."""

    def turns(case):
        return {fresh.fingerprint(t) for t in case.text.split("\n\n") if len(t) >= 30}

    used = set().union(*(turns(c) for c in prior if c.domain == "meetings"))
    for prefix, directory in (("", DIRECTORY), ("val-", transfer.ROOT), ("train-", fresh.FRESH)):
        for case in cx.meetings(directory / "raw", all_queries=True, max_evidence=6000):
            current = turns(case)
            if current and current.isdisjoint(used):
                used.update(current)
                yield replace(case, key=prefix + case.key)


def suite():
    original = prepare(DIRECTORY)
    prior = cx.suite(original) + fresh.suite() + transfer.suite()
    root = prepare(ROOT, LOCK)
    seen = {fresh.fingerprint(c.text) for c in prior}
    ids = {(c.domain, c.key) for c in prior}
    questions = {c.key for c in prior if c.question}
    prompts = {fresh.fingerprint(c.question) for c in prior if c.question}
    reports = {c.key.split(".pdf")[0] for c in prior if c.domain == "tables"}
    pages = sorted(LOCK, key=lambda x: int("".join(filter(str.isdigit, x)) or 0))

    # Unused rows in the original XQuAD pages are still eligible. Retain the
    # exact language balance and exclude QA IDs across all three workloads.
    languages = {
        key: directory / "raw" / key
        for directory, lock in (
            (DIRECTORY, SOURCES),
            (fresh.FRESH, fresh.LOCK),
            (transfer.ROOT, transfer.LOCK),
        )
        for key in lock
        if key.startswith(("de", "es"))
    }

    def rows(name):
        if name == "manuals":
            return json.loads((original / name).read_bytes())
        if name in ("multihop", "web"):
            return [r for key in pages if key.startswith(name) for r in rows(key)]
        data = json.loads(languages.get(name, root / name).read_bytes())
        if name.startswith(("de", "es", "single")):
            return [
                r
                for r in data
                if r["id"] not in questions and fresh.fingerprint(r["context"]) not in seen
            ]
        return data

    def previous_rows(name):
        return json.loads((transfer.ROOT / "raw" / name).read_bytes())

    def logs():
        fields = ("Date", "Time", "Level", "Component", "Content")
        for filename, family in (("logs", "hadoop"), ("zk", "zookeeper")):
            for c in islice(cx.logs(root, 15, fields=fields, filename=filename), N // 2):
                yield replace(c, key=family + "-" + c.key)

    german = {r["context"] for page in languages if page.startswith("de") for r in rows(page)}
    streams = (
        cx.question_cases(
            rows, pages=pages, translations=tuple(languages), per_page=100, translation_limit=100
        ),
        cx.support(rows, [int(k[8:]) for k in pages if k.startswith("supportq")]),
        cx.support(previous_rows, range(0, 312, 24)),
        cx.emails(rows, pages),
        meeting_cases(prior),
        logs(),
        cx.agents(rows, pages),
        cx.agents(previous_rows, transfer.LOCK),
        cx.documents(rows, max_manual=7000),
    )
    groups = {d: [] for d in cx.DOMAINS}
    translations = Counter()
    for c in chain.from_iterable(streams):
        group = groups[c.domain]
        key = fresh.fingerprint(c.text)
        if len(group) >= N or (c.domain, c.key) in ids or key in seen:
            continue
        if c.question:
            prompt = fresh.fingerprint(c.question)
            if c.key in questions or prompt in prompts:
                continue
            if c.domain == "multilingual":
                lang = "de" if c.text in german else "es"
                if translations[lang] >= N // 2:
                    continue
                translations[lang] += 1
            questions.add(c.key)
            prompts.add(prompt)
        if c.domain == "tables":
            page = c.key.split(".pdf")[0]
            if page in reports:
                continue
            reports.add(page)
        group.append(c)
        ids.add((c.domain, c.key))
        seen.add(key)
    if any(len(g) != N for g in groups.values()):
        raise ValueError(({d: len(g) for d, g in groups.items()}, translations))
    selected = list(chain.from_iterable(zip(*groups.values(), strict=True)))
    actual = digest(canonical([c.fingerprint for c in selected]))
    if actual != EXPECTED:
        raise ValueError(f"Holdout inputs differ from frozen study: {actual}")
    return selected
