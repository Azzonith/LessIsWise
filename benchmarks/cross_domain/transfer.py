"""Frozen transfer set for the v0.6.0 comparison, excluding both earlier studies."""

import json
from collections import Counter
from dataclasses import replace
from itertools import chain
from pathlib import Path

from . import cases as cx
from . import fresh
from .sources import DIRECTORY, canonical, digest, prepare

ROOT = DIRECTORY.parent / "unified-v060"
LOCK = json.loads(Path(__file__).with_name("transfer.json").read_bytes())
N = 128
EXPECTED = "5560d8bf0429d089ed75970938f66243e56593a863b00c0351574ba3c76fd111"


def meeting_cases(root, old, prior):
    # Try the first eligible query per meeting before additional requests.
    # Do not reuse normalized turns of at least 30 characters.
    used = {
        fresh.fingerprint(turn)
        for c in prior
        if c.domain == "meetings"
        for turn in c.text.split("\n\n")
        if len(turn) >= 30
    }
    for repeat in (False, True):
        for split, src in (("val", root), ("train", old)):
            for c in cx.meetings(src, all_queries=repeat):
                turns = {fresh.fingerprint(t) for t in c.text.split("\n\n") if len(t) >= 30}
                if not turns or turns & used:
                    continue
                used.update(turns)
                yield replace(c, key=split + "-" + c.key)


def suite():
    original = prepare(DIRECTORY)
    prior = cx.suite(original) + fresh.suite()
    root = prepare(ROOT, LOCK)
    pages = sorted(LOCK, key=lambda x: int("".join(filter(str.isdigit, x)) or 0))

    def rows(name):
        if name in ("manuals", "tables"):
            return json.loads((original / name).read_bytes())
        if name in ("multihop", "web"):
            return [r for key in pages if key.startswith(name) for r in rows(key)]
        data = json.loads((root / name).read_bytes())
        if name.startswith(("de", "es", "single")):
            return [r for r in data if r["id"] not in previous_questions]
        return data

    previous_questions = {c.key for c in prior if c.question}
    languages = (
        "de100",
        "de600",
        "de700",
        "de900",
        "de1000",
        "es0",
        "es200",
        "es300",
        "es400",
        "es500",
        "es800",
    )
    german = {r["id"] for page in languages if page.startswith("de") for r in rows(page)}
    streams = (
        cx.question_cases(
            rows, pages=pages, translations=languages, per_page=20, translation_limit=30
        ),
        cx.support(rows, range(0, 312, 24)),
        cx.emails(rows, pages),
        meeting_cases(root, fresh.FRESH / "raw", prior),
        (
            replace(c, key="spark-" + c.key)
            for c in cx.logs(root, 15, fields=("Date", "Time", "Level", "Component", "Content"))
        ),
        cx.agents(rows, pages),
        cx.documents(rows),
    )
    seen = {fresh.fingerprint(c.text) for c in prior}
    ids = {(c.domain, c.key) for c in prior}
    questions = {c.key for c in prior if c.question}
    reports = {c.key.split(".pdf")[0] for c in prior if c.domain == "tables"}
    groups = {d: [] for d in cx.DOMAINS}
    translations = Counter()
    for c in chain.from_iterable(streams):
        group = groups[c.domain]
        if len(group) >= N or (c.domain, c.key) in ids or fresh.fingerprint(c.text) in seen:
            continue
        if c.question:
            if c.key in questions:
                continue
            if c.domain == "multilingual":
                lang = "de" if c.key in german else "es"
                if translations[lang] >= N // 2:
                    continue
                translations[lang] += 1
            questions.add(c.key)
        if c.domain == "tables":
            page = c.key.split(".pdf")[0]
            if page in reports:
                continue
            reports.add(page)
        group.append(c)
        ids.add((c.domain, c.key))
        seen.add(fresh.fingerprint(c.text))
    if any(len(g) != N for g in groups.values()):
        raise ValueError(({d: len(g) for d, g in groups.items()}, translations))
    selected = list(chain.from_iterable(zip(*groups.values(), strict=True)))
    actual = digest(canonical([c.fingerprint for c in selected]))
    if actual != EXPECTED:
        raise ValueError(f"Transfer inputs differ from frozen study: {actual}")
    return selected
