"""Frozen v0.5.0 transfer study, excluding the previous 352 inputs."""

import json
from collections import Counter
from dataclasses import replace
from itertools import chain
from pathlib import Path

from . import cases as cx
from .sources import DIRECTORY, canonical, digest, prepare

FRESH = DIRECTORY.parent / "unified-v050"
LOCK = json.loads(Path(__file__).with_name("fresh.json").read_bytes())
EXPECTED_SUITE = "9d016a46ed42e2c30c66e593ea1ef797e36604d5609e821cdf6869cc2e46c4e7"
N = 64
PANEL = 4


def fingerprint(text):
    return " ".join(text.casefold().split())


def suite(directory=FRESH):
    original = prepare(directory.parent / "cross-domain")
    prior = cx.suite(original)
    root = prepare(directory, LOCK)

    def rows(name):
        if name in ("manuals", "tables"):
            return json.loads((original / name).read_bytes())
        if name == "web":
            return [
                r
                for key in LOCK
                if key.startswith("web")
                for r in json.loads((root / key).read_bytes())
            ]
        return json.loads((root / name).read_bytes())

    previous_lines = {
        i for c in prior if c.domain == "logs" for i in range(int(c.key), int(c.key) + 20)
    }
    grouped = {d: [] for d in cx.DOMAINS}
    seen = {fingerprint(c.text) for c in prior}
    ids = {(c.domain, c.key) for c in prior}
    questions = {c.key for c in prior if c.question}
    translations = Counter()
    # Do not reuse a source report page under another question.
    reports = {c.key.split(".pdf")[0] for c in prior if c.domain == "tables"}
    streams = (
        cx.question_cases(
            rows,
            pages=LOCK,
            translations=("de0", "de400", "de500", "es600", "es900", "es1000"),
            per_page=24,
        ),
        cx.support(rows, range(0, 120, 24)),
        cx.emails(rows, LOCK),
        (replace(c, key="train-" + c.key) for c in cx.meetings(root)),
        (
            c
            for c in cx.logs(original, 15)
            if previous_lines.isdisjoint(range(int(c.key), int(c.key) + 15))
        ),
        cx.agents(rows, LOCK),
        cx.documents(rows),
    )
    german = {r["id"] for page in LOCK if page.startswith("de") for r in rows(page)}
    for c in chain.from_iterable(streams):
        group = grouped[c.domain]
        if len(group) >= N or fingerprint(c.text) in seen or (c.domain, c.key) in ids:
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
        ids.add((c.domain, c.key))
        seen.add(fingerprint(c.text))
        group.append(c)
    if any(len(g) != N for g in grouped.values()):
        raise ValueError({d: len(g) for d, g in grouped.items()})
    selected = list(chain.from_iterable(zip(*grouped.values(), strict=True)))
    if digest(canonical([case.fingerprint for case in selected])) != EXPECTED_SUITE:
        raise ValueError("The study inputs differ from the frozen v0.5.0 sample.")
    return selected
