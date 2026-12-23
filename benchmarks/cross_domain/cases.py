"""Build paired tasks. Only text, goal and natural source boundaries go to the pruner."""

import csv
import html
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from itertools import chain

from benchmarks.adaptive_rag import prepare as hotpot
from benchmarks.cross_domain.sources import PAGES, canonical, digest
from lessiswise import prepare_rag_context

N = 32
DOMAINS = (
    "multihop",
    "single",
    "multilingual",
    "support",
    "email",
    "meetings",
    "manuals",
    "logs",
    "agents",
    "web",
    "tables",
)


@dataclass(frozen=True)
class Case:
    domain: str
    key: str
    text: str
    goal: str
    references: tuple[tuple[int, int], ...]
    question: str = ""
    answers: tuple[str, ...] = ()
    # Paragraphs in prose are not independent documents.
    sources: tuple[str, ...] = ()

    def __post_init__(self):
        if not self.text.strip() or not self.goal.strip() or not self.references:
            raise ValueError(f"Empty case {self.key}")
        end = 0
        for a, b in self.references:
            if not (end <= a < b <= len(self.text)) or not self.text[a:b].strip():
                raise ValueError(f"Invalid reference {self.domain} {self.key}")
            end = b

    @property
    def fingerprint(self):
        return digest(canonical(asdict(self)))


def blocks(domain, key, parts, required, goal, *, multiple=False):
    refs = []
    cursor = 0
    for i, part in enumerate(parts):
        if i in required:
            refs.append((cursor, cursor + len(part)))
        cursor += len(part) + 2
    if len(refs) != len(required):
        raise ValueError(f"Missing evidence for {key}")
    ids = prepare_rag_context((str(i), p) for i, p in enumerate(parts))[1] if multiple else ()
    return Case(domain, str(key), "\n\n".join(parts), goal, tuple(refs), sources=ids)


def question_cases(
    rows, *, pages=PAGES, translations=("de200", "es700"), per_page=8, translation_limit=N // 2
):
    for row in rows("multihop"):
        text, goal, index = hotpot(row)
        gold = row["supporting_facts"]
        refs = tuple(
            sorted(index[pair] for pair in zip(gold["title"], gold["sent_id"], strict=True))
        )
        ids = tuple(str(i) for i in range(len(row["context"]["title"])))
        yield Case("multihop", row["id"], text, goal, refs, row["question"], (row["answer"],), ids)

    seen = set()
    # Disjoint question IDs, including across XQuAD translations and English SQuAD.
    held = {r["id"] for page in translations for r in rows(page)}
    for page in (*translations, *(p for p in pages if p.startswith("single"))):
        limit = translation_limit if page in translations else per_page
        used = 0
        for row in rows(page):
            text = row["context"]
            lang = page[:2]
            if text in seen or (lang == "si" and row["id"] in held):
                continue
            answers = row["answers"]
            spans = Counter(
                (a, a + len(s))
                for a, s in zip(answers["answer_start"], answers["text"], strict=True)
                if s.strip() and text[a : a + len(s)] == s
            )
            if not spans:
                continue
            seen.add(text)
            question = row["question"]
            yield Case(
                "single" if lang == "si" else "multilingual",
                row["id"],
                text,
                "Keep the information needed to answer this question: " + question,
                (spans.most_common(1)[0][0],),
                question,
                tuple(answers["text"]),
            )
            used += 1
            if used == limit:
                break


def plain(markup):
    return html.unescape(re.sub(r"<[^>]*>", "", markup)).strip()


def support(rows, starts=(0, 24)):
    for start in starts:
        answers = rows(f"supporta{start}")
        for q in rows(f"supportq{start}"):
            posts = [a for a in answers if a["question_id"] == q["question_id"]]
            if len(posts) < 2 or "accepted_answer_id" not in q:
                continue
            texts = [plain(a["body"]) for a in posts]
            hit = {i for i, a in enumerate(posts) if a["answer_id"] == q["accepted_answer_id"]}
            if hit and all(texts) and sum(map(len, texts)) < 4800:
                yield blocks(
                    "support",
                    q["question_id"],
                    texts,
                    hit,
                    "Keep the advice needed to solve this problem: " + html.unescape(q["title"]),
                    multiple=True,
                )


def emails(rows, pages=PAGES):
    # Score explicit written questions in the body, excluding message headers.
    for page in (p for p in pages if p.startswith("email")):
        for i, row in enumerate(rows(page)):
            text = (
                row["email"]
                .partition("=====================================")[2]
                .removesuffix("=====================================")
                .strip()
            )
            if "original message" not in text.lower() or not 400 <= len(text) <= 5000:
                continue
            refs = tuple(
                m.span(1)
                for m in re.finditer(r"(?m)^[ \t]*([^\n?]*\?)", text)
                if len(m[1]) >= 12 and not re.match(r"(from|subject|to|cc):", m[1], re.I)
            )
            if refs:
                yield Case(
                    "email",
                    f"{page}-{i}",
                    text,
                    "Preserve all explicit questions in this email thread, "
                    "including quoted questions.",
                    refs,
                )


def meetings(root, *, all_queries=False, max_evidence=2400):
    for i, line in enumerate((root / "meetings").read_bytes().splitlines()):
        row = json.loads(line)
        turns = [u["speaker"] + ": " + u["content"].strip() for u in row["meeting_transcripts"]]
        for j, q in enumerate(row["specific_query_list"]):
            if len(q["relevant_text_span"]) != 1:
                continue
            a, b = map(int, q["relevant_text_span"][0])
            length = len("\n\n".join(turns[a : b + 1]))
            if length > max_evidence:
                continue
            lo, hi = a, b + 1
            # Include intact neighbouring turns. Vary the position of the relevant segment.
            for left in [i % 3 != 0, i % 3 == 0]:
                limit = max(2400, length) + (1000 if (lo, hi) == (a, b + 1) else 2500)
                while lo > 0 if left else hi < len(turns):
                    x, y = (lo - 1, hi) if left else (lo, hi + 1)
                    if len("\n\n".join(turns[x:y])) > limit:
                        break
                    lo, hi = x, y
            yield blocks(
                "meetings",
                f"{i}-{j}",
                turns[lo:hi],
                set(range(a - lo, b - lo + 1)),
                "Preserve the discussion needed for this meeting request: " + q["query"],
            )
            if not all_queries:
                break


def logs(
    root,
    size=20,
    *,
    fields=("Date", "Time", "Pid", "Level", "Component", "Content"),
    filename="logs",
):
    with (root / filename).open(encoding="utf8", newline="") as src:
        lines = list(csv.DictReader(src))
    for start in range(0, len(lines) - size + 1, size):
        parts = [" ".join(r[k] for k in fields) for r in lines[start : start + size]]
        ids = [r["Component"] for r in lines[start : start + size]]
        key = next((k for k, v in Counter(ids).items() if 2 <= v <= 8), None)
        if key:
            yield blocks(
                "logs",
                start,
                parts,
                {j for j, k in enumerate(ids) if k == key},
                f"Keep all complete log records from {key} in chronological order.",
            )


def agents(rows, pages=PAGES):
    seen = set()
    for page in (p for p in pages if p.startswith("agent")):
        for row in rows(page):
            key = row["instance_id"]
            if key in seen:
                continue
            turns = row["trajectory"]
            for i in range(len(turns) - 1, 4, -1):
                seq = turns[i - 3 : i + 1]
                if [x["role"] for x in seq] != ["ai", "user", "ai", "user"]:
                    continue
                parts = [(x["text"] or "").strip() for x in seq]
                if not all(parts) or sum(map(len, parts)) > 5000:
                    continue
                commands = list(
                    re.finditer(r"^\x60{3}[^\n]*\n(.+?)\n\x60{3}", parts[2], re.M | re.S)
                )
                if not commands:
                    continue
                text = "\n\n".join(parts)
                a = len(parts[0]) + len(parts[1]) + 4
                command = commands[-1]
                seen.add(key)
                yield Case(
                    "agents",
                    key,
                    text,
                    "Preserve the last command executed and the full tool response "
                    "so work can resume.",
                    (
                        (a + command.start(1), a + command.end(1)),
                        (len(text) - len(parts[3]), len(text)),
                    ),
                )
                break


def documents(rows, *, max_manual=5200):
    for row in rows("manuals"):
        answer = row["answer"].strip()
        if row["is_impossible"] or not answer or len(row["question"]) > 700:
            continue
        for item in row["contexts"]:
            text = item["text"]
            if 350 <= len(text) <= max_manual and text.count(answer) == 1:
                a = text.index(answer)
                yield Case(
                    "manuals",
                    row["id"],
                    text,
                    "Keep the documentation needed to answer: " + row["question"],
                    ((a, a + len(answer)),),
                )
                break
    for row in rows("web"):
        passages = row["passages"]
        refs = {j for j, x in enumerate(passages["is_selected"]) if x}
        parts = [s.strip() for s in passages["passage_text"]]
        if refs and all(parts) and len(parts) > 1:
            yield blocks(
                "web",
                row["query_id"],
                parts,
                refs,
                "Keep passages answering this web query: " + row["query"],
                multiple=True,
            )
    for row in rows("tables"):
        qa = row["qa"]
        table = [" | ".join(r).strip() for r in row["table"]]
        parts = [s.strip() for s in row["pre_text"]] + table + [s.strip() for s in row["post_text"]]
        if not any(k.startswith("table_") for k in qa["gold_inds"]) or sum(map(len, parts)) > 5100:
            continue
        refs = set()
        before = len(row["pre_text"])
        for k in qa["gold_inds"]:
            kind, num = k.split("_")
            pos = int(num)
            if pos < 0 or pos >= (len(table) if kind == "table" else len(parts) - len(table)):
                refs.clear()
                break
            if kind == "table":
                refs.add(before + pos)
            elif kind == "text":
                refs.add(pos if pos < before else pos + len(table))
            else:
                raise ValueError(k)
        if refs and all(parts[k] for k in refs):
            yield blocks(
                "tables",
                row["id"],
                parts,
                refs,
                "Keep the rows and facts needed to answer: " + qa["question"],
            )


def suite(root):
    def rows(name):
        return json.loads((root / name).read_bytes())

    grouped = {d: [] for d in DOMAINS}
    seen = set()
    for source in (
        question_cases(rows),
        support(rows),
        emails(rows),
        meetings(root),
        logs(root),
        agents(rows),
        documents(rows),
    ):
        for case in source:
            group = grouped[case.domain]
            if len(group) < N and case.text not in seen:
                seen.add(case.text)
                group.append(case)
    counts = {d: len(v) for d, v in grouped.items()}
    if set(counts.values()) != {N}:
        raise ValueError(counts)
    cases = list(chain.from_iterable(zip(*grouped.values(), strict=True)))
    if len({(c.domain, c.key) for c in cases}) != len(cases):
        raise ValueError("Duplicate case")
    return cases
