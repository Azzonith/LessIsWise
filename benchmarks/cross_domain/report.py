"""Build a text-free aggregate from a complete, paired run."""

import argparse
import json
import random
from collections import Counter
from math import ceil
from pathlib import Path
from statistics import mean, median

from lessiswise import TiktokenCounter

from .cases import DOMAINS, suite
from .reader import MODEL, key_for, read, score
from .run import GOAL, MAIN, OTHER, plans
from .sources import DIRECTORY, canonical, digest, prepare


def overlap(case, copied):
    """Count original non-space characters by offset, never search the output for a quote."""
    text = case.text
    mask = bytearray(len(text))
    last = 0
    for a, b in copied:
        if not (last <= a < b <= len(text)):
            raise ValueError(f"{case.key}: unordered or invalid source ranges")
        mask[a:b] = b"\x01" * (b - a)
        last = b
    hits = required = whole = 0
    for a, b in case.references:
        positions = [i for i in range(a, b) if not text[i].isspace()]
        n = sum(mask[i] for i in positions)
        hits += n
        required += len(positions)
        whole += int(n == len(positions))
    kept = sum(m for m, ch in zip(mask, text, strict=True) if not ch.isspace())
    return dict(
        recall=hits / required,
        density=hits / kept if kept else 0,
        complete=int(whole == len(case.references)),
        miss=int(hits == 0),
        units=len(case.references),
        whole=whole,
    )


def verify(case, data, panel, counter, *, version="0.4.0", modes=None):
    if (
        data["version"] != version
        or data["case"] != case.fingerprint
        or data["domain"] != case.domain
    ):
        raise ValueError("Mixed version or mismatched case")
    n = counter.count(case.text)
    expected = {
        (m, b)
        for m in (modes or (OTHER if panel else MAIN))
        for b in ([None] if panel else [None, max(1, n // 2)])
    }
    rows = data["results"]
    if (
        n != data["input_tokens"]
        or len(rows) != len(expected)
        or {(r["mode"], r["cap"]) for r in rows} != expected
    ):
        raise ValueError(f"{case.key}: missing or duplicate result")
    for r in rows:
        source = "".join(case.text[a:b] for a, b in r["copied"])
        if (
            "".join(source.split()) != "".join(r["text"].split())
            or counter.count(r["text"]) != r["tokens"]
        ):
            raise ValueError(f"{case.key}: inconsistent extract or token count")


def measure(case, record, n, directory=None):
    text = record["text"]
    row = overlap(case, record["copied"])
    row.update(
        case=case.fingerprint,
        domain=case.domain,
        empty=int(not text.strip()),
        input_tokens=n,
        cut=1 - record["tokens"] / n,
        over=int(bool(record["cap"]) and record["tokens"] > record["cap"]),
        partial=int(record.get("assessed") is False),
        refined=int(bool(record.get("stage2"))),
        text_hash=digest(text.encode()),
    )
    for name in ("tokens", "calls", "provider_tokens", "provider_ms", "status", "mode"):
        row[name] = record[name]
    if directory and case.question:
        path = directory / "answers" / (key_for(case, text) + ".json")
        answer = json.loads(path.read_bytes())
        em, f1 = score(case, answer["prediction"])
        row.update(
            f1=f1, em=em, prompt=answer["prompt_tokens"], unfinished=int(answer["finish"] != "stop")
        )
    return row


def original(case, n):
    return dict(
        text=case.text,
        copied=[(0, len(case.text))],
        tokens=n,
        mode="original",
        cap=None,
        status="original",
        calls=0,
        provider_tokens=0,
        provider_ms=0,
    )


def summary(rows):
    times = sorted(r["provider_ms"] for r in rows)
    out = {"n": len(rows), "status": dict(Counter(r["status"] for r in rows))}
    for key in ("recall", "density", "cut"):
        out[key] = round(100 * mean(r[key] for r in rows), 2)
    for key in (
        "complete",
        "miss",
        "empty",
        "whole",
        "units",
        "over",
        "partial",
        "refined",
        "calls",
        "provider_tokens",
        "tokens",
        "input_tokens",
    ):
        out[key] = sum(r[key] for r in rows)
    out["fit_and_complete"] = sum(r["complete"] and not r["over"] for r in rows)
    out["median_provider_ms"] = round(median(times), 2)
    out["p95_provider_ms"] = round(times[ceil(0.95 * len(times)) - 1], 2)
    qa = [r for r in rows if "f1" in r]
    if qa:
        out["qa"] = dict(
            n=len(qa),
            em=sum(r["em"] for r in qa),
            f1=round(mean(r["f1"] for r in qa) * 100, 2),
            prompt_tokens=sum(r["prompt"] for r in qa),
            unfinished=sum(r["unfinished"] for r in qa),
        )
    return out


def paired(rows, baseline):
    # Both arms have the same ordering. Resample pairs within each workload.
    pairs = list(zip(rows, baseline, strict=True))
    if any(a["case"] != b["case"] for a, b in pairs):
        raise ValueError("Unpaired cases")
    out = {"changed": sum(a["text_hash"] != b["text_hash"] for a, b in pairs)}
    for metric in ("recall", "density", "cut", "complete", "f1"):
        by_domain = {}
        for a, b in pairs:
            if metric in a and metric in b:
                by_domain.setdefault(a["domain"], []).append(a[metric] - b[metric])
        values = [v for group in by_domain.values() for v in group]
        if not values:
            continue
        rng = random.Random(42)
        samples = sorted(
            100
            * sum(sum(rng.choices(group, k=len(group))) for group in by_domain.values())
            / len(values)
            for _ in range(2000)
        )
        out[metric] = dict(
            gain=sum(v > 0 for v in values),
            loss=sum(v < 0 for v in values),
            delta=round(100 * mean(values), 2),
            interval=[round(samples[49], 2), round(samples[1949], 2)],
        )
    return out


def common_fit(arms, modes=GOAL):
    """Compare retention on the identical subset that all goal policies fit."""
    paired_rows = list(zip(*(arms[k] for k in modes), strict=True))
    if any(len({r["case"] for r in variants}) != 1 for variants in paired_rows):
        raise ValueError("Unpaired cases")
    eligible = [v for v in paired_rows if not any(r["over"] for r in v)]
    return {k: summary([v[i] for v in eligible]) for i, k in enumerate(modes)} if eligible else {}


def build(directory, cases, *, candidate_modes=(), panel_size=2):
    counter = TiktokenCounter("o200k_base")
    panel_cases = plans(cases, True, panel_size)
    baseline = directory / "baseline" if candidate_modes else directory
    groups = {"unlimited": {}, "half": {}, "panel": {}}
    models = set()
    unique = 0
    for case in cases:
        for panel in [False, True] if case in panel_cases else [False]:
            data = read(baseline, case, panel)
            verify(case, data, panel, counter)
            models.add(data["model"])
            unique += data["unique_calls"]
            if candidate_modes and not panel:
                extra = read(directory / "candidate", case, False)
                verify(case, extra, False, counter, version="0.5.0", modes=candidate_modes)
                models.add(extra["model"])
                unique += extra["unique_calls"]
                data["results"].extend(extra["results"])
            n = data["input_tokens"]
            for record in data["results"] + ([] if panel else [original(case, n)]):
                row = measure(case, record, n, directory)
                group = "panel" if panel else "half" if record["cap"] else "unlimited"
                groups[group].setdefault(row["mode"], []).append(row)
                if not panel and not record["cap"] and case in panel_cases:
                    groups["panel"].setdefault(row["mode"], []).append(row)
    if len(models) != 1:
        raise ValueError("Inconsistent models")
    out = dict(
        version="0.5.0" if candidate_modes else "0.4.0",
        model=models.pop(),
        reader=MODEL,
        tokenizer="o200k_base",
        cases=len(cases),
        suite=digest(canonical([c.fingerprint for c in cases])),
        unique_pruner_calls=unique,
    )
    if candidate_modes:
        out["baseline_version"] = "0.4.0"
    for label, arms in groups.items():
        out[label] = {
            "overall": {k: summary(rows) for k, rows in arms.items()},
            "domains": {
                d: {k: summary([r for r in rows if r["domain"] == d]) for k, rows in arms.items()}
                for d in DOMAINS
            },
        }
        if label != "panel":
            out[label]["vs_two_stage"] = {
                k: paired(rows, arms["two_stage"]) for k, rows in arms.items() if k != "two_stage"
            }
            out[label]["without_multihop"] = {
                k: summary([r for r in rows if r["domain"] != "multihop"])
                for k, rows in arms.items()
            }
            if candidate_modes:
                out[label]["vs_unified"] = {
                    k: paired(rows, arms["unified"]) for k, rows in arms.items() if k != "unified"
                }
    goals = (*GOAL, "unified") if candidate_modes else GOAL
    out["half"]["common_fit"] = common_fit(groups["half"], goals)
    if candidate_modes:
        out["half"]["fit_vs_adaptive"] = common_fit(groups["half"], ("unified", "adaptive"))
        out["half"]["fit_vs_two_stage"] = common_fit(groups["half"], ("unified", "two_stage"))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=DIRECTORY)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = build(args.directory, suite(prepare(args.directory)))
    output = args.output or args.directory / "summary.json"
    output.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", "utf8")
    print(output)


if __name__ == "__main__":
    main()
