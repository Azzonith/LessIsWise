"""Compare selective RAG against the two published/archived implementations."""

import argparse
import itertools
import json
import math
import random
import sys
import urllib.request
from operator import itemgetter
from pathlib import Path

from lessiswise import Pruner, PruningPolicy, TargetProfile, __version__
from lessiswise.rendering import validate_mapping

# The isolated wheel interpreters run this file directly, outside the project environment.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks import adaptive_rag as base

BATCHES = {
    350: "7832b1a26a848c3d088be1675a49f7621106989d8b67bf523c901cf4a49c8856",
    450: "a12bf56453463c5b212cf3bdddf676a6d0445ec92efcf01a1a64adcceead6f5c",
    550: "c4498a2bac660546961e3a2284484ee8ff0f346af3e63b1adb7936428d84ca8e",
    650: "2a2a67b15b7fc36f256e4abed3df14ac5de4862dffde6dfdf0b9b272799af2f4",
    750: "9cfb17554c377e53416895e99e9128b1d567bb840e1a8da8a1ba2a7f1917cf36",
}
METHODS = {"0.1.1": "two_stage", "0.2.0": "adaptive", "0.2.1": "selective"}
# The unreleased v0.2.0 wheel is local. Accept a reproduction from the current
# adaptive implementation only if every pruned record matches the original run.
V020_DIGEST = "9a87f1cece7ddffa8fbb10e2f18129179195e5e511914500960afff38e7ba906"
DIRECTORY = base.ROOT / "benchmark-results/selective-v0.2.1"


def dataset(directory):
    rows = []
    for offset, expected in BATCHES.items():
        path = directory / f"rows-{offset}.json"
        if not path.exists():
            url = (
                "https://datasets-server.huggingface.co/rows?dataset=hotpotqa%2Fhotpot_qa"
                f"&config=distractor&split=validation&offset={offset}&length=100"
            )
            with urllib.request.urlopen(url, timeout=60) as response:
                path.write_bytes(response.read())
        page = json.loads(path.read_bytes())["rows"]
        if base.digest(page) != expected or any(r["truncated_cells"] for r in page):
            raise ValueError(f"Unexpected HotpotQA validation slice at {offset}")
        rows.extend(item["row"] for item in page)
    assert len({r["id"] for r in rows}) == len(rows) == 500
    return rows


def variant(method, row):
    if method == "two_stage":
        return PruningPolicy.for_goal(), {}
    return PruningPolicy.for_goal(granularity=method, min_sources=2), {
        "source_ids": row["context"]["title"]
    }


def collection_cases(row):
    # Precompute both possible sentence requests without consulting labels or the reader.
    for method in METHODS.values():
        policy, kwargs = variant(method, row)
        yield policy, kwargs, 1
        if method == "selective":
            yield policy, kwargs, 1_000_000


def evidence(text, offsets, gold, source_map):
    """Credit whole gold sentences. Count even partial sentences in the denominator."""
    ranges = [m.source for m in source_map if m.source is not None]
    copied = bytearray(len(text))
    for span in ranges:
        copied[span.start : span.end] = b"\1" * (span.end - span.start)
    kept = partial = support = gold_chars = 0
    for key, (start, end) in offsets.items():
        if start == end:  # Four empty, non-gold HotpotQA annotations.
            continue
        overlap = copied[start:end]
        if not any(overlap):
            continue
        count = sum(
            bool(in_output) and not c.isspace()
            for c, in_output in zip(text[start:end], overlap, strict=True)
        )
        if not count:
            continue
        kept += 1
        partial += not all(overlap)
        if key in gold:
            support += all(overlap)
            gold_chars += count
    output_chars = sum(not c.isspace() for r in ranges for c in text[r.start : r.end])
    return dict(
        facts=len(gold),
        support=support,
        complete=int(support == len(gold)),
        kept=kept,
        partial=partial,
        gold_chars=gold_chars,
        output_chars=output_chars,
    )


def prune(directory, rows, client, *, reproduce_v020=False):
    version = "0.2.0" if reproduce_v020 else __version__
    method = METHODS[version]
    counter = base.ReaderCounter(client)
    results = []
    for i, row in enumerate(rows):
        text, goal, offsets = base.prepare(row)
        labels = row["supporting_facts"]
        gold = set(zip(labels["title"], labels["sent_id"], strict=True))
        assert gold and all(offsets[k][0] < offsets[k][1] for k in gold)
        policy, kwargs = variant(method, row)
        replay = base.Replay(directory / f"{i:03}.scores.json", row)
        with Pruner(replay, target=TargetProfile(counter), policy=policy) as engine:
            for cap in base.BUDGETS:
                result = engine.prune(text, goal=goal, max_output_tokens=cap, **kwargs)
                validate_mapping(text, result.text, result.source_map)
                coverage = result.provenance["coverage"]
                assert coverage["complete"] and result.status in ("pruned", "unchanged")
                assert result.stats.output_tokens == counter.count(result.text) <= cap
                rag = coverage.get("adaptive", {})
                if rag:
                    assert rag["min_sources"] == 2 and len(rag["selected_source_ids"]) >= 2
                results.append(
                    dict(
                        id=row["id"],
                        method=method,
                        version=version,
                        budget=cap,
                        text=result.text,
                        **evidence(text, offsets, gold, result.source_map),
                        calls=result.stats.attempts,
                        provider_tokens=sum(u.input_tokens for u in result.stats.usage),
                        tokens=result.stats.output_tokens,
                        refined=bool(coverage.get("stage2_windows")),
                        fit=rag.get("paragraph_fit", False),
                        rescued=bool(rag.get("rescued_source_ids")),
                        below_two=bool(rag and len(rag["retained_source_ids"]) < 2),
                        targeted=len(rag.get("target_paragraph_ids", [])),
                    )
                )
    if reproduce_v020 and base.digest(results) != V020_DIGEST:
        raise ValueError("Adaptive replay differs from the original v0.2.0 wheel results")
    (directory / f"pruned-{version}.json").write_text(json.dumps(results), "utf8")
    print(version, len(results), "outputs verified with", __version__, flush=True)


def evaluate(directory, rows, client, model):
    base.evaluate(
        directory,
        rows,
        client,
        model,
        variants_by_version={v: [name] for v, name in METHODS.items()},
        unpruned=False,
    )


def percent(value, total):
    return round(100 * value / total, 2) if total else None


def aggregate(rows):
    totals = {
        key: sum(r[key] for r in rows)
        for key in (
            "facts",
            "support",
            "kept",
            "partial",
            "gold_chars",
            "output_chars",
            "calls",
            "provider_tokens",
            "prompt_tokens",
            "tokens",
            "complete",
            "em",
            "refined",
        )
    }
    tp = totals["support"]
    summary = dict(
        **totals,
        evidence_precision=percent(tp, totals["kept"]),
        evidence_recall=percent(tp, totals["facts"]),
        evidence_f1=percent(2 * tp, totals["kept"] + totals["facts"]),
        character_precision=percent(totals["gold_chars"], totals["output_chars"]),
        exact_match=percent(totals["em"], len(rows)),
        answer_f1=percent(sum(r["f1"] for r in rows), len(rows)),
        above_budget=sum(r["tokens"] > r["budget"] for r in rows)
        if rows[0]["budget"] is not None
        else None,
        reader_incomplete=sum(r["finish"] != "stop" for r in rows),
    )
    if rows[0]["method"] != "two_stage":
        summary.update(
            rescued=sum(r["rescued"] for r in rows),
            below_two=sum(r["below_two"] for r in rows),
            overflow=sum(not r["fit"] for r in rows),
            optional_passes=sum(r["fit"] and r["refined"] for r in rows),
            targeted_paragraphs=sum(r["targeted"] for r in rows),
        )
    return summary


def paired_intervals(pairs):
    """Resample whole questions. Recompute the micro ratios inside each sample."""
    rng = random.Random(42)
    n = len(pairs)
    old_support, new_support, old_kept, new_kept, facts, f1, em, complete = zip(
        *(
            (
                a["support"],
                b["support"],
                a["kept"],
                b["kept"],
                a["facts"],
                b["f1"] - a["f1"],
                b["em"] - a["em"],
                b["complete"] - a["complete"],
            )
            for a, b in pairs
        ),
        strict=True,
    )
    samples = {
        key: []
        for key in ("evidence_precision", "evidence_recall", "complete", "answer_f1", "exact_match")
    }
    for _ in range(10_000):
        pick = itemgetter(*rng.choices(range(n), k=n))
        a, b = sum(pick(old_support)), sum(pick(new_support))
        samples["evidence_precision"].append(b / sum(pick(new_kept)) - a / sum(pick(old_kept)))
        samples["evidence_recall"].append((b - a) / sum(pick(facts)))
        samples["complete"].append(sum(pick(complete)) / n)
        samples["answer_f1"].append(sum(pick(f1)) / n)
        samples["exact_match"].append(sum(pick(em)) / n)
    for values in samples.values():
        values.sort()
    return {k: [round(100 * v[249], 2), round(100 * v[9749], 2)] for k, v in samples.items()}


def exact_f1_test(pairs):
    """Two-sided paired permutation test, enumerating swaps only for non-ties."""
    changes = [b["f1"] - a["f1"] for a, b in pairs if a["f1"] != b["f1"]]
    if len(changes) > 18:
        return None  # Bound exponential work on future runs with different readers.
    observed = abs(math.fsum(changes))
    swaps = itertools.product(*[(-v, v) for v in changes])
    return sum(abs(math.fsum(s)) >= observed - 1e-12 for s in swaps) / 2 ** len(changes)


def paired(before, after):
    pairs = list(zip(before, after, strict=True))
    assert all(a["id"] == b["id"] and a["facts"] == b["facts"] for a, b in pairs)
    report = {"contexts_changed": sum(a["hash"] != b["hash"] for a, b in pairs)}
    report["answer_f1_delta_pp"] = percent(
        math.fsum(b["f1"] - a["f1"] for a, b in pairs), len(pairs)
    )
    report["answer_f1_permutation_p"] = exact_f1_test(pairs)
    for key in ("f1", "em", "complete"):
        report[key] = dict(
            wins=sum(b[key] > a[key] for a, b in pairs),
            losses=sum(b[key] < a[key] for a, b in pairs),
        )
    if before[0]["method"] == "adaptive":
        # Identical on overflow, and optional refinement can only cut additional text.
        for a, b in pairs:
            assert a["fit"] == b["fit"] and a["rescued"] == b["rescued"]
            if not b["fit"] or not b["refined"]:
                assert a["hash"] == b["hash"] and a["calls"] == b["calls"]
            else:
                assert a["support"] >= b["support"] and a["kept"] >= b["kept"]
                assert not b["below_two"]
        report["lost_evidence"] = sum(a["support"] > b["support"] for a, b in pairs)
        report["lost_evidence_and_better_f1"] = sum(
            a["support"] > b["support"] and a["f1"] < b["f1"] for a, b in pairs
        )
        report["lost_evidence_and_worse_f1"] = sum(
            a["support"] > b["support"] and a["f1"] > b["f1"] for a, b in pairs
        )
    report["delta_95_pp"] = paired_intervals(pairs)
    return report


def summarize(directory):
    metrics = json.loads((directory / "metrics.json").read_bytes())
    summary = dict(
        dataset="hotpotqa/hotpot_qa distractor validation rows 350-849",
        questions=500,
        versions=METHODS,
        pruner="Local Flash v1.3 BF16 isolated",
        reader="Qwen3.5-4B Q4_K_M",
        distinct_reader_inputs=len({r["hash"] for r in metrics}),
        bootstrap=dict(
            resamples=10000, seed=42, unit="question", interval="95% percentile, percentage points"
        ),
        results={},
    )
    assert len(metrics) == 500 * len(METHODS) * len(base.BUDGETS)
    for cap in base.BUDGETS:
        groups = {}
        for version, method in METHODS.items():
            rows = [r for r in metrics if r["budget"] == cap and r["version"] == version]
            assert len({r["id"] for r in rows}) == len(rows) == 500
            assert all(r["method"] == method for r in rows)
            groups[method] = rows
        summary["results"][str(cap)] = {
            "methods": {k: aggregate(v) for k, v in groups.items()},
            "selective_vs": {
                k: paired(groups[k], groups["selective"]) for k in ("two_stage", "adaptive")
            },
        }
    (directory / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", "utf8")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["collect", "prune", "evaluate", "summary"])
    parser.add_argument("--directory", type=Path, default=DIRECTORY)
    parser.add_argument("--port", type=int, default=8091)
    parser.add_argument(
        "--reproduce-v020",
        action="store_true",
        help="Recreate the archived adaptive results with a strict digest check",
    )
    args = parser.parse_args()
    if args.reproduce_v020 and (args.stage != "prune" or __version__ != "0.2.1"):
        parser.error("--reproduce-v020 requires the v0.2.1 prune stage")
    directory = args.directory
    directory.mkdir(parents=True, exist_ok=True)
    if args.stage == "collect":
        if __version__ != "0.2.1":
            raise RuntimeError("Collect using the selective checkout")
        base.collect(directory, dataset(directory), collection_cases)
    elif args.stage == "summary":
        summarize(directory)
    else:
        import httpx

        profile = json.loads((base.ROOT / "local/qa-reader-profile.json").read_text("utf-8-sig"))
        model = profile["server"]["alias"]
        with httpx.Client(
            base_url=f"http://127.0.0.1:{args.port}", timeout=60, trust_env=False
        ) as client:
            assert client.get("/v1/models").json()["data"][0]["id"] == model
            if args.stage == "prune":
                prune(directory, dataset(directory), client, reproduce_v020=args.reproduce_v020)
            else:
                evaluate(directory, dataset(directory), client, model)


if __name__ == "__main__":
    main()
