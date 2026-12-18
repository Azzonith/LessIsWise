"""Paired HotpotQA evaluations. See EVIDENCE_RAG.md and UNLIMITED_RAG.md."""

import argparse
import json
import sys
import urllib.request
from pathlib import Path

from lessiswise import Pruner, TargetProfile, __version__
from lessiswise.rendering import validate_mapping

# Load the installed distribution first when running under an isolated interpreter.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks import adaptive_rag as base
from benchmarks import selective_rag as prior

DIRECTORY = base.ROOT / "benchmark-results/evidence-v0.3.0"
UNLIMITED_DIRECTORY = base.ROOT / "benchmark-results/unlimited-v0.3.0"
UNLIMITED = {"0.3.0": ("two_stage", "adaptive", "selective", "evidence")}
VERSIONS = {"0.2.1": ("adaptive", "selective"), "0.3.0": ("evidence",)}
PAGES = {
    850: "e522b856a4f2f6a143e4dc7a982e33c36a26cf4a0e098ca753d6ca4d2c9029f6",
    950: "74f616cb5a6ed6b726b0bb12911eb0b20c85f139246ee7781878784aa520171f",
    1050: "ed30807eb6af5034f664dd543719e81a364fbbfa7b905e6fe06d7e7281907f02",
    1150: "0b3937504b3daf4420219b4644e303fa3c1edcbf897c9105530231c1bb32df31",
    1250: "9486e33e5678b86e64296fd9018c07afde3ceba2b3849825721e3a656054998b",
    1350: "50cfef214c4c459b3e1c83c98b8cc120f30b6d49f86ca8502d81be82eb9ce87d",
    1450: "e9acf13308f0fe77dabb210e0f2423d3a0b5a795847c9bfcb7377f5248356802",
    1550: "4cebbb4de62c53b88f1ffccd499beae952ae224285c75ef4ee300b0a9c28189b",
    1650: "11bb56ae16231a368779aab73c71d6b908bbedd459ceda037386209c00418951",
    1750: "c94ddccf39f538bae5a01519b878895368a53d2b9ebb957bf0fa505cf93cfef5",
}


def dataset(directory):
    rows = []
    for offset, expected in PAGES.items():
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
    assert len({r["id"] for r in rows}) == len({r["question"] for r in rows}) == len(rows) == 1000
    return rows


def cases(row):
    # Force both branches before replay with the actual reader tokenizer.
    for method in VERSIONS[__version__]:
        policy, kwargs = prior.variant(method, row)
        if method != "selective":  # Same overflow requests as adaptive.
            yield policy, kwargs, 1
        if method != "adaptive":
            yield policy, kwargs, 1_000_000


def unlimited_cases(row):
    for method in UNLIMITED[__version__]:
        policy, kwargs = prior.variant(method, row)
        yield policy, kwargs, None


def credited(offsets, gold, mapping):
    """Return stable fact indices, including for questions with simultaneous gains and losses."""
    indices = []
    for i, key in enumerate(sorted(gold)):
        a, b = offsets[key]
        assert a < b
        if any(m.source and m.source.start <= a and b <= m.source.end for m in mapping):
            indices.append(i)
    return indices


def score_directory(directory):
    return directory if __version__ == "0.2.1" else directory / "evidence"


def prune(directory, rows, client, *, unlimited=False):
    results = []
    counter = base.ReaderCounter(client)
    cache = directory if unlimited else score_directory(directory)
    methods = (UNLIMITED if unlimited else VERSIONS)[__version__]
    budgets = (None,) if unlimited else base.BUDGETS
    for i, row in enumerate(rows):
        text, goal, offsets = base.prepare(row)
        labels = row["supporting_facts"]
        gold = set(zip(labels["title"], labels["sent_id"], strict=True))
        assert gold and len(gold) == len(labels["title"])
        replay = base.Replay(cache / f"{i:03}.scores.json", row)
        with Pruner(replay, target=TargetProfile(counter)) as engine:
            for method in methods:
                policy, kwargs = prior.variant(method, row)
                for cap in budgets:
                    result = engine.prune(
                        text, goal=goal, max_output_tokens=cap, policy=policy, **kwargs
                    )
                    validate_mapping(text, result.text, result.source_map)
                    cov = result.provenance["coverage"]
                    assert result.status in ("pruned", "unchanged") and cov["complete"], (i, cov)
                    rag = cov.get("adaptive", {})
                    if method == "two_stage":
                        assert not rag
                    else:
                        assert rag["min_sources"] == 2 and len(rag["selected_source_ids"]) >= 2
                    if unlimited:
                        assert "budget_pruning" not in result.provenance
                        assert not rag or (rag["paragraph_fit"] and not rag["lost_to_budget"])
                        assert method != "adaptive" or not rag["refined"]
                    assert result.stats.output_tokens == counter.count(result.text)
                    metrics = prior.evidence(text, offsets, gold, result.source_map)
                    ids = credited(offsets, gold, result.source_map)
                    assert metrics["support"] == len(ids)
                    results.append(
                        dict(
                            id=row["id"],
                            kind=row["type"],
                            version=__version__,
                            method=method,
                            budget=cap,
                            text=result.text,
                            credited=ids,
                            **metrics,
                            calls=result.stats.attempts,
                            provider_tokens=sum(u.input_tokens for u in result.stats.usage),
                            tokens=result.stats.output_tokens,
                            refined=bool(cov.get("stage2_windows")),
                            fit=rag.get("paragraph_fit"),
                            rescued=bool(rag.get("rescued_source_ids")),
                            below_two=bool(rag and len(rag["retained_source_ids"]) < 2),
                            targeted=len(rag.get("target_paragraph_ids", [])),
                            recovered=len(rag.get("recovered_source_ids", [])),
                            verified=rag.get("verified_sentences", 0),
                            vetoed=rag.get("evidence_vetoes", 0),
                            **({"original_tokens": result.stats.input_tokens} if unlimited else {}),
                        )
                    )
        if i % 100 == 99:
            print(i + 1, "questions pruned", flush=True)
    (directory / f"pruned-{__version__}.json").write_text(json.dumps(results), "utf8")


def evaluate(directory, rows, client, model, *, baseline_only=False, unlimited=False):
    variants = UNLIMITED if unlimited else VERSIONS
    if baseline_only:
        variants = {"0.2.1": VERSIONS["0.2.1"]}
    base.evaluate(
        directory,
        rows,
        client,
        model,
        variants_by_version=variants,
        unpruned=False,
        budgets=(None,) if unlimited else base.BUDGETS,
    )


def transitions(before, after, *, intervals=False):
    """Report any fact lost or recovered, even on a question with equal totals."""
    pairs = list(zip(before, after, strict=True))
    assert pairs
    lost = gained = regressions = recoveries = both = 0
    for a, b in pairs:
        assert (a["id"], a["budget"], a["facts"]) == (b["id"], b["budget"], b["facts"])
        old, new = set(a["credited"]), set(b["credited"])
        assert len(old) == a["support"] and len(new) == b["support"]
        assert (old | new) <= set(range(a["facts"]))
        lost += len(old - new)
        gained += len(new - old)
        regressions += bool(old - new)
        recoveries += bool(new - old)
        both += bool(old - new and new - old)
    result = dict(
        lost_facts=lost,
        recovered_facts=gained,
        regressed_questions=regressions,
        recovered_questions=recoveries,
        both=both,
        regression_rate=prior.percent(regressions, len(pairs)),
        recovery_rate=prior.percent(recoveries, len(pairs)),
        fraction_kept_lost=prior.percent(lost, sum(a["support"] for a in before)),
        fraction_missing_recovered=prior.percent(
            gained, sum(a["facts"] - a["support"] for a in before)
        ),
    )
    for key in ("complete", "em", "f1"):
        result[key] = dict(
            wins=sum(b[key] > a[key] for a, b in pairs),
            losses=sum(b[key] < a[key] for a, b in pairs),
        )
    if before[0]["budget"] is None:
        newly_complete = [(a, b) for a, b in pairs if not a["complete"] and b["complete"]]
        result["f1_on_newly_complete"] = dict(
            wins=sum(b["f1"] > a["f1"] for a, b in newly_complete),
            ties=sum(b["f1"] == a["f1"] for a, b in newly_complete),
            losses=sum(b["f1"] < a["f1"] for a, b in newly_complete),
        )
    if intervals:
        result["delta_95_pp"] = prior.paired_intervals(pairs)
    return result


def aggregate(records):
    totals = prior.aggregate(records)
    if records[0]["budget"] is None:
        original = sum(r["original_tokens"] for r in records)
        totals.update(
            original_tokens=original,
            document_reduction=prior.percent(original - totals["tokens"], original),
            recovered_questions=sum(r["recovered"] > 0 for r in records),
        )
    else:
        overruns = [max(0, r["tokens"] - r["budget"]) for r in records]
        totals.update(overrun_tokens=sum(overruns), max_overrun=max(overruns))
    return dict(
        **totals,
        questions=len(records),
        complete_rate=prior.percent(totals["complete"], len(records)),
        recovered_sources=sum(r["recovered"] for r in records),
        verified_sentences=sum(r["verified"] for r in records),
        vetoed_sentences=sum(r["vetoed"] for r in records),
    )


def compare(records, *, intervals=False):
    unlimited = records[0]["budget"] is None
    groups = {
        name: [r for r in records if r["method"] == name]
        for modes in (UNLIMITED if unlimited else VERSIONS).values()
        for name in modes
    }
    assert all(len(group) == len({r["id"] for r in group}) for group in groups.values())
    summary = {"methods": {name: aggregate(group) for name, group in groups.items()}}
    if unlimited:
        summary["vs_two_stage"] = {
            name: transitions(groups["two_stage"], group, intervals=intervals)
            for name, group in groups.items()
            if name != "two_stage"
        }
    else:
        summary["evidence_vs"] = {
            name: transitions(groups[name], groups["evidence"], intervals=intervals)
            for name in ("adaptive", "selective")
        }
    return summary


def summarize(directory, *, unlimited=False):
    metrics = json.loads((directory / "metrics.json").read_bytes())
    versions = UNLIMITED if unlimited else VERSIONS
    budgets = (None,) if unlimited else base.BUDGETS
    per_budget = 1000 * sum(map(len, versions.values()))
    assert len(metrics) == per_budget * len(budgets) and len({r["id"] for r in metrics}) == 1000
    assert all(r["method"] in versions[r["version"]] for r in metrics)
    summary = dict(
        dataset="hotpotqa/hotpot_qa distractor validation rows 850-1849",
        questions=1000,
        versions=versions,
        pruner="Local Flash v1.3 BF16 isolated",
        reader="Qwen3.5-4B Q4_K_M",
        distinct_reader_inputs=len({r["hash"] for r in metrics}),
        bootstrap=dict(
            resamples=10000, seed=42, unit="question", interval="95% percentile, percentage points"
        ),
        results={},
    )
    for cap in budgets:
        batch = [r for r in metrics if r["budget"] == cap]
        assert len(batch) == per_budget
        result = compare(batch, intervals=True)
        result["by_type"] = {
            kind: compare([r for r in batch if r["kind"] == kind])
            for kind in ("bridge", "comparison")
        }
        if cap is not None:
            excluded = {r["id"] for r in batch if r["tokens"] > cap}
            result["all_fit"] = compare([r for r in batch if r["id"] not in excluded])
        summary["results"]["unlimited" if unlimited else str(cap)] = result
    (directory / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", "utf8")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("collect", "prune", "evaluate", "summary"))
    parser.add_argument("--directory", type=Path)
    parser.add_argument("--port", type=int, default=8091)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--baseline-only", action="store_true", help="Precompute baseline answers")
    group.add_argument("--unlimited", action="store_true", help="Compare all modes without caps")
    args = parser.parse_args()
    directory = args.directory or (UNLIMITED_DIRECTORY if args.unlimited else DIRECTORY)
    directory.mkdir(parents=True, exist_ok=True)
    if args.stage == "summary":
        summarize(directory, unlimited=args.unlimited)
        return
    rows = dataset(directory)
    if args.stage == "collect":
        if args.unlimited:
            base.collect(directory, rows, unlimited_cases)
            return
        cache = score_directory(directory)
        cache.mkdir(exist_ok=True)
        base.collect(cache, rows, cases, reuse=directory if cache != directory else None)
        return

    import httpx

    profile = json.loads((base.ROOT / "local/qa-reader-profile.json").read_text("utf-8-sig"))
    model = profile["server"]["alias"]
    with httpx.Client(
        base_url=f"http://127.0.0.1:{args.port}", timeout=60, trust_env=False
    ) as client:
        assert client.get("/v1/models").json()["data"][0]["id"] == model
        if args.stage == "prune":
            prune(directory, rows, client, unlimited=args.unlimited)
        else:
            evaluate(
                directory,
                rows,
                client,
                model,
                baseline_only=args.baseline_only,
                unlimited=args.unlimited,
            )


if __name__ == "__main__":
    main()
