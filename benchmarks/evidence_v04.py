"""Individual and combined v0.4.0 Evidence ablations against the v0.3.0 wheel."""

import argparse
import json
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

from lessiswise import Pruner, TargetProfile, __version__, evidence

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks import adaptive_rag as base
from benchmarks import evidence_rag as study
from benchmarks import selective_rag as prior

DIRECTORY = base.ROOT / "benchmark-results/evidence-v0.4.0"
BUDGETS = (*base.BUDGETS, None)
FEATURES = ("risk", "fallback", "paths")
VERSIONS = {"0.3.0": ("baseline",), "0.4.0": (*FEATURES, "recovery", "combined", "candidate")}
PAGES = {
    1850: "83a9266545aebb6f8ca00e6612bf309e89b15af97795158954c6cae8d3e3037e",
    1950: "d3787925520208aba2890ceeaf15487296741dac054d66c3f509c906fb17533c",
    2050: "bed81e9e4ca5b50e99ea79a18f7fee4fc9a4792574dbb0770896e0779053e166",
    2150: "7fcb5533f4f024b7ab8f7775467ccc661d2a7d1099c757a4abc2d6fdd90609e7",
    2250: "d2780ff1a80626ffd2186fd67a06c7bfc67e0f1c48b885b429d3e4c81ce31586",
    2350: "dbb1d36a219244f586c09d642c6e2668cd0e723455b709aaad1bf9b1f71b105c",
    2450: "8034304cadd2f806fe56c8435004bbcc31342cda5e81a2107d057f10ef67776f",
    2550: "8c9d2a0cbf984d382bedb912c6dd5477f865d6f85e850042695601b383b31a2a",
    2650: "65ba0203dcc41db0bdc257ef807c40afc05466b05aa0d630270f7dc42f01f238",
    2750: "65a93c227735a6b4d14c7e37d931bc38ffa8a646e6a05295dab0a4cb3cdfb32a",
}


@contextmanager
def configuration(name):
    # The benchmark is single-threaded. Neither shipping arm needs patching.
    if name not in VERSIONS[__version__]:
        raise ValueError(f"{name} cannot run on {__version__}")
    with ExitStack() as stack:
        if name in FEATURES or name == "recovery":
            switches = evidence.Features(**{key: key == name for key in FEATURES})
            stack.enter_context(patch.object(evidence, "FEATURES", switches))
        if name in ("recovery", "combined"):
            # The published 0.3.0 wheel has no graph module. Import only for these experiments.
            from benchmarks.targeted_recovery import targeted_candidates

            stack.enter_context(patch.object(evidence, "_recovery_candidates", targeted_candidates))
        yield


def cases(row):
    policy, kwargs = prior.variant("evidence", row)
    for name in VERSIONS[__version__]:
        with configuration(name):
            # Cover optional and overflow requests. Fitting and recovery are deterministic.
            for cap in (None, 1):
                yield policy, kwargs, cap


def score_directory(directory):
    return directory / ("v030" if __version__ == "0.3.0" else "ablations")


def collect(directory, rows):
    cache = score_directory(directory)
    cache.mkdir(exist_ok=True)
    reuse = directory / "v030" if __version__ == "0.4.0" else None
    base.collect(cache, rows, cases, reuse=reuse)


def prepare_case(row, counter):
    text, goal, offsets = base.prepare(row)
    labels = row["supporting_facts"]
    gold = set(zip(labels["title"], labels["sent_id"], strict=True))
    assert gold and len(gold) == len(labels["title"])
    policy, kwargs = prior.variant("evidence", row)

    def run(method, engine, cap):
        result = engine.prune(text, goal=goal, max_output_tokens=cap, policy=policy, **kwargs)
        record = study.record(row, text, offsets, gold, method, cap, counter, result)
        rag = result.provenance["coverage"]["adaptive"]
        assert not record["below_two"]
        record["low_risk"] = rag.get("low_risk_cuts", 0)
        record["verification_calls"] = rag["verification_requests"]
        return record

    return run


def prune(directory, rows, client):
    results = []
    counter = base.ReaderCounter(client)
    cache = score_directory(directory)
    reference = {}
    if __version__ == "0.4.0":
        baseline = json.loads((directory / "pruned-0.3.0.json").read_bytes())
        reference = {(r["id"], r["budget"]): r for r in baseline}
        assert len(reference) == len(rows) * len(BUDGETS)
    for i, row in enumerate(rows):
        path = f"{i:03}.scores.json"
        run = prepare_case(row, counter)
        if reference:
            # Prove the ablation switches reproduce the wheel before crediting any effect.
            original = base.Replay(directory / "v030" / path, row)
            off = evidence.Features(**dict.fromkeys(FEATURES, False))
            with (
                patch.object(evidence, "FEATURES", off),
                Pruner(original, target=TargetProfile(counter)) as engine,
            ):
                for cap in BUDGETS:
                    check = run("baseline", engine, cap)
                    assert dict(check, version="0.3.0") == reference[row["id"], cap], (i, cap)
        replay = base.Replay(cache / path, row)
        with Pruner(replay, target=TargetProfile(counter)) as engine:
            for name in VERSIONS[__version__]:
                with configuration(name):
                    results.extend(run(name, engine, cap) for cap in BUDGETS)
        if i % 100 == 99:
            print(i + 1, "questions pruned", flush=True)
    return results


def compare(batch, *, intervals=False):
    groups = {
        name: [r for r in batch if r["method"] == name]
        for modes in VERSIONS.values()
        for name in modes
    }
    before = groups["baseline"]
    assert before and len({r["id"] for r in before}) == len(before)
    result = {"methods": {}, "vs_baseline": {}}
    for name, group in groups.items():
        stats = study.aggregate(group)
        stats.update(
            low_risk_cuts=sum(r["low_risk"] for r in group),
            verification_calls=sum(r["verification_calls"] for r in group),
        )
        result["methods"][name] = stats
        if name != "baseline":
            deltas = study.transitions(before, group, intervals=intervals)
            deltas["contexts_changed"] = sum(
                a["hash"] != b["hash"] for a, b in zip(before, group, strict=True)
            )
            # Distinguish reader changes despite both versions retaining all facts.
            complete = [
                (a, b)
                for a, b in zip(before, group, strict=True)
                if a["complete"] and b["complete"]
            ]
            deltas["f1_complete_both"] = dict(
                questions=len(complete),
                wins=sum(b["f1"] > a["f1"] for a, b in complete),
                losses=sum(b["f1"] < a["f1"] for a, b in complete),
            )
            result["vs_baseline"][name] = deltas
    return result


def summarize(directory):
    metrics = json.loads((directory / "metrics.json").read_bytes())
    rows = study.dataset(directory, PAGES)
    expected = {
        (row["id"], name, cap)
        for row in rows
        for methods in VERSIONS.values()
        for name in methods
        for cap in BUDGETS
    }
    assert len(metrics) == len(expected) == 28000
    assert {(r["id"], r["method"], r["budget"]) for r in metrics} == expected
    assert all(r["method"] in VERSIONS[r["version"]] for r in metrics)
    summary = dict(
        dataset="hotpotqa/hotpot_qa distractor validation rows 1850-2849",
        dataset_digest=base.digest(rows),
        questions=len(rows),
        versions=VERSIONS,
        pruner="Local Flash v1.3 BF16 isolated",
        reader="Qwen3.5-4B Q4_K_M",
        distinct_reader_inputs=len({r["hash"] for r in metrics}),
        bootstrap=dict(
            resamples=10000, seed=42, unit="question", interval="95% percentile, percentage points"
        ),
        results={},
    )
    for cap in BUDGETS:
        batch = [r for r in metrics if r["budget"] == cap]
        result = compare(batch, intervals=True)
        result["by_type"] = {
            kind: compare([r for r in batch if r["kind"] == kind])
            for kind in ("bridge", "comparison")
        }
        if cap is not None:
            excluded = {r["id"] for r in batch if r["tokens"] > cap}
            result["all_fit"] = compare([r for r in batch if r["id"] not in excluded])
        summary["results"]["unlimited" if cap is None else str(cap)] = result
        print(cap, "summarized", flush=True)
    (directory / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", "utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("collect", "prune", "evaluate", "summary"))
    parser.add_argument("--directory", type=Path, default=DIRECTORY)
    parser.add_argument("--port", type=int, default=8091)
    parser.add_argument("--baseline-only", action="store_true", help="Precompute baseline answers")
    args = parser.parse_args()
    directory = args.directory
    directory.mkdir(parents=True, exist_ok=True)
    if args.stage == "summary":
        summarize(directory)
        return
    rows = study.dataset(directory, PAGES)
    print(__version__, base.digest(rows), flush=True)
    if args.stage == "collect":
        collect(directory, rows)
        return

    import httpx

    profile = json.loads((base.ROOT / "local/qa-reader-profile.json").read_text("utf-8-sig"))
    model = profile["server"]["alias"]
    with httpx.Client(
        base_url=f"http://127.0.0.1:{args.port}", timeout=60, trust_env=False
    ) as client:
        assert client.get("/v1/models").json()["data"][0]["id"] == model
        if args.stage == "prune":
            results = prune(directory, rows, client)
            (directory / f"pruned-{__version__}.json").write_text(json.dumps(results), "utf8")
        else:
            base.evaluate(
                directory,
                rows,
                client,
                model,
                variants_by_version={"0.3.0": ("baseline",)} if args.baseline_only else VERSIONS,
                unpruned=False,
                budgets=BUDGETS,
            )


if __name__ == "__main__":
    main()
