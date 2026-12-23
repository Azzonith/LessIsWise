"""Paired v0.5.0 and v0.6.0 transfer runs. No ablation switches in the package."""

import argparse
import json
import os
from dataclasses import asdict
from time import perf_counter

from lessiswise import Pruner, TargetProfile, TiktokenCounter, __version__
from lessiswise.models import DecisionResponse, ProviderUsage

from . import run, transfer

BUDGETS = {"unlimited": 4, "75": 3, "50": 2, "25": 1}


def cap_for(tokens, budget):
    return None if budget == "unlimited" else max(1, tokens * BUDGETS[budget] // 4)


def read_case(arm, case, *, study=transfer):
    path = study.ROOT / arm / (case.fingerprint + ".json")
    data = json.loads(path.read_bytes())
    if data["case"] != case.fingerprint or data["suite"] != study.EXPECTED or data["arm"] != arm:
        raise ValueError(f"{path}: wrong case, sample or arm")
    return data


def invoke(engine, provider, case, mode, budget, counter, tokens):
    cap = cap_for(tokens, budget)
    provider.work = 0
    start = perf_counter()
    result = engine.prune(
        case.text,
        goal=case.goal if mode == "goal" else None,
        source_ids=case.sources if mode == "goal" and case.sources else None,
        max_output_tokens=cap,
    )
    elapsed = perf_counter() - start
    r = run.record(case, mode, cap, counter, result)
    r.update(budget=budget, provider_ms=round(provider.work * 1000, 3))
    r["planner_ms"] = round((elapsed - result.stats.provider_seconds) * 1000, 3)
    coverage = result.provenance.get("coverage", {})
    r["clipped"] = bool(coverage.get("clause_parent"))
    r["constraint"] = coverage.get("budget_constraint")
    r["dependencies"] = sum(d.reason == "local_dependency" for d in result.decisions)
    if r["status"] not in ("pruned", "unchanged") or not r["assessed"]:
        raise ValueError(
            (case.key, case.domain, mode, budget, r["status"], r["reason"], result.warnings)
        )
    if cap and (r["tokens"] <= cap) != result.provenance["budget_pruning"]["budget_met"]:
        raise ValueError("Inconsistent reported budget")
    return result, r


def restore(provider, previous):
    if previous["model"] != provider.model:
        raise ValueError("Mismatched paired request cache")
    for key, (item, seconds) in previous["requests"].items():
        response = DecisionResponse(item["answers"], item["model"], ProviderUsage(**item["usage"]))
        provider.cache[key] = (response, seconds)


def evaluate_case(engine, provider, case, counter, tokens, previous):
    results = []
    controls = []
    for mode in ("goal", "cleanup"):
        for budget in BUDGETS:
            _, record = invoke(engine, provider, case, mode, budget, counter, tokens)
            results.append(record)
    if previous:
        from functools import partial

        from .transfer_controls import evaluate

        for base in previous["results"]:
            if base["mode"] == "goal":
                trial = partial(
                    invoke, engine, provider, case, "goal", base["budget"], counter, tokens
                )
                controls.extend(evaluate(case, base, trial, counter))
    return results, controls


def collect(arm, *, study=transfer):
    version = "0.5.0" if arm == "baseline" else "0.6.0"
    if __version__ != version:
        raise ValueError(f"Expected {version}, imported {__version__}")
    import torch

    cases = study.suite()
    config = json.loads((run.ROOT / "local/flash-v13-profile.json").read_text("utf-8-sig"))
    device = config["runtime"]["device"]
    if getattr(torch.cuda.get_device_properties(device), "gcnArchName", "").startswith("gfx1201"):
        os.environ.setdefault("FLA_CONFIG_DIR", str(run.ROOT / "local/flash-fla-gfx1201"))
        os.environ.setdefault("FLA_CACHE_MODE", "default")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    counter = TiktokenCounter("o200k_base")
    model = run.FlashV13Isolated.from_checkpoint(
        (run.ROOT / config["model"]["path"]).parent, device=device
    )
    out = study.ROOT / arm
    out.mkdir(exist_ok=True)
    try:
        provider = run.PairedFlash.for_cleanup(model)
        print(torch.cuda.get_device_name(device), provider.model, version, flush=True)
        with Pruner(provider, target=TargetProfile(counter)) as engine:
            start = perf_counter()
            for i, case in enumerate(cases, 1):
                path = out / (case.fingerprint + ".json")
                if path.exists():
                    read_case(arm, case, study=study)
                    continue
                provider.cache = {}
                previous = None
                if arm != "baseline":
                    previous = read_case("baseline", case, study=study)
                    restore(provider, previous)
                initial = set(provider.cache)
                tokens = counter.count(case.text)
                data = dict(
                    version=version,
                    model=provider.model,
                    case=case.fingerprint,
                    arm=arm,
                    suite=study.EXPECTED,
                    input_tokens=tokens,
                    domain=case.domain,
                    results=[],
                )
                data["results"], data["controls"] = evaluate_case(
                    engine, provider, case, counter, tokens, previous if study is transfer else None
                )
                data["requests"] = {
                    k: (asdict(r), s) for k, (r, s) in provider.cache.items() if k not in initial
                }
                run.save(path, data)
                print(
                    i,
                    case.domain,
                    len(data["requests"]),
                    round(perf_counter() - start, 1),
                    flush=True,
                )
    finally:
        model.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=["baseline", "candidate"])
    parser.add_argument(
        "--holdout", action="store_true", help="Run the independent two-version comparison."
    )
    args = parser.parse_args()
    if args.holdout:
        from . import holdout

        collect(args.arm, study=holdout)
    else:
        collect(args.arm)
