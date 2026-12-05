"""Measure isolated native group sizes without changing semantic questions.

Stop other GPU model workers before running. One engine is loaded at a time.
Reports contain hashes/counts, not input text, outputs or question text.
"""

import argparse
import json
import os
import statistics
import subprocess
from functools import partial
from pathlib import Path

from benchmarks.legacy import NativeSlotsProvider
from benchmarks.legacy.native_slots import NativeSlots
from lessiswise import ExecutionLimits, Pruner, PruningPolicy
from lessiswise.models import DecisionResponse, ProviderUsage, text_hash, to_jsonable
from lessiswise.rendering import validate_mapping

from .passage_regressions import DATASETS, ROOT


def drift(reference, actual):
    """Compare every option, including argmax changes below deletion cutoffs."""
    if len(reference) != len(actual) or any(
        len(a) != len(b) for a, b in zip(reference, actual, strict=True)
    ):
        raise ValueError("Question distributions have different shapes.")
    differences = [
        abs(a - b)
        for old, new in zip(reference, actual, strict=True)
        for a, b in zip(old, new, strict=True)
    ]
    return {
        "values": len(differences),
        "sum_absolute": sum(differences),
        "max_absolute": max(differences, default=0.0),
        "argmax_changes": sum(
            max(range(len(a)), key=a.__getitem__) != max(range(len(b)), key=b.__getitem__)
            for a, b in zip(reference, actual, strict=True)
        ),
    }


def gpu_memory():
    """Windows process GPU counter snapshot, outside measured pruning time."""
    if os.name != "nt":
        return {"available": False, "reason": "Windows counters unavailable"}
    script = (
        "$ErrorActionPreference='Stop'; $items=@(Get-CimInstance "
        "Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory | "
        f"Where-Object Name -like 'pid_{os.getpid()}_*'); "
        "@{instances=$items.Count; dedicated_bytes=($items | "
        "Measure-Object DedicatedUsage -Sum).Sum; shared_bytes=($items | "
        "Measure-Object SharedUsage -Sum).Sum} | ConvertTo-Json -Compress"
    )
    try:
        result = subprocess.run(
            ["powershell", "-NoProfile", "-Command", script],
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
            creationflags=0x08000000,
        )
        value = json.loads(result.stdout)
        return {"available": value["instances"] > 0, **value}
    except OSError, subprocess.SubprocessError, ValueError:
        return {"available": False, "reason": "GPU counter query failed"}


class DirectProvider(NativeSlotsProvider):
    """Same app wire and scoring; exclude HTTP uniformly for all settings."""

    def __init__(self, native, cache, observed, comparisons, baseline, profile):
        super().__init__(
            model=profile["server"]["alias"],
            context_size=profile["server"]["context_size"],
            temperature=profile["model"]["readout_temperature"],
            choice_temperature=profile["model"]["choice_readout_temperature"],
        )
        self.native, self.cache, self.observed = native, cache, observed
        self.comparisons, self.baseline = comparisons, baseline

    def evaluate(self, request, *, timeout, max_response_bytes):
        wire, readouts = self._wire(request)
        vectors, tokens, evaluations = self.native.score(wire["context"], wire["questions"])
        fingerprint = text_hash(json.dumps(wire, sort_keys=True, ensure_ascii=False))
        if self.baseline:
            self.cache.setdefault(fingerprint, (wire, vectors))
        elif fingerprint in self.cache and fingerprint not in self.observed:
            self.comparisons.append(drift(self.cache[fingerprint][1], vectors))
            self.observed.add(fingerprint)
        return DecisionResponse(
            {name: vectors[slot][index] for name, slot, index in readouts},
            self.model,
            ProviderUsage(tokens, 0, model_evaluations=evaluations, decision_slots=len(vectors)),
        )


def cases():
    paths = [ROOT / f"benchmarks/datasets/{name}.jsonl" for name in DATASETS] + [
        ROOT / "benchmarks/datasets/passage-qa-evaluation-v1.jsonl",
        ROOT / "benchmarks/datasets/keep-passage-validation-v1.jsonl",
        ROOT / "benchmarks/datasets/detail-dense-cleanup-v1.jsonl",
        ROOT / "benchmarks/datasets/block-first-v1.jsonl",
    ]
    for path in paths:
        source = path.read_text(encoding="utf-8")
        for line in source.splitlines():
            if line.strip():
                yield (
                    json.loads(line),
                    {
                        "dataset": path.name,
                        "dataset_sha256": text_hash(source),
                        "contact_cleanup": path.stem in DATASETS,
                    },
                )


def run(text, strategy, contacts, provider):
    with Pruner(
        provider,
        policy=PruningPolicy.model_driven(
            shared_scoring=True,
            passage_strategy=strategy,
            remove_boilerplate=True,
            remove_contact_details=contacts,
            on_provider_error="raise",
        ),
        limits=ExecutionLimits(max_provider_requests=128, timeout_seconds=60, deadline_seconds=180),
    ) as pruner:
        result = pruner.prune(text)
    validate_mapping(text, result.text, result.source_map)
    return result, {
        "seconds": result.stats.elapsed_seconds,
        "status": result.status,
        "output_sha256": text_hash(result.text),
        "source_map_sha256": text_hash(json.dumps(to_jsonable(result.source_map), sort_keys=True)),
        "output_characters": len(result.text),
        "questions": sum(u.decision_slots or 0 for u in result.stats.usage),
        "input_tokens": sum(u.input_tokens or 0 for u in result.stats.usage),
        "decode_batches": sum(u.model_evaluations or 0 for u in result.stats.usage),
        "source_map_valid": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--profile", type=Path, default=ROOT / "benchmarks/legacy/decider-4b-shared-profile.json"
    )
    parser.add_argument("--input", type=Path, action="append", default=[])
    parser.add_argument("--groups", type=int, nargs="+", default=[8, 16, 32])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--skip-quality", action="store_true")
    parser.add_argument(
        "--strategies",
        nargs="+",
        choices=["guarded", "keep-veto", "block-first"],
        default=["guarded", "keep-veto", "block-first"],
    )
    args = parser.parse_args()
    if args.output.exists() or not 1 <= args.repeats <= 10:
        parser.error("Choose a new output path and 1..10 repeats.")
    if (
        args.groups[0] != 8
        or len(set(args.groups)) != len(args.groups)
        or any(not 1 <= g <= 32 for g in args.groups)
    ):
        parser.error("Use unique group sizes in 1..32, starting with the baseline 8.")
    profile = json.loads(args.profile.read_text(encoding="utf-8"))
    if profile["runtime"]["version"] != "b11669":
        parser.error("The benchmark requires the pinned b11669 ABI.")
    inputs = [p.read_text(encoding="utf-8") for p in args.input]
    report = {
        "scope": "One native model loaded at a time; group settings run sequentially. "
        "HTTP excluded equally. One full-input warmup per strategy/input is excluded. "
        "Within each group, strategy order alternates between measured repeats. "
        "Quality cases are known synthetic development/regression data. "
        "Score drift compares identical request wires, replaying missing baseline requests. "
        "Memory is a post-warmup process GPU counter snapshot, not measured peak VRAM. "
        "No source, output or question text is serialized. No deletion quota.",
        "runtime": profile["runtime"]["version"],
        "model_sha256": profile["model"]["sha256"],
        "context_size": profile["server"]["context_size"],
        "readout_temperature": profile["model"]["readout_temperature"],
        "choice_temperature": profile["model"]["choice_readout_temperature"],
        "groups": args.groups,
        "repeats": args.repeats,
        "rows": [],
        "quality": [],
        "memory": [],
        "drift": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save():
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    cache, expected = {}, {}
    for group in args.groups:
        engine = NativeSlots(
            ROOT / profile["runtime"]["directory"],
            ROOT / profile["model"]["path"],
            context_size=profile["server"]["context_size"],
            max_slots=profile["server"].get("max_slots", 256),
            parallel_questions=group,
        )
        observed, comparisons = set(), []

        provider = partial(
            DirectProvider, engine, cache, observed, comparisons, group == 8, profile
        )

        try:
            for index, text in enumerate(inputs):
                for strategy in args.strategies:
                    run(text, strategy, False, provider())
                if index == 0:
                    report["memory"].append({"group": group, **gpu_memory()})
                for repeat in range(args.repeats):
                    order = args.strategies if repeat % 2 == 0 else list(reversed(args.strategies))
                    for strategy in order:
                        _, row = run(text, strategy, False, provider())
                        report["rows"].append(
                            {
                                "group": group,
                                "input": index + 1,
                                "strategy": strategy,
                                "repeat": repeat + 1,
                                "source_sha256": text_hash(text),
                                **row,
                            }
                        )
                        save()
                        print(
                            group,
                            index + 1,
                            strategy,
                            repeat + 1,
                            round(row["seconds"], 3),
                            flush=True,
                        )
            if not args.skip_quality:
                for case, metadata in cases():
                    for strategy in args.strategies:
                        result, row = run(
                            case["text"], strategy, metadata["contact_cleanup"], provider()
                        )
                        key = (metadata["dataset"], case["id"], strategy)
                        identity = row["output_sha256"], row["source_map_sha256"]
                        if group == 8:
                            expected[key] = identity
                        report["quality"].append(
                            {
                                "group": group,
                                "id": case["id"],
                                "strategy": strategy,
                                "source_sha256": text_hash(case["text"]),
                                **metadata,
                                **row,
                                "baseline_output_equal": identity[0] == expected[key][0],
                                "baseline_map_equal": identity[1] == expected[key][1],
                                "missing_required": sum(
                                    p not in result.text for p in case["retain"]
                                ),
                                "missing_exact": sum(
                                    p not in result.text for p in case.get("exact", [])
                                ),
                            }
                        )
                    save()
                    print(group, metadata["dataset"], case["id"], flush=True)
            if group != 8:
                # Divergent decisions can issue different later requests. Replay
                # all missing baseline wires so their scores are still compared.
                replayed = 0
                for fingerprint, (wire, vectors) in cache.items():
                    if fingerprint not in observed:
                        actual, _, _ = engine.score(wire["context"], wire["questions"])
                        comparisons.append(drift(vectors, actual))
                        replayed += 1
                count = sum(d["values"] for d in comparisons)
                report["drift"].append(
                    {
                        "group": group,
                        "baseline_requests": len(cache),
                        "replayed": replayed,
                        "values": count,
                        "max_absolute": max((d["max_absolute"] for d in comparisons), default=0),
                        "mean_absolute": sum(d["sum_absolute"] for d in comparisons) / count
                        if count
                        else 0,
                        "argmax_changes": sum(d["argmax_changes"] for d in comparisons),
                    }
                )
                save()
        finally:
            engine.close()
    report["timing_summary"] = [
        {
            "group": group,
            "input": index + 1,
            "strategy": strategy,
            "median_seconds": statistics.median(
                r["seconds"]
                for r in report["rows"]
                if (r["group"], r["input"], r["strategy"]) == (group, index + 1, strategy)
            ),
            "output_stable": len(
                {
                    r["output_sha256"]
                    for r in report["rows"]
                    if (r["group"], r["input"], r["strategy"]) == (group, index + 1, strategy)
                }
            )
            == 1,
        }
        for group in args.groups
        for index in range(len(inputs))
        for strategy in args.strategies
    ]
    save()
    print(json.dumps(report["timing_summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
