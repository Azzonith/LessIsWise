"""Current-model hierarchy comparison. Real-message pilot is deliberately deferred."""

import argparse
import json
import statistics
from pathlib import Path

from benchmarks.legacy import NativeSlotsProvider
from lessiswise import ExecutionLimits, Pruner, PruningPolicy
from lessiswise.models import text_hash, to_jsonable
from lessiswise.rendering import validate_mapping
from lessiswise.word_pruning import WORDS

from .passage_regressions import DATASETS, ROOT
from .word_eval import remaining_target_words


def run(text, strategy, contacts):
    with Pruner(
        NativeSlotsProvider.from_profile(ROOT / "benchmarks/legacy/decider-4b-shared-profile.json"),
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
    audit = result.provenance.get("word_pruning", {})
    blocks = audit.get("block_pruning", {})
    return result, {
        "strategy": strategy,
        "seconds": result.stats.elapsed_seconds,
        "output_characters": len(result.text),
        "output_sha256": text_hash(result.text),
        "questions": sum(u.decision_slots or 0 for u in result.stats.usage),
        "input_tokens": sum(u.input_tokens or 0 for u in result.stats.usage),
        "requests": result.stats.attempts,
        "source_map_valid": True,
        "blocks": blocks.get("block_count"),
        "refined_blocks": blocks.get("refined_blocks"),
        "refinement_passages": blocks.get("refinement_passages"),
        "refinement_skip_reason": blocks.get("refinement_skip_reason"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--input", type=Path)
    parser.add_argument(
        "--strategies",
        nargs="+",
        choices=["guarded", "keep-veto", "block-first"],
        default=["guarded", "block-first"],
    )
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    report = {
        "scope": "Known synthetic regression/development cases and structural hierarchy cases. "
        "Not a real-message pilot or held-out semantic proof. No target removal ratio. "
        "Native Decider 4B Q4, b11669 Vulkan via the loopback worker. Source/output excluded.",
        "rows": rows,
    }

    def save():
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.input:
        source = args.input.read_text(encoding="utf-8")
        report.update(
            source_sha256=text_hash(source),
            source_characters=len(source),
            warmups="one full-input warmup per strategy, excluded",
        )
        for strategy in args.strategies:
            run(source, strategy, False)
        for repeat in range(args.repeats):
            order = args.strategies if repeat % 2 == 0 else list(reversed(args.strategies))
            for strategy in order:
                result, row = run(source, strategy, False)
                rows.append({**row, "repeat": repeat + 1})
                stem = ROOT / f"benchmark-results/{args.output.stem}-{strategy}"
                stem.with_suffix(".md").write_text(result.text, encoding="utf-8", newline="")
                Path(str(stem) + "-map.json").write_text(
                    json.dumps(to_jsonable(result.source_map), indent=2), encoding="utf-8"
                )
                Path(str(stem) + "-audit.json").write_text(
                    json.dumps(to_jsonable(result.provenance["word_pruning"]), indent=2),
                    encoding="utf-8",
                )
                save()
                print(strategy, repeat + 1, round(row["seconds"], 3), row["questions"], flush=True)
        report["summary"] = [
            {
                "strategy": strategy,
                "median_seconds": statistics.median(
                    r["seconds"] for r in rows if r["strategy"] == strategy
                ),
                "output_stable": len(
                    {r["output_sha256"] for r in rows if r["strategy"] == strategy}
                )
                == 1,
                "questions": [r["questions"] for r in rows if r["strategy"] == strategy],
                "input_tokens": [r["input_tokens"] for r in rows if r["strategy"] == strategy],
            }
            for strategy in args.strategies
        ]
    else:
        paths = [ROOT / f"benchmarks/datasets/{name}.jsonl" for name in DATASETS] + [
            ROOT / "benchmarks/datasets/passage-qa-evaluation-v1.jsonl",
            ROOT / "benchmarks/datasets/keep-passage-validation-v1.jsonl",
            ROOT / "benchmarks/datasets/detail-dense-cleanup-v1.jsonl",
            ROOT / "benchmarks/datasets/block-first-v1.jsonl",
        ]
        for strategy in args.strategies:
            run("Hello! Server R6 fails. Please investigate. Thank you.", strategy, False)
        for path in paths:
            data = path.read_text(encoding="utf-8")
            contacts = path.stem in DATASETS
            for line in data.splitlines():
                if not line:
                    continue
                case = json.loads(line)
                for strategy in args.strategies:
                    result, row = run(case["text"], strategy, contacts)
                    filler = sum(len(WORDS.findall(p)) for p in case.get("remove", []))
                    remaining = sum(
                        remaining_target_words(case["text"], p, result.source_map)
                        for p in case.get("remove", [])
                    )
                    rows.append(
                        {
                            **row,
                            "id": case["id"],
                            "dataset": path.name,
                            "dataset_sha256": text_hash(data),
                            "contact_cleanup": contacts,
                            "missing_required": [p for p in case["retain"] if p not in result.text],
                            "missing_exact": [
                                p for p in case.get("exact", []) if p not in result.text
                            ],
                            "filler_words": filler,
                            "removed_filler_words": filler - remaining,
                        }
                    )
                    save()
                    print(
                        strategy,
                        path.stem,
                        case["id"],
                        "misses",
                        len(rows[-1]["missing_required"]) + len(rows[-1]["missing_exact"]),
                        flush=True,
                    )
        report["summary"] = [
            {
                "strategy": strategy,
                "cases": len([r for r in rows if r["strategy"] == strategy]),
                "required_fragment_misses": sum(
                    len(r["missing_required"]) for r in rows if r["strategy"] == strategy
                ),
                "exact_fragment_misses": sum(
                    len(r["missing_exact"]) for r in rows if r["strategy"] == strategy
                ),
                "filler_words": sum(r["filler_words"] for r in rows if r["strategy"] == strategy),
                "removed_filler_words": sum(
                    r["removed_filler_words"] for r in rows if r["strategy"] == strategy
                ),
            }
            for strategy in args.strategies
        ]
    save()
    print(json.dumps(report["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
