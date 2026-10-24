"""Compare local checkpoints with one frozen policy and no threshold selection.

This is a small developer-authored smoke comparison, not a held-out estimate
of production accuracy. Optional real-input reports omit source text.
"""

import argparse
import json
from pathlib import Path

from lesswise import ExecutionLimits, Pruner, PruningPolicy
from lesswise.models import text_hash
from lesswise.providers import LlamaCppProvider
from lesswise.rendering import validate_mapping

ROOT = Path(__file__).resolve().parents[1]


def compare(profiles: list[Path], dataset: Path, inputs: list[Path]) -> dict:
    cases = [json.loads(line) for line in dataset.read_text(encoding="utf-8").splitlines() if line]
    documents = [
        (case["id"], "\n\n".join(p["text"] for p in case["passages"]), case) for case in cases
    ]
    for index, path in enumerate(inputs):
        with path.open(encoding="utf-8", newline="") as source:
            documents.append((f"real-input-{index + 1}", source.read(), None))
    results = []
    for profile in profiles:
        config = json.loads(profile.read_text(encoding="utf-8"))
        rows = []
        with Pruner(
            LlamaCppProvider.from_profile(profile),
            policy=PruningPolicy.model_driven(on_provider_error="raise"),
            limits=ExecutionLimits(
                max_provider_requests=64, timeout_seconds=60, deadline_seconds=180
            ),
        ) as pruner:
            pruner.provider.check()
            for case_id, text, case in documents:
                result = pruner.prune(text)
                validate_mapping(text, result.text, result.source_map)
                row = {
                    "id": case_id,
                    "kind": case["kind"] if case else "unlabelled_real_input",
                    "source_sha256": text_hash(text),
                    "status": str(result.status),
                    "reason": result.reason,
                    "elapsed_seconds": result.stats.elapsed_seconds,
                    "character_reduction": result.stats.character_reduction,
                    "input_characters": len(text),
                    "output_characters": len(result.text),
                    "scored_passages": len(result.decisions),
                    "removed_passages": sum(not d.keep for d in result.decisions),
                    "decisions": [
                        {
                            "start": d.source.start,
                            "end": d.source.end,
                            "keep": d.keep,
                            "scores": dict(d.probabilities),
                        }
                        for d in result.decisions
                    ],
                }
                if case:
                    row["expected_removals"] = sum(p["remove"] for p in case["passages"])
                    row["correct_removals"] = sum(
                        p["remove"] and p["text"] not in result.text for p in case["passages"]
                    )
                    row["required_passages"] = sum(not p["remove"] for p in case["passages"])
                    row["false_deletions"] = sum(
                        not p["remove"] and p["text"] not in result.text for p in case["passages"]
                    )
                rows.append(row)
                print(
                    f"{pruner.provider.model}: {case_id}: {row['removed_passages']} removed, "
                    f"{row['elapsed_seconds']:.2f}s",
                    flush=True,
                )
        labelled = [row for row in rows if "expected_removals" in row]
        results.append(
            {
                "model": config["server"]["alias"],
                "revision": config["model"]["revision"],
                "sha256": config["model"]["sha256"],
                "prompt_format": config["model"]["prompt_format"],
                "readout_temperature": config["model"]["readout_temperature"],
                "summary": {
                    key: sum(row[key] for row in labelled)
                    for key in (
                        "expected_removals",
                        "correct_removals",
                        "required_passages",
                        "false_deletions",
                    )
                },
                "cases": rows,
            }
        )
    return {
        "schema_version": 1,
        "policy": "model-v1",
        "delete_threshold": 0.5,
        "retain_threshold": 0.5,
        "scope_rules": False,
        "dataset_sha256": text_hash(dataset.read_text(encoding="utf-8")),
        "limits": "Small developer-authored smoke set; no downstream answer-quality evaluation.",
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, action="append")
    parser.add_argument(
        "--dataset", type=Path, default=ROOT / "benchmarks/datasets/model-comparison-v1.jsonl"
    )
    parser.add_argument("--input", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file; existing results are not overwritten.")
    profiles = args.profile or [
        ROOT / "local/llama-profile.json",
        ROOT / "local/decider-4b-profile.json",
    ]
    result = compare(profiles, args.dataset, args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as destination:
        json.dump(result, destination, indent=2)
        destination.write("\n")
    for model in result["results"]:
        print(model["model"], json.dumps(model["summary"]))


if __name__ == "__main__":
    main()
