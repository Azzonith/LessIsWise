"""Live passage-only regression sweep; source-word coverage measures filler removal."""

import argparse
import json
from pathlib import Path

from benchmarks.legacy import NativeSlotsProvider
from lessiswise import ExecutionLimits, Pruner, PruningPolicy
from lessiswise.models import text_hash
from lessiswise.rendering import validate_mapping
from lessiswise.word_pruning import WORDS

from .word_eval import remaining_target_words

ROOT = Path(__file__).resolve().parents[1]
DATASETS = (
    "compound-asides-v1",
    "contact-footer-scope-v1",
    "contact-mixed-smoke-v1",
    "contact-policy-v1",
    "shared-fresh-smoke-v1",
    "span-contribution-v1",
    "staged-final-smoke-v1",
    "word-operational-v3",
    "word-roles-fresh-v3",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", action="append", type=Path)
    parser.add_argument(
        "--profile", type=Path, default=ROOT / "benchmarks/legacy/decider-4b-shared-profile.json"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file; existing results are not overwritten")
    datasets = args.dataset or [ROOT / f"benchmarks/datasets/{name}.jsonl" for name in DATASETS]
    policy = PruningPolicy.model_driven(
        shared_scoring=True,
        remove_boilerplate=True,
        remove_contact_details=True,
        on_provider_error="raise",
    )
    rows = []
    with Pruner(
        NativeSlotsProvider.from_profile(args.profile),
        policy=policy,
        limits=ExecutionLimits(max_provider_requests=128, timeout_seconds=60, deadline_seconds=180),
    ) as pruner:
        for dataset in datasets:
            for line in dataset.read_text(encoding="utf-8").splitlines():
                if not line:
                    continue
                case = json.loads(line)
                result = pruner.prune(case["text"])
                validate_mapping(case["text"], result.text, result.source_map)
                filler_words = sum(len(WORDS.findall(phrase)) for phrase in case["remove"])
                remaining = sum(
                    remaining_target_words(case["text"], phrase, result.source_map)
                    for phrase in case["remove"]
                )
                missing = [phrase for phrase in case["retain"] if phrase not in result.text]
                rows.append(
                    {
                        "dataset": dataset.name,
                        "dataset_sha256": text_hash(dataset.read_text(encoding="utf-8")),
                        "id": case["id"],
                        "text": result.text,
                        "status": str(result.status),
                        "reason": result.reason,
                        "filler_words": filler_words,
                        "removed_filler_words": filler_words - remaining,
                        "missing_required_fragments": missing,
                        "unremoved_required_targets": [
                            phrase
                            for phrase in case.get("must_remove", [])
                            if remaining_target_words(case["text"], phrase, result.source_map)
                        ],
                        "elapsed_seconds": result.stats.elapsed_seconds,
                    }
                )
                print(
                    f"{dataset.stem}/{case['id']}: {filler_words - remaining}/{filler_words} "
                    f"filler words removed; {len(missing)} missing fragments",
                    flush=True,
                )
    report = {
        "scope": "Known synthetic development/regression sets, not held-out quality evidence.",
        "prompt_version": policy.prompt_version,
        "profile": json.loads(args.profile.read_text(encoding="utf-8")),
        "cleanup": {"boilerplate": True, "redundant_contacts": True},
        "summary": {
            "cases": len(rows),
            "required_fragment_misses": sum(len(r["missing_required_fragments"]) for r in rows),
            "cases_with_missing_fragments": sum(
                bool(r["missing_required_fragments"]) for r in rows
            ),
            "filler_words": sum(r["filler_words"] for r in rows),
            "removed_filler_words": sum(r["removed_filler_words"] for r in rows),
            "unremoved_required_targets": sum(len(r["unremoved_required_targets"]) for r in rows),
        },
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as destination:
        json.dump(report, destination, indent=2, ensure_ascii=False)
        destination.write("\n")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
