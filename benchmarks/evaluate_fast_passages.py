"""Live checks of the integrated faster path, with matching policy labels per dataset."""

import argparse
import json
from pathlib import Path

from benchmarks.legacy import NativeSlotsProvider
from lessiswise import ExecutionLimits, Pruner, PruningPolicy
from lessiswise.models import text_hash
from lessiswise.rendering import validate_mapping
from lessiswise.word_pruning import WORDS

from .passage_regressions import DATASETS, ROOT
from .word_eval import remaining_target_words


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output.")
    datasets = [ROOT / f"benchmarks/datasets/{name}.jsonl" for name in DATASETS] + [
        ROOT / "benchmarks/datasets/passage-qa-evaluation-v1.jsonl",
        ROOT / "benchmarks/datasets/keep-passage-validation-v1.jsonl",
    ]
    rows = []
    report = {
        "scope": "Integrated keep-score/veto path with reference-aware clause grouping. "
        "Known synthetic development/regression cases; not held-out safety evidence. "
        "Contact cleanup is enabled for legacy regressions and disabled for both evaluation sets "
        "to match their labels. Output text is excluded; source maps are validated.",
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for dataset in datasets:
        data = dataset.read_text(encoding="utf-8")
        contacts = dataset.stem in DATASETS
        with Pruner(
            NativeSlotsProvider.from_profile("benchmarks/legacy/decider-4b-shared-profile.json"),
            policy=PruningPolicy.model_driven(
                shared_scoring=True,
                passage_strategy="keep-veto",
                remove_boilerplate=True,
                remove_contact_details=contacts,
                on_provider_error="raise",
            ),
            limits=ExecutionLimits(
                max_provider_requests=128, timeout_seconds=60, deadline_seconds=180
            ),
        ) as cleaner:
            for line in data.splitlines():
                if not line:
                    continue
                case = json.loads(line)
                result = cleaner.prune(case["text"])
                validate_mapping(case["text"], result.text, result.source_map)
                filler = sum(len(WORDS.findall(p)) for p in case.get("remove", []))
                remaining = sum(
                    remaining_target_words(case["text"], p, result.source_map)
                    for p in case.get("remove", [])
                )
                row = {
                    "dataset": dataset.name,
                    "dataset_sha256": text_hash(data),
                    "id": case["id"],
                    "contact_cleanup": contacts,
                    "output_sha256": text_hash(result.text),
                    "missing_required": [p for p in case["retain"] if p not in result.text],
                    "missing_exact": [p for p in case.get("exact", []) if p not in result.text],
                    "filler_words": filler,
                    "removed_filler_words": filler - remaining,
                    "seconds": result.stats.elapsed_seconds,
                    "slots": sum(u.decision_slots or 0 for u in result.stats.usage),
                    "source_map_valid": True,
                }
                rows.append(row)
                args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
                print(
                    f"{dataset.stem}/{case['id']}: missing={len(row['missing_required'])}",
                    flush=True,
                )
    report["summary"] = {
        "cases": len(rows),
        "required_fragment_misses": sum(len(r["missing_required"]) for r in rows),
        "exact_fragment_misses": sum(len(r["missing_exact"]) for r in rows),
        "filler_words": sum(r["filler_words"] for r in rows),
        "removed_filler_words": sum(r["removed_filler_words"] for r in rows),
        "slots": sum(r["slots"] for r in rows),
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"]), flush=True)


if __name__ == "__main__":
    main()
