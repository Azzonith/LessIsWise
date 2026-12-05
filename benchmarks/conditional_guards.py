"""Compare conditional guards with the unchanged full-question reference schedule."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

from benchmarks.legacy import NativeSlotsProvider
from lessiswise import ExecutionLimits, Pruner, PruningPolicy
from lessiswise.models import text_hash
from lessiswise.rendering import validate_mapping
from lessiswise.staged_pruning import initial_role_policy, material_requests, role_questions
from lessiswise.word_pruning import edit_requests

from .passage_regressions import DATASETS, ROOT


class FullSchedulePruner(Pruner):
    """Benchmark reference only: all three judgments for every eligible span."""

    def plan(self, text, **kwargs):
        plan = super().plan(text, **kwargs)
        if plan.skip_reason:
            return plan
        entries = {}
        for request in plan.requests:
            entries.update((e["id"], e) for e in json.loads(request.state)["edits"])
        policy = kwargs.get("policy") or self.policy
        goal = kwargs.get("goal")
        requests, estimates = edit_requests(
            text,
            list(entries.values()),
            self.provider,
            initial_role_policy(policy),
            goal,
            question_factory=role_questions,
        )
        final, final_estimates = material_requests(text, text, self.provider, policy, goal)
        return replace(
            plan,
            requests=requests,
            estimated_input_tokens=estimates,
            reserved_requests=len(final),
            reserved_input_tokens=sum(final_estimates),
            reserved_output_tokens=sum(len(r.questions) * 64 for r in final),
        )


def run(text, reference):
    kind = FullSchedulePruner if reference else Pruner
    with kind(
        NativeSlotsProvider.from_profile("benchmarks/legacy/decider-4b-shared-profile.json"),
        policy=PruningPolicy.model_driven(
            shared_scoring=True,
            remove_boilerplate=True,
            remove_contact_details=True,
            on_provider_error="raise",
        ),
        limits=ExecutionLimits(max_provider_requests=128, timeout_seconds=60, deadline_seconds=180),
    ) as cleaner:
        result = cleaner.prune(text)
    validate_mapping(text, result.text, result.source_map)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, action="append")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output; existing reports are not overwritten.")
    datasets = args.dataset or [ROOT / f"benchmarks/datasets/{name}.jsonl" for name in DATASETS]
    rows = []
    report = {
        "scope": "Paired live full/conditional schedule comparison on known synthetic regressions. "
        "Both use identical prompts, thresholds, runtime, and model. Not held-out safety evidence. "
        "Full reference planning includes reconstruction overhead; "
        "use the runtime profiler for latency.",
        "cleanup": {"boilerplate": True, "contacts": True},
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for dataset in datasets:
        dataset_text = dataset.read_text(encoding="utf-8")
        for line in dataset_text.splitlines():
            if not line:
                continue
            case = json.loads(line)
            reference = run(case["text"], True)
            conditional = run(case["text"], False)
            row = {
                "dataset": dataset.name,
                "dataset_sha256": text_hash(dataset_text),
                "id": case["id"],
                "source_sha256": text_hash(case["text"]),
                "same_output": reference.text == conditional.text,
                "same_source_map": reference.source_map == conditional.source_map,
                "reference_output_sha256": text_hash(reference.text),
                "conditional_output_sha256": text_hash(conditional.text),
                "reference_missing_required": sum(p not in reference.text for p in case["retain"]),
                "conditional_missing_required": sum(
                    p not in conditional.text for p in case["retain"]
                ),
                "reference_slots": sum(u.decision_slots or 0 for u in reference.stats.usage),
                "conditional_slots": sum(u.decision_slots or 0 for u in conditional.stats.usage),
                "reference_seconds": reference.stats.elapsed_seconds,
                "conditional_seconds": conditional.stats.elapsed_seconds,
            }
            rows.append(row)
            args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(f"{dataset.stem}/{case['id']}: parity={row['same_output']}", flush=True)
    report["summary"] = {
        "cases": len(rows),
        "output_mismatches": sum(not r["same_output"] for r in rows),
        "source_map_mismatches": sum(not r["same_source_map"] for r in rows),
        "reference_required_fragment_misses": sum(r["reference_missing_required"] for r in rows),
        "conditional_required_fragment_misses": sum(
            r["conditional_missing_required"] for r in rows
        ),
        "reference_slots": sum(r["reference_slots"] for r in rows),
        "conditional_slots": sum(r["conditional_slots"] for r in rows),
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"]), flush=True)


if __name__ == "__main__":
    main()
