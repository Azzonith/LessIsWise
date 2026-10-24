"""Opt-in live prompt selection on development data; evaluate frozen hold-out separately."""

import argparse
import hashlib
import json
import re
from pathlib import Path

from lesswise.models import DecisionRequest, Question
from lesswise.providers import LlamaCppProvider
from lesswise.social import SOCIAL_SCOPE_VERSION, social_candidate, social_profile

VARIANTS = {
    "plain": (
        "Is this passage only a greeting, thanks, or social pleasantry?",
        "Does this passage contain any concrete facts, technical details, requirements, "
        "or actionable requests?",
    ),
    "names": (
        "Is this passage only a greeting, thanks, or social pleasantry?",
        "Does this passage contain any names, identifiers, concrete facts, technical details, "
        "requirements, or actionable requests?",
    ),
    "explicit": (
        "Does this passage consist entirely of social pleasantries or empty filler?",
        "Does this passage state a fact, identify a person or organization, report an event, "
        "or make a request?",
    ),
}
LEGACY_SCOPE = re.compile(
    r"\b(?:hello|hi|hey|thanks?|thank\s+you|appreciate|"
    r"good\s+(?:morning|afternoon|evening)|hope|"
    r"nice\s+to\s+meet|pleasure\s+to\s+meet|lovely\s+to\s+meet|"
    r"(?:best|kind|warm)\s+(?:regards|wishes)|"
    r"(?:have|wishing)\b.{0,35}\b(?:day|afternoon|weekend))\b",
    re.IGNORECASE,
)


def in_scope(text, version):
    if version == "social-cues-v1":
        return bool(LEGACY_SCOPE.search(text))
    if version != SOCIAL_SCOPE_VERSION:
        raise ValueError("Unsupported scope version.")
    return social_candidate(text)


def read_rows(path):
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def measure(rows, delete_threshold, retain_threshold):
    removals = [
        row
        for row in rows
        if row["in_scope"]
        and row["filler"] >= delete_threshold
        and row["information"] <= retain_threshold
    ]
    true = sum(row["remove"] for row in removals)
    false = len(removals) - true
    total = sum(row["remove"] for row in rows)
    return {
        "cases": len(rows),
        "removable": total,
        "true_deletions": true,
        "false_deletions": false,
        "missed_deletions": total - true,
        "deletion_precision": true / len(removals) if removals else None,
        "deletion_recall": true / total if total else None,
        "false_deletion_ids": [row["id"] for row in removals if not row["remove"]],
        "deleted_ids": [row["id"] for row in removals],
    }


def score(provider, dataset, prompts, scope_version=SOCIAL_SCOPE_VERSION):
    rows = []
    for case in dataset:
        response = provider.evaluate(
            DecisionRequest(
                case["text"],
                (
                    Question("filler", case["id"], "filler", prompts[0]),
                    Question("information", case["id"], "information", prompts[1]),
                ),
            ),
            timeout=30,
            max_response_bytes=100000,
        )
        rows.append(
            case
            | {
                "in_scope": in_scope(case["text"], scope_version),
                "filler": response.answers["filler"],
                "information": response.answers["information"],
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("tune", "holdout", "confirmation", "pipeline"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--local-profile", type=Path, default=Path("local/llama-profile.json"))
    parser.add_argument(
        "--policy-profile",
        choices=("experimental-v1", "decider-social-v1"),
        default="decider-social-v1",
        help="Policy for end-to-end pipeline comparisons",
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    split = {
        "tune": "development",
        "holdout": "held-out",
        "confirmation": "confirmation",
        "pipeline": "confirmation",
    }[args.command]
    dataset_path = root / f"benchmarks/datasets/social-{split}.jsonl"
    dataset = read_rows(dataset_path)
    config = json.loads(args.local_profile.read_text(encoding="utf-8"))
    provider = LlamaCppProvider.from_profile(args.local_profile)
    report = {
        "split": split,
        "dataset_sha256": hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
        "model_sha256": config["model"]["sha256"],
        "synthetic": True,
        "scope_version": SOCIAL_SCOPE_VERSION,
    }
    try:
        if args.command == "tune":
            results = {}
            candidates = []
            for variant, prompts in VARIANTS.items():
                rows = score(provider, dataset, prompts)
                valid = []
                for delete in (0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.98):
                    for retain in (
                        0.005,
                        0.01,
                        0.015,
                        0.02,
                        0.03,
                        0.04,
                        0.05,
                        0.075,
                        0.1,
                        0.125,
                        0.15,
                    ):
                        metrics = measure(rows, delete, retain)
                        if metrics["false_deletions"] == 0:
                            valid.append(
                                (
                                    metrics["true_deletions"],
                                    delete - retain,
                                    delete,
                                    retain,
                                    metrics,
                                )
                            )
                best = max(valid, key=lambda x: x[:3])
                results[variant] = {
                    "delete_threshold": best[2],
                    "retain_threshold": best[3],
                    "metrics": best[4],
                    "rows": rows,
                }
                candidates.append((best[0], best[1], variant, best[2], best[3], best[4]))
                print(variant, best[2], best[3], best[4], flush=True)
            best = max(candidates, key=lambda x: x[:2])
            frozen = {
                "schema_version": 1,
                "id": "decider-social-v1",
                "scope": "social_only",
                "scope_version": SOCIAL_SCOPE_VERSION,
                "variant": best[2],
                "filler_question": VARIANTS[best[2]][0],
                "information_question": VARIANTS[best[2]][1],
                "delete_threshold": best[3],
                "retain_threshold": best[4],
                "temperature": provider.temperature,
                "model": provider.model,
                "model_sha256": config["model"]["sha256"],
                "development_dataset_sha256": report["dataset_sha256"],
                "development_metrics": best[5],
                "probabilities_calibrated": False,
            }
            with args.profile.open("x", encoding="utf-8") as stream:
                json.dump(frozen, stream, indent=2)
            report["variants"] = results
            report["selected"] = frozen
        elif args.command == "pipeline":
            from lesswise import Pruner, PruningPolicy

            frozen = json.loads(args.profile.read_text(encoding="utf-8"))
            recipe = social_profile()
            fields = (
                "filler_question",
                "information_question",
                "delete_threshold",
                "retain_threshold",
                "temperature",
                "model",
                "scope_version",
            )
            if any(recipe[key] != frozen[key] for key in fields):
                raise SystemExit("Packaged recipe differs from the frozen evaluation profile.")
            pipeline_rows = []
            policy = (
                PruningPolicy.social_cleanup(on_provider_error="raise")
                if args.policy_profile == "decider-social-v1"
                else PruningPolicy.preserve_facts(on_provider_error="raise")
            )
            with Pruner(provider, policy=policy) as pruner:
                for case in dataset:
                    result = pruner.prune(case["text"])
                    pipeline_rows.append(
                        {
                            "id": case["id"],
                            "remove": case["remove"],
                            "deleted": result.text != case["text"],
                            "status": result.status,
                            "input_chars": len(case["text"]),
                            "output_chars": len(result.text),
                            "provider_input_tokens": sum(
                                u.input_tokens or 0 for u in result.stats.usage
                            ),
                            "elapsed_seconds": result.stats.elapsed_seconds,
                        }
                    )
            report["metrics"] = {
                "cases": len(pipeline_rows),
                "true_deletions": sum(r["deleted"] and r["remove"] for r in pipeline_rows),
                "false_deletions": sum(r["deleted"] and not r["remove"] for r in pipeline_rows),
                "required_cases": sum(not r["remove"] for r in pipeline_rows),
                "required_cases_unchanged": sum(
                    not r["deleted"] and not r["remove"] for r in pipeline_rows
                ),
            }
            report["rows"] = pipeline_rows
            report["policy_profile"] = args.policy_profile
            print(json.dumps(report["metrics"], indent=2))
        else:
            frozen = json.loads(args.profile.read_text(encoding="utf-8"))
            if frozen["model_sha256"] != report["model_sha256"]:
                raise SystemExit("Frozen profile does not match the local model.")
            rows = score(
                provider,
                dataset,
                (frozen["filler_question"], frozen["information_question"]),
                scope_version=frozen.get("scope_version", "social-cues-v1"),
            )
            report["scope_version"] = frozen.get("scope_version", "social-cues-v1")
            metrics = measure(rows, frozen["delete_threshold"], frozen["retain_threshold"])
            report |= {
                "profile_sha256": hashlib.sha256(args.profile.read_bytes()).hexdigest(),
                "metrics": metrics,
                "rows": rows,
            }
            print(json.dumps(metrics, indent=2))
    finally:
        provider.close()
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
