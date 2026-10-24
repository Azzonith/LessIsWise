"""Selection benchmark scaffold. Fixture runs are engineering smoke checks only."""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from typing import Any

from lesswise import Pruner, PruningPolicy
from lesswise.models import text_hash
from lesswise.providers import (
    FixtureProvider,
    JevProvider,
    LlamaCppProvider,
    OpenAIDecisionsProvider,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, default=Path(__file__).parent / "datasets/smoke.jsonl"
    )
    parser.add_argument(
        "--provider", choices=("fixture", "jev", "openai", "local"), default="fixture"
    )
    parser.add_argument("--local-profile", type=Path)
    parser.add_argument("--model")
    parser.add_argument("--endpoint")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows: list[dict[str, Any]] = []
    for line in args.dataset.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        case = json.loads(line)
        if args.provider == "fixture":
            provider: Any = FixtureProvider(case["scores"], source_sha256=text_hash(case["text"]))
        elif args.provider == "jev":
            provider = JevProvider.from_env(model=args.model or "jev-1.13.0", url=args.endpoint)
        elif args.provider == "local":
            options = {}
            if args.model is not None:
                options["model"] = args.model
            if args.endpoint is not None:
                options["base_url"] = args.endpoint
            provider = (
                LlamaCppProvider.from_profile(args.local_profile, **options)
                if args.local_profile is not None
                else LlamaCppProvider(**options)
            )
        else:
            provider = OpenAIDecisionsProvider.from_env(
                model=args.model or "gpt-6-luna", url=args.endpoint
            )
        with Pruner(
            provider, policy=PruningPolicy(mode=case.get("mode", "preserve_facts"))
        ) as pruner:
            result = pruner.prune(case["text"], goal=case.get("goal"))
        required = case.get("required", [])
        rows.append(
            {
                "id": case["id"],
                "status": result.status,
                "baseline_chars": len(case["text"]),
                "selected_chars": len(result.text),
                "required_spans": len(required),
                "required_spans_retained": sum(part in result.text for part in required),
                "result": result.to_dict(include_text=False),
            }
        )
    summary = {
        "schema_version": 1,
        "evaluation_kind": "fixture_smoke" if args.provider == "fixture" else "selection_only",
        "timestamp": datetime.now(UTC).isoformat(),
        "provider": args.provider,
        "cases": len(rows),
        "mean_character_reduction": mean(
            1 - row["selected_chars"] / row["baseline_chars"] if row["baseline_chars"] else 0
            for row in rows
        )
        if rows
        else 0,
        "downstream_accuracy": None,
        "limitations": [
            "Synthetic smoke cases; not a representative semantic benchmark.",
            "No downstream reader, statistical quality gate, or speed claim.",
        ]
        + (
            ["Fixture scores are authored decisions, not model predictions."]
            if args.provider == "fixture"
            else []
        ),
        "rows": rows,
    }
    with args.output.open("x", encoding="utf-8", newline="") as file:
        json.dump(summary, file, indent=2)
        file.write("\n")
    print(f"{len(rows)} cases; {summary['evaluation_kind']}; written to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
