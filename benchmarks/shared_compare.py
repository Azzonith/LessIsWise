"""Paired warm-runtime comparison; private source is never written into the report."""

import argparse
import json
import statistics
import sys
from pathlib import Path

from benchmarks.legacy import LlamaCppProvider, NativeSlotsProvider
from lessiswise import ExecutionLimits, Pruner, PruningPolicy
from lessiswise.models import text_hash
from lessiswise.rendering import validate_mapping


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Read UTF-8 file; omit to read standard input")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.output.exists() or not 1 <= args.repeats <= 10:
        parser.error("Choose a new output file and 1..10 repeats.")
    text = args.input.read_text(encoding="utf-8") if args.input else sys.stdin.read()
    rows = []
    for repeat in range(args.repeats):
        for words in (False, True):
            # Alternate execution order, keeping both models loaded and input fixed.
            for shared in (False, True) if repeat % 2 == 0 else (True, False):
                kind = NativeSlotsProvider if shared else LlamaCppProvider
                profile = (
                    "benchmarks/legacy/decider-4b-shared-profile.json"
                    if shared
                    else "benchmarks/legacy/decider-4b-profile.json"
                )
                factory = PruningPolicy.word_pruning if words else PruningPolicy.model_driven
                with Pruner(
                    kind.from_profile(profile),
                    policy=factory(
                        shared_scoring=shared,
                        remove_boilerplate=True,
                        remove_contact_details=True,
                        on_provider_error="raise",
                    ),
                    limits=ExecutionLimits(
                        max_provider_requests=128, timeout_seconds=60, deadline_seconds=180
                    ),
                ) as pruner:
                    result = pruner.prune(text)
                validate_mapping(text, result.text, result.source_map)
                rows.append(
                    {
                        "repeat": repeat + 1,
                        "backend": "shared" if shared else "legacy",
                        "mode": "words" if words else "passages",
                        "seconds": result.stats.elapsed_seconds,
                        "input_tokens": sum(u.input_tokens or 0 for u in result.stats.usage),
                        "model_evaluations": sum(
                            u.model_evaluations or 0 for u in result.stats.usage
                        )
                        if shared
                        else None,
                        "completion_prompts": sum(u.output_tokens or 0 for u in result.stats.usage)
                        if not shared
                        else None,
                        "requests": result.stats.attempts,
                        "output_sha256": text_hash(result.text),
                        "output_characters": len(result.text),
                        "status": result.status,
                    }
                )
                print(
                    f"{repeat + 1} {'shared' if shared else 'legacy'} "
                    f"{'words' if words else 'passages'}: "
                    f"{result.stats.elapsed_seconds:.3f}s",
                    flush=True,
                )
    summary = []
    for words in (False, True):
        mode = "words" if words else "passages"
        for backend in ("legacy", "shared"):
            group = [r for r in rows if r["mode"] == mode and r["backend"] == backend]
            summary.append(
                {
                    "mode": mode,
                    "backend": backend,
                    "median_seconds": statistics.median(r["seconds"] for r in group),
                    "median_input_tokens": statistics.median(r["input_tokens"] for r in group),
                }
            )
    report = {
        "source_sha256": text_hash(text),
        "source_characters": len(text),
        "rows": rows,
        "summary": summary,
        "identical_output": len({r["output_sha256"] for r in rows}) == 1,
        "scope": "One already-known private example, warm local models, paired modes, "
        "three repeats by default. "
        "Not an independent quality benchmark or general throughput claim.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
