"""Frozen small word-pruning smoke comparison; no threshold or prompt selection."""

import argparse
import json
from decimal import Decimal
from pathlib import Path

from lesswise import ExecutionLimits, Pruner, PruningPolicy, TargetProfile, TiktokenCounter
from lesswise.passage_spans import SPAN_SEGMENTER
from lesswise.providers import LlamaCppProvider
from lesswise.providers.native import NativeSlotsProvider
from lesswise.rendering import validate_mapping
from lesswise.staged_pruning import STAGED_SEGMENTER
from lesswise.word_pruning import WORD_SEGMENTER, WORDS

ROOT = Path(__file__).resolve().parents[1]


def remaining_target_words(text: str, phrase: str, source_map) -> int:
    """Score source-word coverage, not whether one deletion broke a substring."""
    if text.count(phrase) != 1:
        raise ValueError("Removal target must identify one source occurrence")
    start = text.index(phrase)
    return sum(
        any(
            entry.source is not None
            and start + word.start() < entry.source.end
            and entry.source.start < start + word.end()
            for entry in source_map
        )
        for word in WORDS.finditer(phrase)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, default=ROOT / "local/decider-4b-profile.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--encoding", help="Optional explicit reference tokenizer; not inferred")
    parser.add_argument("--remove-boilerplate", action="store_true")
    parser.add_argument("--remove-contact-details", action="store_true")
    parser.add_argument("--shared-scoring", action="store_true")
    parser.add_argument("--word-delete-threshold", type=float, default=0.9)
    parser.add_argument("--word-retain-threshold", type=float, default=0.1)
    parser.add_argument(
        "--dataset", type=Path, default=ROOT / "benchmarks/datasets/word-pruning-v1.jsonl"
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file; existing results are not overwritten.")
    dataset = args.dataset
    cases = [json.loads(line) for line in dataset.read_text(encoding="utf-8").splitlines() if line]
    target = TargetProfile(TiktokenCounter(args.encoding), Decimal(0)) if args.encoding else None
    results = []
    for profile in ("sentences", "words"):
        policy = (
            PruningPolicy.word_pruning(
                on_provider_error="raise",
                remove_boilerplate=args.remove_boilerplate,
                remove_contact_details=args.remove_contact_details,
                shared_scoring=args.shared_scoring,
                word_delete_threshold=args.word_delete_threshold,
                word_retain_threshold=args.word_retain_threshold,
            )
            if profile == "words"
            else PruningPolicy.model_driven(
                on_provider_error="raise",
                remove_boilerplate=args.remove_boilerplate,
                remove_contact_details=args.remove_contact_details,
                shared_scoring=args.shared_scoring,
            )
        )
        with Pruner(
            (NativeSlotsProvider if args.shared_scoring else LlamaCppProvider).from_profile(
                args.profile
            ),
            policy=policy,
            target=target,
            limits=ExecutionLimits(
                max_provider_requests=128, timeout_seconds=60, deadline_seconds=180
            ),
        ) as pruner:
            for case in cases:
                text = case["text"]
                result = pruner.prune(text)
                validate_mapping(text, result.text, result.source_map)
                audit = result.provenance.get("word_pruning", {})
                removed_ranges = [d.source for d in result.decisions if not d.keep]
                filler_words = []
                for phrase in case["remove"]:
                    if text.count(phrase) != 1:
                        raise ValueError("Smoke target must identify one occurrence")
                    start = text.index(phrase)
                    filler_words.extend(
                        (start + m.start(), start + m.end()) for m in WORDS.finditer(phrase)
                    )
                removed_targets = sum(
                    any(a < r.end and r.start < b for r in removed_ranges) for a, b in filler_words
                )
                row = {
                    "id": case["id"],
                    "mode": profile,
                    "text": result.text,
                    "status": str(result.status),
                    "reason": result.reason,
                    "filler_words": len(filler_words),
                    "removed_filler_words": removed_targets,
                    "unremoved_required_targets": [
                        phrase
                        for phrase in case.get("must_remove", [])
                        if remaining_target_words(text, phrase, result.source_map)
                    ],
                    "missing_required_fragments": [
                        part for part in case["retain"] if part not in result.text
                    ],
                    "elapsed_seconds": result.stats.elapsed_seconds,
                    "requests": result.stats.attempts,
                    "model_input_tokens": sum(u.input_tokens or 0 for u in result.stats.usage),
                    "model_output_tokens": sum(u.output_tokens or 0 for u in result.stats.usage),
                    "model_evaluations": sum(u.model_evaluations or 0 for u in result.stats.usage),
                    "decision_slots": sum(u.decision_slots or 0 for u in result.stats.usage),
                    "reference_input_tokens": result.stats.input_tokens,
                    "reference_output_tokens": result.stats.output_tokens,
                    "reference_token_basis": result.stats.token_basis,
                    "character_reduction": result.stats.character_reduction,
                    "audit": audit,
                }
                results.append(row)
                print(
                    f"{profile}: {case['id']}: {removed_targets}/{len(filler_words)} "
                    "filler words removed; "
                    f"{len(row['missing_required_fragments'])} required fragments missing; "
                    f"{len(row['unremoved_required_targets'])} required removals missed; "
                    f"{result.stats.elapsed_seconds:.2f}s",
                    flush=True,
                )
    report = {
        "scope": "Developer-authored smoke set, including one known example. "
        "Not a semantic safety evaluation.",
        "cutoffs": {"preserved_above": 0.5, "information_loss_below": 0.5},
        "passage_role_cutoff": PruningPolicy.word_pruning(remove_boilerplate=True).delete_threshold,
        "profile": json.loads(args.profile.read_text()),
        "dataset": dataset.name,
        "word_prompt_version": PruningPolicy.word_pruning(
            remove_boilerplate=args.remove_boilerplate,
            remove_contact_details=args.remove_contact_details,
            shared_scoring=args.shared_scoring,
        ).prompt_version,
        "word_segmenter_version": SPAN_SEGMENTER
        if args.shared_scoring
        else (
            STAGED_SEGMENTER
            if args.remove_boilerplate or args.remove_contact_details
            else WORD_SEGMENTER
        ),
        "remove_boilerplate": args.remove_boilerplate,
        "remove_contact_details": args.remove_contact_details,
        "shared_scoring": args.shared_scoring,
        "word_cutoffs": {
            "preserved_above": args.word_delete_threshold,
            "loss_below": args.word_retain_threshold,
            "review_dimension_loss_below": policy.word_review_loss_threshold,
        },
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as destination:
        json.dump(report, destination, indent=2, ensure_ascii=True)
        destination.write("\n")


if __name__ == "__main__":
    main()
