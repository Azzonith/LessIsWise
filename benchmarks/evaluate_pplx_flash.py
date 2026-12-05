"""Compare actual local GPU decision paths, without a target deletion ratio."""

import argparse
import json
import statistics
from pathlib import Path

from benchmarks.legacy import NativeSlotsProvider
from benchmarks.legacy.native_slots import NativeSlots
from lessiswise import ExecutionLimits, Pruner, PruningPolicy
from lessiswise.models import DecisionResponse, ProviderUsage, text_hash, to_jsonable
from lessiswise.providers.flash import FlashV13IsolatedProvider
from lessiswise.rendering import validate_mapping
from lessiswise.word_pruning import WORDS

from .keep_probability import prune_binary, summary_row
from .passage_regressions import DATASETS
from .pplx_compact import cleanup_policy, compact_questions
from .pplx_flash import MODEL, ROOT, JointNative, PplxFlashProvider
from .pplx_flash_v13 import (
    MODEL_V13,
    REFERENCE_V13,
    FlashV13Isolated,
    FlashV13Native,
    FlashV13Provider,
)
from .word_eval import remaining_target_words


class CurrentDirectProvider(NativeSlotsProvider):
    """Keep the existing wire/scoring path; exclude HTTP for both local models."""

    def __init__(self, native):
        super().__init__()
        self.native = native
        self.calls = []

    def evaluate(self, request, *, timeout, max_response_bytes):
        wire, readouts = self._wire(request)
        vectors, tokens, evaluations = self.native.score(wire["context"], wire["questions"])
        self.calls.append(dict(self.native.last_profile))
        return DecisionResponse(
            {name: vectors[slot][index] for name, slot, index in readouts},
            self.model,
            ProviderUsage(tokens, 0, model_evaluations=evaluations, decision_slots=len(vectors)),
        )


def run(text, native, model, variant, contacts, *, warmup=False):
    policy = PruningPolicy.model_driven(
        shared_scoring=True,
        remove_boilerplate=True,
        remove_contact_details=contacts,
        passage_strategy="keep-veto" if variant == "keep-veto" else "guarded",
        on_provider_error="raise",
    )
    if model == "current":
        provider = CurrentDirectProvider(native)
    else:
        if isinstance(native, FlashV13Isolated):
            provider_class = FlashV13IsolatedProvider
        else:
            provider_class = FlashV13Provider if model == "pplx-v1.3" else PplxFlashProvider
        provider = provider_class(
            native, shared_policy=cleanup_policy(policy) if variant == "compact-shared" else None
        )
    if variant in {"binary", "compact-shared"}:
        result = prune_binary(
            text,
            provider,
            policy,
            question_factory=compact_questions if variant == "compact-shared" else None,
        )
    else:
        deadline = 900 if warmup and isinstance(native, FlashV13Isolated) else 180
        with Pruner(
            provider,
            policy=policy,
            limits=ExecutionLimits(
                max_provider_requests=128, timeout_seconds=60, deadline_seconds=deadline
            ),
        ) as pruner:
            result = pruner.prune(text)
    validate_mapping(text, result.text, result.source_map)
    row = summary_row(result, variant in {"binary", "compact-shared"})
    row.update(variant=variant, contact_cleanup=contacts, source_map_valid=True)
    row["character_reduction"] = 1 - len(result.text) / len(text) if text else 0
    return result, row, provider.calls


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["pplx", "pplx-v1.3", "current"], default="pplx")
    parser.add_argument("--pplx-grouping", choices=["isolated", "joint", "independent"])
    parser.add_argument("--pplx-device", default="cuda")
    parser.add_argument(
        "--pplx-fast",
        nargs="?",
        const="compiled",
        choices=["eager", "compiled", "fused", "fused-fp8", "fused-fp8-linear"],
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=["guarded", "keep-veto", "binary", "compact-shared"],
        default=["guarded", "binary"],
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--datasets", nargs="*", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path.")
    if args.model == "current" and "compact-shared" in args.variants:
        parser.error("The compact shared-policy experiment is specific to PPLX.")
    if args.model == "pplx-v1.3" and args.pplx_grouping == "joint":
        parser.error("Flash v1.3 supports isolated or independent question grouping.")
    if args.model != "pplx-v1.3" and args.pplx_grouping == "isolated":
        parser.error("The publisher's isolated mode requires Flash v1.3.")
    use_isolated = args.model == "pplx-v1.3" and args.pplx_grouping != "independent"
    if args.pplx_fast and not use_isolated:
        parser.error("The accelerated path requires the native Flash v1.3 benchmark.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if use_isolated:
        weights, grouping = REFERENCE_V13, "isolated"
        native = FlashV13Isolated(device=args.pplx_device, fast=args.pplx_fast)
        runtime = f"Perplexity native PyTorch ({args.pplx_fast or 'reference'})"
    elif args.model == "pplx-v1.3":
        weights, grouping = MODEL_V13, "independent"
        native = FlashV13Native()
        runtime = "llama.cpp b12359 Vulkan"
    elif args.model == "pplx":
        weights, grouping = MODEL, args.pplx_grouping or "joint"
        native = JointNative(independent=grouping == "independent")
        runtime = "llama.cpp b11669 Vulkan"
    else:
        weights = ROOT / ".tools/models/decider-4b-v3-Q4_K_M.gguf"
        grouping = None
        runtime = "llama.cpp b11669 Vulkan"
        native = NativeSlots(
            ROOT / ".tools/llama.cpp/b11669",
            weights,
            context_size=32768,
            max_slots=256,
        )
    rows = []
    report = {
        "scope": "Known development/regression cases, plus explicitly authored detail-dense cases. "
        "Wording checks are diagnostics, not semantic accuracy. No target deletion percentage. "
        "Private source/output stay under ignored benchmark-results. GPU in-process calls for both "
        "models exclude model loading and HTTP; model precision, protocol "
        "and question interaction differ.",
        "model": args.model,
        "weights": weights.relative_to(ROOT).as_posix(),
        "runtime": runtime,
        "variants": args.variants,
        "pplx_grouping": grouping,
        "removal_cutoff": 0.7,
        "rows": rows,
    }

    def save():
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    try:
        if args.input:
            text = args.input.read_text(encoding="utf-8")
            report["source_sha256"] = text_hash(text)
            report["source_characters"] = len(text)
            report["warmups"] = "one full-input operation per variant, excluded"
            for variant in args.variants:
                run(text, native, args.model, variant, False, warmup=True)
                print("Warmup", variant, flush=True)
            for repeat in range(args.repeats):
                order = args.variants if repeat % 2 == 0 else list(reversed(args.variants))
                for variant in order:
                    result, row, calls = run(text, native, args.model, variant, False)
                    rows.append({**row, "repeat": repeat + 1, "calls": calls})
                    artifact_grouping = f"-{grouping}" if grouping else ""
                    artifact_runtime = f"-{args.pplx_fast}" if args.pplx_fast else ""
                    base_name = f"pplx-comparison-{args.model}"
                    artifact_name = f"{base_name}{artifact_grouping}{artifact_runtime}-{variant}"
                    private_stem = ROOT / "benchmark-results" / artifact_name
                    Path(str(private_stem) + ".md").write_text(
                        result.text, encoding="utf-8", newline=""
                    )
                    Path(str(private_stem) + "-map.json").write_text(
                        json.dumps(to_jsonable(result.source_map), indent=2), encoding="utf-8"
                    )
                    save()
                    print(
                        variant,
                        repeat + 1,
                        round(row["seconds"], 3),
                        row["output_characters"],
                        flush=True,
                    )
            report["summary"] = [
                {
                    "variant": variant,
                    "median_seconds": statistics.median(
                        r["seconds"] for r in rows if r["variant"] == variant
                    ),
                    "output_stable": len(
                        {r["output_sha256"] for r in rows if r["variant"] == variant}
                    )
                    == 1,
                    "output_characters": [
                        r["output_characters"] for r in rows if r["variant"] == variant
                    ],
                    "slots": [r["slots"] for r in rows if r["variant"] == variant],
                }
                for variant in args.variants
            ]
        else:
            paths = args.datasets or [
                ROOT / f"benchmarks/datasets/{name}.jsonl" for name in DATASETS
            ] + [
                ROOT / "benchmarks/datasets/passage-qa-evaluation-v1.jsonl",
                ROOT / "benchmarks/datasets/keep-passage-validation-v1.jsonl",
                ROOT / "benchmarks/datasets/detail-dense-cleanup-v1.jsonl",
            ]
            for variant in args.variants:
                run(
                    "Hello! Server R6 fails with error E-42. Please investigate. Thank you.",
                    native,
                    args.model,
                    variant,
                    False,
                    warmup=True,
                )
            for path in paths:
                data = path.read_text(encoding="utf-8")
                contacts = path.stem in DATASETS
                for line in data.splitlines():
                    if not line:
                        continue
                    case = json.loads(line)
                    for variant in args.variants:
                        result, row, _ = run(case["text"], native, args.model, variant, contacts)
                        filler = sum(len(WORDS.findall(p)) for p in case.get("remove", []))
                        remaining = sum(
                            remaining_target_words(case["text"], p, result.source_map)
                            for p in case.get("remove", [])
                        )
                        rows.append(
                            {
                                **row,
                                "dataset": path.name,
                                "dataset_sha256": text_hash(data),
                                "id": case["id"],
                                "missing_required": [
                                    p for p in case["retain"] if p not in result.text
                                ],
                                "missing_exact": [
                                    p for p in case.get("exact", []) if p not in result.text
                                ],
                                "filler_words": filler,
                                "removed_filler_words": filler - remaining,
                            }
                        )
                        save()
                        print(
                            variant,
                            path.stem,
                            case["id"],
                            "misses",
                            len(rows[-1]["missing_required"]) + len(rows[-1]["missing_exact"]),
                            flush=True,
                        )
            report["summary"] = []
            for variant in args.variants:
                group = [r for r in rows if r["variant"] == variant]
                report["summary"].append(
                    {
                        "variant": variant,
                        "cases": len(group),
                        "required_wording_misses": sum(len(r["missing_required"]) for r in group),
                        "exact_wording_misses": sum(len(r["missing_exact"]) for r in group),
                        "cases_with_wording_misses": sum(
                            bool(r["missing_required"] or r["missing_exact"]) for r in group
                        ),
                        "filler_words": sum(r["filler_words"] for r in group),
                        "removed_filler_words": sum(r["removed_filler_words"] for r in group),
                        "median_seconds": statistics.median(r["seconds"] for r in group),
                    }
                )
        save()
        print(json.dumps(report["summary"], indent=2), flush=True)
    finally:
        native.close()


if __name__ == "__main__":
    main()
