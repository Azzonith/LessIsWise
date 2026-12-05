"""Local, reproducible smoke comparison; run each stage in its own Python environment.

The dataset contains synthetic public examples only. Required-fragment checks are
lexical diagnostics, not downstream reader accuracy or proof of semantic safety.
"""

import argparse
import hashlib
import importlib.metadata
import json
import platform
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = "microsoft/llmlingua-2-xlm-roberta-large-meetingbank"
REVISION = "ebaba9b0e874dadd3003ffcff828e4397e568089"
ENCODING = "cl100k_base"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def lexical(text: str) -> str:
    """Ignore spacing differences while retaining word order, case and punctuation."""
    return " ".join(re.findall(r"\w+|[^\w\s]", text))


def load_cases(path: Path) -> list[dict]:
    cases = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    if not cases or len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Dataset must be nonempty with unique case IDs")
    for case in cases:
        for fragment in case.get("retain", []) + case.get("exact", []) + case.get("remove", []):
            if case["text"].count(fragment) != 1:
                raise ValueError(f"{case['id']}: each annotation must identify one occurrence")
    return cases


def measure(case: dict, output: str, method: str, seconds: float, counter) -> dict:
    normalized = " " + lexical(output) + " "
    missing = [
        fragment for fragment in case["retain"] if " " + lexical(fragment) + " " not in normalized
    ]
    missing_exact = [fragment for fragment in case.get("exact", []) if fragment not in output]
    return {
        "id": case["id"],
        "method": method,
        "text": output,
        "source_sha256": digest(case["text"].encode()),
        "input_tokens": len(counter.encode(case["text"], disallowed_special=())),
        "output_tokens": len(counter.encode(output, disallowed_special=())),
        "input_characters": len(case["text"]),
        "output_characters": len(output),
        "elapsed_seconds": seconds,
        "required_checks": len(case["retain"]) + len(case.get("exact", [])),
        "missing_required_fragments": missing,
        "missing_exact_material": missing_exact,
        "fully_retained_filler_spans": [
            fragment for fragment in case.get("remove", []) if fragment in output
        ],
    }


def summarize(rows: list[dict]) -> list[dict]:
    summaries = []
    for method in dict.fromkeys(row["method"] for row in rows):
        group = [row for row in rows if row["method"] == method]
        total_input = sum(row["input_tokens"] for row in group)
        total_output = sum(row["output_tokens"] for row in group)
        checks = sum(row["required_checks"] for row in group)
        missing = sum(
            len(row["missing_required_fragments"]) + len(row["missing_exact_material"])
            for row in group
        )
        summaries.append(
            {
                "method": method,
                "cases": len(group),
                "input_tokens": total_input,
                "output_tokens": total_output,
                "token_reduction": 1 - total_output / total_input,
                "required_checks": checks,
                "passed_required_checks": checks - missing,
                "missing_required_checks": missing,
                "cases_with_missing_checks": sum(
                    bool(row["missing_required_fragments"] or row["missing_exact_material"])
                    for row in group
                ),
                "fully_retained_filler_spans": sum(
                    len(row["fully_retained_filler_spans"]) for row in group
                ),
                "median_seconds": statistics.median(row["elapsed_seconds"] for row in group),
                "total_seconds": sum(row["elapsed_seconds"] for row in group),
            }
        )
    return summaries


def liw_stage(args, cases, counter) -> dict:
    from lessiswise import ExecutionLimits, Pruner, PruningPolicy
    from lessiswise.providers.flash import FlashV13Isolated, FlashV13IsolatedProvider
    from lessiswise.rendering import validate_mapping

    native = FlashV13Isolated.from_checkpoint(args.checkpoint, device=args.device)
    provider = FlashV13IsolatedProvider.for_cleanup(native)
    policy = PruningPolicy.cleanup(
        remove_boilerplate=True,
        remove_contact_details=args.remove_contact_details,
        on_provider_error="raise",
    )
    rows = [measure(case, case["text"], "unpruned", 0, counter) for case in cases]
    with Pruner(
        provider,
        policy=policy,
        limits=ExecutionLimits(max_provider_requests=128, timeout_seconds=60, deadline_seconds=180),
    ) as pruner:
        pruner.prune("Hello! The scheduled export fails with error X42. Thank you.")
        for case in cases:
            start = time.perf_counter()
            result = pruner.prune(case["text"])
            elapsed = time.perf_counter() - start
            validate_mapping(case["text"], result.text, result.source_map)
            row = measure(case, result.text, "liw-fast", elapsed, counter)
            row.update(
                status=str(result.status),
                reason=result.reason,
                source_mapping_valid=True,
                requests=result.stats.attempts,
                model_input_tokens=sum(usage.input_tokens or 0 for usage in result.stats.usage),
                model_evaluations=sum(usage.model_evaluations or 0 for usage in result.stats.usage),
                decisions=[
                    {
                        "start": decision.source.start,
                        "end": decision.source.end,
                        "keep": decision.keep,
                        "reason": decision.reason,
                        "scores": dict(decision.probabilities),
                    }
                    for decision in result.decisions
                ],
            )
            rows.append(row)
            print(
                f"LessIsWise {case['id']}: {row['output_tokens']}/{row['input_tokens']} tokens; "
                f"{len(row['missing_required_fragments']) + len(row['missing_exact_material'])} "
                f"missing checks; {elapsed:.3f}s",
                flush=True,
            )
    return {
        "liw": {
            "checkpoint": args.checkpoint.name,
            "device": args.device,
            "policy": {
                "mode": "model-v1, passages only, shared scoring",
                "prompt_version": policy.prompt_version,
                "delete_threshold": policy.delete_threshold,
                "remove_boilerplate": True,
                "remove_contact_details": args.remove_contact_details,
            },
            "git_revision": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            "python": sys.version,
            "backend": provider.model,
        },
        "rows": rows,
    }


def llmlingua_stage(args, cases, counter) -> dict:
    import torch
    from llmlingua import PromptCompressor

    report = json.loads(args.liw_results.read_text(encoding="utf-8"))
    if report["dataset_sha256"] != digest(args.dataset.read_bytes()):
        raise ValueError("LessIsWise results must use the identical dataset")
    targets = {
        row["id"]: row for row in report["rows"] if row["method"] in {"liw-fast", "lesswise-fast"}
    }
    if set(targets) != {case["id"] for case in cases}:
        raise ValueError("Missing or unexpected LessIsWise cases")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    start = time.perf_counter()
    compressor = PromptCompressor(
        model_name=MODEL,
        device_map="cpu",
        model_config={"revision": REVISION, "trust_remote_code": False},
        use_llmlingua2=True,
    )
    compressor.model.eval()
    load_seconds = time.perf_counter() - start
    options = {"force_tokens": ["\n", "?"], "use_context_level_filter": False}
    with torch.inference_mode():
        compressor.compress_prompt(
            "Hello! The scheduled export fails with error X42. Thank you.", rate=0.5, **options
        )
        for index, case in enumerate(cases):
            methods = [
                ("llmlingua2-matched", {"target_token": targets[case["id"]]["output_tokens"]}),
                ("llmlingua2-keep75", {"rate": 0.75}),
                ("llmlingua2-keep50", {"rate": 0.5}),
            ]
            # Rotate the three settings to reduce a systematic within-case order effect.
            offset = index % len(methods)
            for method, budget in methods[offset:] + methods[:offset]:
                start = time.perf_counter()
                result = compressor.compress_prompt(case["text"], **budget, **options)
                elapsed = time.perf_counter() - start
                row = measure(case, result["compressed_prompt"], method, elapsed, counter)
                row.update(
                    requested_budget=budget,
                    internal_origin_tokens=result["origin_tokens"],
                    internal_output_tokens=result["compressed_tokens"],
                )
                if method == "llmlingua2-matched":
                    row["target_gap_tokens"] = row["output_tokens"] - budget["target_token"]
                report["rows"].append(row)
                missing = len(row["missing_required_fragments"]) + len(
                    row["missing_exact_material"]
                )
                print(
                    f"{method} {case['id']}: {row['output_tokens']}/{row['input_tokens']} tokens; "
                    f"{missing} missing checks; {elapsed:.3f}s",
                    flush=True,
                )
    report["llmlingua"] = {
        "model": MODEL,
        "revision": REVISION,
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("llmlingua", "torch", "transformers", "tiktoken", "huggingface-hub")
        },
        "python": sys.version,
        "backend": "PyTorch CPU, float32",
        "threads": args.threads,
        "load_seconds": load_seconds,
        "options": options,
        "matched_budget": "Per-case LessIsWise cl100k_base output tokens; approximate target, "
        "not an exact output length guarantee. No rate search or quality-based tuning.",
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("liw", "llmlingua"))
    parser.add_argument(
        "--dataset", type=Path, default=ROOT / "benchmarks/datasets/competitor-smoke-v1.jsonl"
    )
    parser.add_argument(
        "--checkpoint", type=Path, default=ROOT / ".tools/model-reference/pplx-flash-v1.3"
    )
    parser.add_argument("--device", default="cuda", help="PyTorch device for the Flash stage")
    parser.add_argument("--liw-results", type=Path)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--remove-contact-details", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file; results are never overwritten")
    if args.stage == "llmlingua" and args.liw_results is None:
        parser.error("The LLMLingua stage requires --liw-results")
    if args.threads < 1:
        parser.error("Threads must be positive")
    import tiktoken

    cases = load_cases(args.dataset)
    counter = tiktoken.get_encoding(ENCODING)
    report = (
        liw_stage(args, cases, counter)
        if args.stage == "liw"
        else llmlingua_stage(args, cases, counter)
    )
    report.update(
        schema_version=1,
        dataset=args.dataset.name,
        dataset_sha256=digest(args.dataset.read_bytes()),
        reference_encoding=ENCODING,
        platform=platform.platform(),
        scope=f"{len(cases)} developer-authored synthetic messages. "
        "Dataset development/evaluation status is documented separately. "
        "One warm pass per setting. This runner does not tune prompts or thresholds. "
        "Retention checks test normalized lexical fragments and explicitly exact material, "
        "not reader answers or semantic equivalence. Filler spans are reported only when "
        "entirely retained, not as a word-removal score. CPU/GPU timings describe these "
        "installed configurations and exclude model download, loading, and warm-up. "
        "No downstream inference or monetary savings measured.",
    )
    report["summary"] = summarize(report["rows"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as destination:
        json.dump(report, destination, indent=2, ensure_ascii=False)
        destination.write("\n")
    print(json.dumps(report["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
