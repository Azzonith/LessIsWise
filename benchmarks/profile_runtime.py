"""Profile local pruning; reports contain counts, hashes, and timings, never source text."""

import argparse
import json
import statistics
import time
from pathlib import Path

from benchmarks.legacy import NativeSlotsProvider
from lessiswise import ExecutionLimits, Pruner, PruningPolicy
from lessiswise.models import text_hash
from lessiswise.rendering import validate_mapping


class ProfiledProvider(NativeSlotsProvider):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.requests = []
        self.estimate_seconds = 0.0
        self.estimate_calls = 0

    def estimate_request_tokens(self, request):
        started = time.perf_counter()
        try:
            return super().estimate_request_tokens(request)
        finally:
            self.estimate_seconds += time.perf_counter() - started
            self.estimate_calls += 1

    def _parse_shared(self, body, request):
        self.last_native = json.loads(body).get("timings", {})
        return super()._parse_shared(body, request)

    def evaluate(self, request, **kwargs):
        state = json.loads(request.state)
        first = state["edits"][0]
        stage = (
            "passage_guards"
            if first.get("assessment") == "passage_role_edit"
            and all(q.name.endswith((".information", ".author_intent")) for q in request.questions)
            else "passages"
            if first.get("assessment") == "passage_role_edit"
            else "final_review"
            if first["id"] == "material_check"
            else "word_review"
            if first["id"].startswith("review")
            else "word_candidates"
        )
        started = time.perf_counter()
        response = super().evaluate(request, **kwargs)
        self.requests.append(
            {
                "stage": stage,
                "source_characters": len(state["original"]),
                "seconds": time.perf_counter() - started,
                "readouts": len(request.questions),
                "slots": response.usage.decision_slots,
                "input_tokens": response.usage.input_tokens,
                "native": self.last_native,
            }
        )
        return response


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument(
        "--modes", nargs="+", choices=("passages", "words"), default=["passages", "words"]
    )
    parser.add_argument("--contact-cleanup", action="store_true")
    args = parser.parse_args()
    if args.output.exists() or not 1 <= args.repeats <= 10 or not 0 <= args.warmups <= 2:
        parser.error("Choose a new output and valid repeats/warmups.")
    text = args.input.read_text(encoding="utf-8")
    rows = []
    report = {
        "label": args.label,
        "source_sha256": text_hash(text),
        "source_characters": len(text),
        "profile": "benchmarks/legacy/decider-4b-shared-profile.json",
        "contact_cleanup": args.contact_cleanup,
        "warmups_per_mode": args.warmups,
        "scope": "Sequential warm local runs on one known message; not a quality benchmark. "
        "Native times are wall time in runtime calls, not a GPU kernel profiler. "
        "Estimate time is part of total application time, not additional time.",
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for mode in args.modes:
        for repeat in range(-args.warmups, args.repeats):
            provider = ProfiledProvider.from_profile(report["profile"])
            factory = PruningPolicy.word_pruning if mode == "words" else PruningPolicy.model_driven
            with Pruner(
                provider,
                policy=factory(
                    shared_scoring=True,
                    remove_boilerplate=True,
                    remove_contact_details=args.contact_cleanup,
                    on_provider_error="raise",
                ),
                limits=ExecutionLimits(
                    max_provider_requests=128, timeout_seconds=60, deadline_seconds=180
                ),
            ) as pruner:
                result = pruner.prune(text)
            validate_mapping(text, result.text, result.source_map)
            audit = result.provenance.get("word_pruning", {})
            row = {
                "mode": mode,
                "repeat": repeat + 1,
                "seconds": result.stats.elapsed_seconds,
                "provider_seconds": result.stats.provider_seconds,
                "application_seconds": result.stats.elapsed_seconds - result.stats.provider_seconds,
                "estimate_seconds": provider.estimate_seconds,
                "estimate_calls": provider.estimate_calls,
                "output_characters": len(result.text),
                "output_sha256": text_hash(result.text),
                "status": result.status,
                "word_skip_reason": audit.get("skip_reason"),
                "stages": audit.get("stages"),
                "passage_execution": audit.get("passage_execution"),
                "requests": provider.requests,
            }
            print(
                f"{mode} {'warmup' if repeat < 0 else repeat + 1}: {row['seconds']:.3f}s",
                flush=True,
            )
            if repeat >= 0:
                rows.append(row)
                args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    report["summary"] = [
        {
            "mode": mode,
            "median_seconds": statistics.median(r["seconds"] for r in rows if r["mode"] == mode),
            "median_application_seconds": statistics.median(
                r["application_seconds"] for r in rows if r["mode"] == mode
            ),
            "median_provider_seconds": statistics.median(
                r["provider_seconds"] for r in rows if r["mode"] == mode
            ),
        }
        for mode in args.modes
    ]
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
