"""Explicit real-inference smoke check; no cloud endpoints or fixture scores."""

import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

from lesswise import ExecutionLimits, Pruner, PruningPolicy
from lesswise.models import DecisionRequest, Question
from lesswise.providers import LlamaCppProvider

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    profile = json.loads((ROOT / "local/llama-profile.json").read_text(encoding="utf-8"))
    server = profile["server"]
    if server["host"] != "127.0.0.1":
        raise SystemExit("This smoke check only calls the loopback model server.")
    statements = {
        "has_name": ("Does the text say the person's name is George?", True),
        "wrong_name": ("Does the text say the person's name is Alice?", False),
        "app_broken": ("Is the person's application broken?", True),
        "asks_cooking": ("Does the text ask for cooking advice?", False),
    }
    provider = LlamaCppProvider.from_profile(ROOT / "local/llama-profile.json")
    with Pruner(
        provider,
        policy=PruningPolicy.preserve_facts(on_provider_error="raise"),
        limits=ExecutionLimits(timeout_seconds=60, deadline_seconds=120),
    ) as pruner:
        server_info = provider.check()
        started = time.perf_counter()
        decisions = provider.evaluate(
            DecisionRequest(
                "My name is George and my application is broken. Please help.",
                tuple(
                    Question(name, "smoke", "information", statement)
                    for name, (statement, _) in statements.items()
                ),
            ),
            timeout=60,
            max_response_bytes=100_000,
        )
        decision_seconds = time.perf_counter() - started
        # Preserve the fixture file's CRLF/newline bytes as Python text.
        with (ROOT / "examples/message.txt").open(encoding="utf-8", newline="") as source:
            result = pruner.prune(source.read())
    checks = {
        name: (decisions.answers[name] > 0.5) == expected
        for name, (_, expected) in statements.items()
    }
    checks["retains_required_information"] = all(
        part in result.text for part in ("George", "application broken")
    )
    report = {
        "python": sys.version.split()[0],
        "runtime": profile["runtime"]["version"],
        "model": profile["model"]["name"],
        "quantization": profile["model"]["quantization"],
        "endpoint": provider.url,
        "server": server_info,
        "decision_seconds": decision_seconds,
        "decisions": asdict(decisions),
        "checks": checks,
        "pruning": result.to_dict(),
        "note": "Small inference smoke check; not a quality benchmark or calibrated policy.",
    }
    report_path = ROOT / ".tools/local-server/smoke.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Decision request: {decision_seconds:.3f} seconds")
    for name, answer in decisions.answers.items():
        print(f"  {name}: {answer:.4f}")
    print(f"LessWise: {result.status}, {result.stats.elapsed_seconds:.3f} seconds")
    print(f"Output: {result.text.rstrip()}")
    print(f"Report: {report_path}")
    if not all(checks.values()):
        raise SystemExit(f"Smoke checks failed: {[name for name, ok in checks.items() if not ok]}")
    print("All local inference smoke checks passed.")


if __name__ == "__main__":
    main()
