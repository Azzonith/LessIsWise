"""Paired v0.4.0 / v0.5.0 benchmark. Run each pruner in its own environment."""

import argparse
import json
from pathlib import Path

from . import reader, report, run
from .fresh import FRESH, PANEL, suite
from .sources import canonical, digest

CANDIDATE = ("unified", "unified_cleanup")


def candidate(engine, case, mode, cap, counter):
    if mode not in CANDIDATE:
        raise ValueError(mode)
    focused = mode == "unified"
    result = engine.prune(
        case.text,
        goal=case.goal if focused else None,
        source_ids=case.sources if focused and case.sources else None,
        max_output_tokens=cap,
    )
    return run.record(case, mode, cap, counter, result)


def dashboard(data, path):
    """Emit a standalone comparison with no individual texts or network dependencies."""
    template = Path(__file__).with_name("compare.html").read_text("utf8")
    payload = json.dumps(data, ensure_ascii=True, separators=(",", ":")).replace("<", r"\u003c")
    path.write_text(template.replace("REPORT_JSON", payload), "utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("prepare", "baseline", "candidate", "reader", "report"))
    parser.add_argument("--retry-deadlines", action="store_true")
    parser.add_argument("--output", type=Path, default=FRESH / "summary.json")
    args = parser.parse_args()
    cases = suite()
    print(len(cases), digest(canonical([c.fingerprint for c in cases])), flush=True)
    if args.step == "baseline":
        for panel in [False, True]:
            run.collect(FRESH / "baseline", cases, panel, args.retry_deadlines, fresh=True)
    if args.step == "candidate":
        run.collect(
            FRESH / "candidate", cases, False, args.retry_deadlines, fresh=True, candidate=candidate
        )
    if args.step == "reader":
        import httpx

        port = reader.PROFILE["server"]["port"]
        with httpx.Client(
            base_url=f"http://127.0.0.1:{port}", timeout=90, trust_env=False
        ) as client:
            reader.evaluate(FRESH, client, cases=cases, panel_size=PANEL)
    if args.step == "report":
        data = report.build(FRESH, cases, candidate_modes=CANDIDATE, panel_size=PANEL)
        dashboard(data, FRESH / "Compare.html")
        args.output.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", "utf8")


if __name__ == "__main__":
    main()
