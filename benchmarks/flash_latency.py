"""Measure repeat latency for Passage checkbox settings or experimental guard batch sizes."""

import argparse
import json
import math
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from typing import Any

import httpx

from lessiswise.models import text_hash

from .flash_regression import MODEL, MODEL_ID, SETTINGS, Case, evaluate, save_report

CONFIGURATIONS = ("boilerplate", "contacts", "grouped")


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    successful = [r for r in rows if "error" not in r]
    if not successful:
        return {"samples": 0, "errors": len(rows)}
    times = sorted(r["elapsed_seconds"] for r in successful)
    slowest = max(successful, key=lambda r: r["elapsed_seconds"])
    slowest_call = max(slowest["timings"], key=lambda call: call["seconds"])
    batches = [batch for row in successful for call in row["timings"] for batch in call["batches"]]
    return {
        "samples": len(successful),
        "errors": len(rows) - len(successful),
        "p50_seconds": median(times),
        "p95_seconds": times[math.ceil(0.95 * len(times)) - 1],
        "max_seconds": times[-1],
        "distinct_output_hashes": len({r["output_sha256"] for r in successful}),
        "distinct_source_map_hashes": len({r["source_map_sha256"] for r in successful}),
        "max_batch_tokens": max(sum(b["sequence_tokens"]) for b in batches),
        "max_reserved_bytes_after_batch": max(b["reserved_bytes"] for b in batches),
        "slowest_sample": slowest["sample"],
        "slowest_sample_top_call": slowest_call,
    }


def validate_timings(row: dict[str, Any]) -> None:
    if row["status"] not in ("pruned", "unchanged"):
        raise ValueError(f"Cleanup did not complete: {row['reason']}")
    calls = row["timings"]
    if not calls or len(calls) != row["work"]["requests"]:
        raise ValueError("Timing diagnostics do not cover every provider call.")
    for call in calls:
        sizes = [n for batch in call["batches"] for n in batch["sequence_tokens"]]
        if not sizes or len(sizes) != call["decode_calls"] or sum(sizes) != call["input_tokens"]:
            raise ValueError("Recorded Flash batches do not match the model's token usage.")
    if sum(c["input_tokens"] for c in calls) != row["work"]["model_input_tokens"]:
        raise ValueError("Recorded Flash calls do not match the operation's token usage.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="UTF-8 text replayed locally")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=20, help="Measured samples per setting")
    parser.add_argument("--port", type=int, default=8088, help="Loopback UI port")
    parser.add_argument(
        "--guard-batch-tokens",
        type=int,
        action="append",
        metavar="TOKENS",
        help="Compare this preservation batch size against the default with contacts enabled",
    )
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or args.samples < 1 or args.output.exists():
        parser.error("Choose a valid port, a positive sample count, and a new output file.")
    limits = tuple(dict.fromkeys(args.guard_batch_tokens or ()))
    if any(limit < 1 for limit in limits):
        parser.error("Guard batch sizes must be positive integers.")
    configurations = (
        {"contacts": None, **{f"guard-{limit}": limit for limit in limits}}
        if limits
        else dict.fromkeys(CONFIGURATIONS)
    )
    names = tuple(configurations)
    text = args.input.read_text(encoding="utf-8-sig")
    if not text.strip():
        parser.error("The workload must contain text.")
    case = Case("latency", "fixed-input", text, False, False, (), (), (), ())
    rows = []
    warmups = []
    with httpx.Client(
        base_url=f"http://127.0.0.1:{args.port}", timeout=195, trust_env=False
    ) as client:
        status = (
            client.get("/api/status", params={"model": MODEL_ID}, timeout=5)
            .raise_for_status()
            .json()
        )
        if status.get("ready") is not True or status.get("model") != MODEL:
            parser.error("The Flash v1.3 BF16 isolated web UI must be running.")
        for sample in range(args.samples + 1):
            offset = sample % len(names)
            for name in names[offset:] + names[:offset]:
                selected = replace(case, contacts=name != "boilerplate")
                method = "block-first" if name == "grouped" else "guarded"
                result, _ = evaluate(
                    client,
                    selected,
                    method,
                    include_timings=True,
                    guard_batch_tokens=configurations[name],
                )
                result.update({"configuration": name, "sample": sample})
                if "error" not in result:
                    try:
                        validate_timings(result)
                    except (KeyError, TypeError, ValueError) as error:
                        result["error"] = str(error)
                (rows if sample else warmups).append(result)
                value = result.get("error", result.get("elapsed_seconds"))
                print(f"{sample or 'warmup'} {name}: {value}", flush=True)
    summary = {name: summarize([r for r in rows if r["configuration"] == name]) for name in names}
    save_report(
        args.output,
        {
            "schema_version": 1,
            "recorded_at": datetime.now(UTC).isoformat(),
            "source_sha256": text_hash(text),
            "input_characters": len(text),
            "settings": SETTINGS,
            "guard_batch_limits": configurations,
            "server": status,
            "summary": summary,
            "warmups": warmups,
            "rows": rows,
        },
    )
    print(json.dumps(summary, indent=2))
    return int(any("error" in row for row in (*warmups, *rows)))


if __name__ == "__main__":
    raise SystemExit(main())
