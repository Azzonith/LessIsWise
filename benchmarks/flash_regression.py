"""Replay the frozen regression suite against the running LessIsWise web UI."""

import argparse
import json
import math
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any

import httpx

from lessiswise.errors import InvariantError
from lessiswise.models import SourceMapEntry, SourceRange, Status, text_hash
from lessiswise.policy import PruningPolicy
from lessiswise.rendering import validate_mapping
from lessiswise.word_pruning import WORDS

from .reader_eval import sha256
from .word_eval import remaining_target_words

DATASETS = Path(__file__).resolve().parent / "datasets"
MANIFEST = DATASETS / "flash-regression-v1.json"
QA_DATASET = "passage-qa-evaluation-v1.jsonl"
MODEL_ID = "flash-v1.3"
MODEL = "pplx-decider-flash-v1.3-BF16-isolated"
METHODS = ("guarded", "keep-veto", "block-first", "words")
OPENAI_ID = "openai"
MODEL_NAMES = {MODEL_ID: MODEL, OPENAI_ID: "gpt-6-luna"}
PAIRED_METHODS = ("guarded", "words")
LABELS = ("missing_required", "missing_exact", "missed_removals")
SETTINGS = {"remove_boilerplate": True, "passage_threshold": 0.7, "word_threshold": 0.9}


@dataclass(frozen=True)
class Case:
    dataset: str
    id: str
    text: str
    contacts: bool
    words: bool
    retain: tuple[str, ...]
    exact: tuple[str, ...]
    remove: tuple[str, ...]
    must_remove: tuple[str, ...]


def load_suite() -> tuple[str, dict[str, str], list[Case]]:
    manifest_text = MANIFEST.read_text(encoding="utf-8")
    manifest = json.loads(manifest_text)
    if manifest["schema_version"] != 1:
        raise ValueError("Unknown Flash suite schema.")
    hashes: dict[str, str] = {}
    cases = []
    for dataset in manifest["datasets"]:
        name = dataset["file"]
        if name in hashes:
            raise ValueError(f"Duplicate dataset: {name}")
        raw = (DATASETS / name).read_text(encoding="utf-8")
        hashes[name] = text_hash(raw)
        if hashes[name] != dataset["sha256"]:
            raise ValueError(f"Dataset changed without updating the frozen manifest: {name}")
        ids = set()
        for line in raw.splitlines():
            if not line:
                continue
            item = json.loads(line)
            case_id = item["id"]
            if case_id in ids:
                raise ValueError(f"Duplicate case: {name}/{case_id}")
            ids.add(case_id)
            case = Case(
                name,
                case_id,
                item["text"],
                dataset["contacts"],
                dataset["words"],
                tuple(item["retain"]),
                tuple(item.get("exact", ())),
                tuple(item.get("remove", ())),
                tuple(item.get("must_remove", ())),
            )
            if any(not phrase or phrase not in case.text for phrase in (*case.retain, *case.exact)):
                raise ValueError(f"Retention label missing from source: {name}/{case_id}")
            if any(
                not phrase or case.text.count(phrase) != 1
                for phrase in (*case.remove, *case.must_remove)
            ):
                raise ValueError(
                    f"Removal label must identify one source occurrence: {name}/{case_id}"
                )
            cases.append(case)
        if not ids:
            raise ValueError(f"Empty dataset: {name}")
    return text_hash(manifest_text), hashes, cases


def score_result(
    case: Case, method: str, data: dict[str, Any], *, model_id: str = MODEL_ID
) -> dict[str, Any]:
    mode = "words" if method == "words" else "sentences"
    strategy = "guarded" if method == "words" else method
    if (data["selected"], data["model"], data["mode"], data["passage_strategy"]) != (
        model_id,
        MODEL_NAMES[model_id],
        mode,
        strategy,
    ):
        raise ValueError("Unexpected model, mode, or passage strategy.")
    expected_prompt = PruningPolicy.cleanup(
        words=method == "words", passage_strategy=strategy
    ).prompt_version
    if data["shared_scoring"] is not True or data["prompt_version"] != expected_prompt:
        raise ValueError("The UI did not apply the shared cleanup policy.")
    if (
        data["remove_contact_details"] is not case.contacts
        or data["remove_boilerplate"] is not SETTINGS["remove_boilerplate"]
        or data["thresholds"]["passage"] != SETTINGS["passage_threshold"]
        or data["thresholds"]["word"] != SETTINGS["word_threshold"]
    ):
        raise ValueError("The UI did not apply the requested cleanup settings.")
    status = Status(data["status"])
    output = data["text"]
    elapsed = data["stats"]["elapsed_seconds"]
    if type(elapsed) not in (float, int) or not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError("Invalid elapsed time in the UI response.")
    source_map = data["source_map"]
    mapping = tuple(
        SourceMapEntry(
            output=SourceRange(**row["output"]),
            source=SourceRange(**row["source"]) if row["source"] is not None else None,
        )
        for row in source_map
    )
    validate_mapping(case.text, output, mapping)
    words = sum(len(WORDS.findall(phrase)) for phrase in case.remove)
    remaining = sum(remaining_target_words(case.text, phrase, mapping) for phrase in case.remove)
    audit = data["word_pruning"] or {}
    return {
        "status": status.value,
        "reason": data["reason"],
        "word_skip_reason": audit.get("skip_reason"),
        "refinement_skip_reason": (audit.get("block_pruning") or {}).get("refinement_skip_reason"),
        "prompt_version": data["prompt_version"],
        "segmenter_version": data["segmenter_version"],
        "passage_execution": audit.get("passage_execution"),
        "source_map_valid": True,
        "output_sha256": text_hash(output),
        "source_map_sha256": text_hash(json.dumps(source_map, sort_keys=True)),
        "input_characters": len(case.text),
        "output_characters": len(output),
        "elapsed_seconds": elapsed,
        "work": data["work"],
        "missing_required": [phrase for phrase in case.retain if phrase not in output],
        "missing_exact": [phrase for phrase in case.exact if phrase not in output],
        "missed_removals": [
            phrase
            for phrase in case.must_remove
            if remaining_target_words(case.text, phrase, mapping)
        ],
        "filler_words": words,
        "removed_filler_words": words - remaining,
    }


def evaluate(
    client: httpx.Client,
    case: Case,
    method: str,
    *,
    model_id: str = MODEL_ID,
    include_timings: bool = False,
    guard_batch_tokens: int | None = None,
) -> tuple[dict[str, Any], str | None]:
    row = {
        "dataset": case.dataset,
        "id": case.id,
        "method": method,
        "remove_contact_details": case.contacts,
        "source_sha256": text_hash(case.text),
    }
    started = perf_counter()
    try:
        response = client.post(
            "/api/clean",
            json={
                **SETTINGS,
                "text": case.text,
                "model": model_id,
                "mode": {"words": "words", "keep-veto": "sentences-fast"}.get(method, "sentences"),
                "remove_contact_details": case.contacts,
                "block_first": method == "block-first",
                "thorough": method == "guarded",
                **({"include_timings": True} if include_timings else {}),
                **(
                    {"guard_batch_tokens": guard_batch_tokens}
                    if guard_batch_tokens is not None
                    else {}
                ),
            },
        )
        response.raise_for_status()
        data = response.json()
        if data.get("guard_batch_tokens") != guard_batch_tokens:
            raise ValueError("The UI did not apply the requested guard batch limit.")
        scored = score_result(case, method, data, model_id=model_id)
        if model_id == OPENAI_ID:
            scored["provider_usage"] = [
                {
                    key: usage.get(key)
                    for key in (
                        "input_tokens",
                        "output_tokens",
                        "cached_tokens",
                        "cache_write_tokens",
                    )
                }
                for usage in data["stats"]["usage"]
            ]
        if include_timings:
            scored["timings"] = data["timings"]
        if guard_batch_tokens is not None:
            scored["guard_batch_tokens"] = guard_batch_tokens
        row.update(scored)
        row["http_seconds"] = perf_counter() - started
        return row, data["text"]
    except httpx.HTTPStatusError as error:
        row["error"] = f"HTTP {error.response.status_code}"
    except (httpx.RequestError, InvariantError, KeyError, TypeError, ValueError) as error:
        row["error"] = f"{type(error).__name__}: {error}"
    row["http_seconds"] = perf_counter() - started
    return row, None


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    completed = [r for r in rows if "error" not in r]
    times = sorted(r["elapsed_seconds"] for r in completed)
    tokens = [r["work"]["model_input_tokens"] for r in completed]
    return {
        "cases": len(rows),
        "errors": len(rows) - len(completed),
        "statuses": dict(Counter(r["status"] for r in completed)),
        "word_stages_skipped": sum(bool(r["word_skip_reason"]) for r in completed),
        "refinement_stages_skipped": sum(bool(r["refinement_skip_reason"]) for r in completed),
        **{label: sum(len(r[label]) for r in completed) for label in LABELS},
        "cases_with_retention_misses": sum(
            bool(r["missing_required"] or r["missing_exact"]) for r in completed
        ),
        "filler_words": sum(r["filler_words"] for r in completed),
        "removed_filler_words": sum(r["removed_filler_words"] for r in completed),
        "output_characters": sum(r["output_characters"] for r in completed),
        "model_input_tokens": sum(tokens)
        if tokens and all(t is not None for t in tokens)
        else None,
        "median_seconds": median(times) if times else None,
        "p95_seconds": times[math.ceil(0.95 * len(times)) - 1] if times else None,
    }


def case_key(row: dict[str, Any]) -> tuple[str, str, str, bool]:
    return row["dataset"], row["id"], row["source_sha256"], row["remove_contact_details"]


def compare(
    comparisons: Iterable[tuple[dict[str, Any], dict[str, Any]]],
    *,
    compare_token_counts: bool = True,
) -> dict[str, Any]:
    pairs = []
    errors = 0
    for before, row in comparisons:
        if "error" in row or "error" in before:
            errors += 1
            continue
        pair: dict[str, Any] = {key: row[key] for key in ("dataset", "id", "method")}
        for label in LABELS:
            pair[f"new_{label}"] = sorted(set(row[label]) - set(before[label]))
            pair[f"resolved_{label}"] = sorted(set(before[label]) - set(row[label]))
        for key in ("removed_filler_words", "output_characters", "elapsed_seconds"):
            pair[f"delta_{key}"] = row[key] - before[key]
        after_tokens = row["work"]["model_input_tokens"]
        before_tokens = before["work"]["model_input_tokens"]
        pair["delta_model_input_tokens"] = (
            after_tokens - before_tokens
            if compare_token_counts and after_tokens is not None and before_tokens is not None
            else None
        )
        pair["output_changed"] = row["output_sha256"] != before["output_sha256"]
        pair["source_map_changed"] = row["source_map_sha256"] != before["source_map_sha256"]
        pair["status_before"] = before["status"]
        pair["status_after"] = row["status"]
        pairs.append(pair)
    by_method = {}
    for method in dict.fromkeys(p["method"] for p in pairs):
        group = [p for p in pairs if p["method"] == method]
        tokens = [p["delta_model_input_tokens"] for p in group]
        by_method[method] = {
            "paired_cases": len(group),
            **{
                field: sum(len(p[field]) for p in group)
                for label in LABELS
                for field in (f"new_{label}", f"resolved_{label}")
            },
            "output_changes": sum(p["output_changed"] for p in group),
            "delta_removed_filler_words": sum(p["delta_removed_filler_words"] for p in group),
            "delta_model_input_tokens": sum(tokens) if all(t is not None for t in tokens) else None,
            "median_case_delta_seconds": median(p["delta_elapsed_seconds"] for p in group),
        }
    return {
        "paired_cases": len(pairs),
        "pairs_with_errors": errors,
        "by_method": by_method,
        "rows": pairs,
    }


def save_report(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False, allow_nan=False)
        file.write("\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--baseline", type=Path, help="Compare against a report from this suite")
    parser.add_argument("--qa-output", type=Path, help="Export cleaned QA variants for reader_eval")
    parser.add_argument("--method", action="append", choices=METHODS)
    parser.add_argument("--model", choices=tuple(MODEL_NAMES), default=MODEL_ID)
    parser.add_argument("--port", type=int, default=8088, help="Loopback UI port")
    args = parser.parse_args()
    default_methods = METHODS if args.model == MODEL_ID else PAIRED_METHODS
    methods = tuple(dict.fromkeys(args.method or default_methods))
    outputs = [args.output] + ([args.qa_output] if args.qa_output else [])
    if len({p.resolve() for p in outputs}) != len(outputs) or any(p.exists() for p in outputs):
        parser.error("Choose distinct new output files.")
    if args.qa_output and methods == ("words",):
        parser.error("QA export needs at least one passage method.")
    if not 1 <= args.port <= 65535:
        parser.error("Port must be between 1 and 65535.")

    manifest_hash, hashes, cases = load_suite()
    provenance = {
        "schema_version": 1,
        "suite_sha256": manifest_hash,
        "datasets": hashes,
        "settings": SETTINGS,
    }
    jobs = []
    for index, case in enumerate(cases):
        selected = tuple(m for m in methods if m != "words" or case.words)
        offset = index % len(selected) if selected else 0
        jobs.extend((case, m) for m in (*selected[offset:], *selected[:offset]))
    baseline = None
    compare_token_counts = True
    if args.baseline:
        previous = json.loads(args.baseline.read_text(encoding="utf-8"))
        if any(previous.get(k) != v for k, v in provenance.items()):
            parser.error("Baseline has a different schema, suite, or settings.")
        baseline = {(case_key(r), r["method"]): r for r in previous["rows"]}
        expected = {((c.dataset, c.id, text_hash(c.text), c.contacts), m) for c, m in jobs}
        if len(baseline) != len(previous["rows"]) or not expected <= baseline.keys():
            parser.error("Baseline must include one matching row per requested case and method.")
        for key in expected:
            method = key[1]
            expected_policy = PruningPolicy.cleanup(
                words=method == "words", passage_strategy="guarded" if method == "words" else method
            )
            row = baseline[key]
            if "error" not in row and row.get("prompt_version") != expected_policy.prompt_version:
                parser.error("Baseline has a different cleanup policy.")
        compare_token_counts = previous.get("server", {}).get("model") == MODEL_NAMES[args.model]

    rows = []
    qa_rows = []
    started_at = datetime.now(UTC).isoformat()
    with httpx.Client(
        base_url=f"http://127.0.0.1:{args.port}", timeout=195, trust_env=False
    ) as client:
        try:
            status = (
                client.get("/api/status", params={"model": args.model}, timeout=5)
                .raise_for_status()
                .json()
            )
        except (httpx.HTTPError, ValueError) as error:
            parser.error(f"Cannot read the local web UI status: {error}")
        if (
            not isinstance(status, dict)
            or status.get("ready") is not True
            or status.get("model") != MODEL_NAMES[args.model]
        ):
            parser.error(f"The local web UI must be ready for {MODEL_NAMES[args.model]}.")
        warm = Case(
            "warmup",
            "warmup",
            "Hello! Backup job A7 failed at noon.",
            False,
            True,
            ("Backup job A7 failed",),
            (),
            ("Hello!",),
            (),
        )
        for method in methods:
            warm_result, _ = evaluate(client, warm, method, model_id=args.model)
            if "error" in warm_result:
                parser.error(f"Warmup for {method} failed: {warm_result['error']}")
        for index, (case, method) in enumerate(jobs, 1):
            row, text = evaluate(client, case, method, model_id=args.model)
            rows.append(row)
            if "error" in row:
                print(f"{case.dataset}/{case.id} ({method}): {row['error']}", flush=True)
            if args.qa_output and case.dataset == QA_DATASET and text is not None:
                qa_rows.append(
                    {k: row[k] for k in ("id", "method", "source_sha256", "elapsed_seconds")}
                    | {"text": text}
                )
            if index % 25 == 0 or index == len(jobs):
                print(f"Completed {index}/{len(jobs)} runs", flush=True)

    report = provenance | {
        "started_at": started_at,
        "server": status,
        "summary": {m: summarize([r for r in rows if r["method"] == m]) for m in methods},
        "rows": rows,
    }
    if baseline is not None:
        report["comparison"] = compare(
            ((baseline[case_key(r), r["method"]], r) for r in rows),
            compare_token_counts=compare_token_counts,
        )
        report["baseline_sha256"] = sha256(args.baseline.read_bytes())
    if "guarded" in methods and len(methods) > 1:
        guarded = {case_key(r): r for r in rows if r["method"] == "guarded"}
        report["versus_guarded"] = compare(
            (guarded[case_key(r)], r) for r in rows if r["method"] != "guarded"
        )
    save_report(args.output, report)
    failed = any("error" in row for row in rows)
    if args.qa_output:
        qa_count = sum(case.dataset == QA_DATASET for case in cases) * len(set(methods) - {"words"})
        if len(qa_rows) == qa_count:
            save_report(
                args.qa_output,
                {"dataset_sha256": sha256((DATASETS / QA_DATASET).read_bytes()), "rows": qa_rows},
            )
        else:
            print("QA export skipped because a QA case failed.")
            failed = True
    print(json.dumps(report["summary"], indent=2))
    for key in ("comparison", "versus_guarded"):
        if key in report:
            print(key, json.dumps(report[key]["by_method"], indent=2))
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
