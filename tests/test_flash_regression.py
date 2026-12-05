"""Offline contracts for scoring and interpreting Flash regression reports."""

import json
import sys

import httpx
import pytest

from benchmarks import flash_latency
from benchmarks import flash_regression as bench

CASE = bench.Case(
    "sample.jsonl",
    "sample",
    "🙂 ID A7. Optional note.",
    True,
    True,
    ("A7",),
    ("ID A7.",),
    ("Optional note",),
    ("Optional note",),
)


def test_suite_includes_frozen_passages_and_matched_word_cases():
    _, datasets, cases = bench.load_suite()
    assert len(datasets) == 13
    assert len(cases) == 128
    assert len({(case.dataset, case.id) for case in cases}) == len(cases)
    assert sum(case.words for case in cases) == 54
    assert all(case.contacts for case in cases if case.words)


@pytest.mark.parametrize("bad_map", [False, True])
def test_run_writes_all_cases_despite_quality_misses_or_row_errors(tmp_path, monkeypatch, bad_map):
    output = tmp_path / "report.json"
    monkeypatch.setattr(sys, "argv", ["flash_regression", "--output", str(output)])
    monkeypatch.setattr(bench, "load_suite", lambda: ("suite", {CASE.dataset: "hash"}, [CASE]))
    native_client = httpx.Client

    def handle(request):
        if request.url.path == "/api/status":
            model_id = request.url.params["model"]
            return httpx.Response(200, json={"model": bench.MODEL_NAMES[model_id], "ready": True})
        payload = json.loads(request.content)
        mode = payload["mode"]
        model_id = payload["model"]
        if model_id == bench.OPENAI_ID:
            assert mode in ("sentences", "words") and not payload["block_first"]
        text = payload["text"]
        measured = text == CASE.text
        start = text.index("Optional") if measured and mode == "words" else 0
        out = text[start:]
        length = len(out) + int(bad_map and measured and payload["block_first"])
        strategy = (
            "keep-veto"
            if mode == "sentences-fast"
            else "block-first"
            if payload["block_first"]
            else "guarded"
        )
        return httpx.Response(
            200,
            json={
                "selected": model_id,
                "model": bench.MODEL_NAMES[model_id],
                "shared_scoring": True,
                "prompt_version": bench.PruningPolicy.cleanup(
                    passage_strategy=strategy
                ).prompt_version,
                "segmenter_version": "test-segmenter",
                "passage_strategy": strategy,
                "mode": "words" if mode == "words" else "sentences",
                "remove_boilerplate": payload["remove_boilerplate"],
                "remove_contact_details": payload["remove_contact_details"],
                "thresholds": {
                    "passage": payload["passage_threshold"],
                    "word": payload["word_threshold"],
                },
                "status": "pruned" if start else "unchanged",
                "reason": "mock",
                "text": out,
                "source_map": [
                    {
                        "source": {"start": start, "end": len(text)},
                        "output": {"start": 0, "end": length},
                    }
                ],
                "stats": {
                    "elapsed_seconds": 5 if start else 0.5,
                    "usage": [
                        {
                            "input_tokens": 100,
                            "output_tokens": 0,
                            "cached_tokens": 20,
                            "cache_write_tokens": 10,
                            "request_id": "unused-id",
                        }
                    ],
                },
                "word_pruning": None,
                "work": {"model_input_tokens": 1000 if start else 100},
            },
        )

    monkeypatch.setattr(
        bench.httpx,
        "Client",
        lambda **kwargs: native_client(transport=httpx.MockTransport(handle), **kwargs),
    )
    assert bench.main() == int(bad_map)
    report = json.loads(output.read_text(encoding="utf-8"))
    rows = {r["method"]: r for r in report["rows"]}
    assert set(rows) == set(bench.METHODS)
    assert "text" not in rows["words"]
    assert rows["words"]["missing_required"] == ["A7"]
    assert rows["words"]["missing_exact"] == ["ID A7."]
    assert rows["words"]["missed_removals"] == ["Optional note"]
    assert rows["words"]["removed_filler_words"] == 0
    assert report["summary"]["block-first"]["errors"] == int(bad_map)
    word_delta = report["versus_guarded"]["by_method"]["words"]
    assert word_delta["delta_model_input_tokens"] == 900
    assert word_delta["median_case_delta_seconds"] == 4.5
    assert word_delta["new_missing_required"] == 1

    comparison_output = tmp_path / "comparison.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "flash_regression",
            "--method",
            "guarded",
            "--baseline",
            str(output),
            "--output",
            str(comparison_output),
        ],
    )
    assert bench.main() == 0
    comparison = json.loads(comparison_output.read_text(encoding="utf-8"))["comparison"]
    assert comparison["paired_cases"] == 1
    assert comparison["by_method"]["guarded"]["output_changes"] == 0

    openai_output = tmp_path / "openai.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "flash_regression",
            "--model",
            bench.OPENAI_ID,
            "--baseline",
            str(output),
            "--output",
            str(openai_output),
        ],
    )
    assert bench.main() == 0
    openai = json.loads(openai_output.read_text(encoding="utf-8"))
    assert set(openai["summary"]) == {"guarded", "words"}
    assert openai["comparison"]["paired_cases"] == 2
    assert openai["comparison"]["by_method"]["guarded"]["delta_model_input_tokens"] is None
    assert openai["rows"][0]["provider_usage"] == [
        {"input_tokens": 100, "output_tokens": 0, "cached_tokens": 20, "cache_write_tokens": 10}
    ]


def test_comparison_distinguishes_recovered_and_new_labels():
    row = {
        "id": "id",
        "dataset": "cases.jsonl",
        "method": "words",
        "missing_required": ["known", "new"],
        "missing_exact": [],
        "missed_removals": [],
        "removed_filler_words": 3,
        "output_characters": 5,
        "elapsed_seconds": 2,
        "work": {"model_input_tokens": None},
        "output_sha256": "output",
        "source_map_sha256": "map",
        "status": "pruned",
    }
    before = row | {"missing_required": ["known", "fixed"], "removed_filler_words": 2}
    [delta] = bench.compare([(before, row)])["rows"]
    assert delta["new_missing_required"] == ["new"]
    assert delta["resolved_missing_required"] == ["fixed"]
    assert delta["delta_removed_filler_words"] == 1
    assert delta["delta_model_input_tokens"] is None


def test_latency_trace_requires_matching_model_token_usage():
    row = {
        "status": "pruned",
        "work": {"requests": 1, "model_input_tokens": 500},
        "timings": [
            {"input_tokens": 500, "decode_calls": 2, "batches": [{"sequence_tokens": [250, 250]}]}
        ],
    }
    flash_latency.validate_timings(row)
    row["timings"][0]["batches"][0]["sequence_tokens"][1] = 200
    with pytest.raises(ValueError, match="do not match"):
        flash_latency.validate_timings(row)
