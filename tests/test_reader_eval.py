"""Reader independence, conservative scoring, and paired QA accounting."""

import json
from hashlib import sha256

import httpx
import pytest

from benchmarks.reader_eval import LocalReader, correct_answer, load_variant, summarize


def profile():
    return {"server": {"host": "127.0.0.1", "port": 8091, "alias": "reader"}}


def questions():
    return [{"id": "q", "question": "Which host failed?", "answers": ["GOLD_NOT_FOR_READER"]}]


def test_reader_receives_only_the_context_and_questions():
    with httpx.Client() as client:
        reader = LocalReader(profile(), client)
        payload = reader.payload("Host H8 failed.", questions())
    visible = json.loads(payload["messages"][1]["content"])
    assert visible == {
        "document": "Host H8 failed.",
        "questions": [{"id": "q", "question": "Which host failed?"}],
    }
    assert "GOLD_NOT_FOR_READER" not in json.dumps(payload)
    assert payload["temperature"] == 0 and payload["cache_prompt"] is False


@pytest.mark.parametrize(
    "content,finish",
    [('{"q":"H8"}', "length"), ('{"other":"H8"}', "stop"), ('{"q":8}', "stop"), ("bad", "stop")],
)
def test_unusable_reader_responses_count_as_errors(content, finish):
    def handler(request):
        return httpx.Response(
            200,
            json={"choices": [{"finish_reason": finish, "message": {"content": content}}]},
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = LocalReader(profile(), client).answer("Host H8 failed.", questions())
    assert result["error"] is not None and result["answers"] == {}


def test_scoring_preserves_negation_bounds_and_internal_numeric_punctuation():
    assert correct_answer(" H8. ", ["h8"])
    assert correct_answer("the validator", ["validator", "the validator"])
    assert not correct_answer("can write", ["cannot write"])
    assert not correct_answer("at least 7", ["at most 7"])
    assert not correct_answer("12", ["1.2"])


def test_reader_rejects_an_external_endpoint():
    config = profile()
    config["server"]["host"] = "example.test"
    with httpx.Client() as client, pytest.raises(ValueError, match="loopback"):
        LocalReader(config, client)


def test_paired_summary_separates_reader_baseline_errors_from_new_compression_errors():
    rows = []
    for method, answers in [("unpruned", [True, False]), ("compressed", [False, True])]:
        rows.append(
            {
                "id": "document",
                "method": method,
                "questions": [{"id": str(i), "correct": v} for i, v in enumerate(answers)],
                "reader": {"error": None, "usage": {}, "elapsed_seconds": 1},
                "source_tokens": 100,
                "context_tokens": 100 if method == "unpruned" else 50,
                "compression_seconds": 0 if method == "unpruned" else 2,
            }
        )
    result = next(row for row in summarize(rows) if row["method"] == "compressed")
    assert result["accuracy"] == 0.5
    assert result["newly_incorrect_vs_unpruned"] == 1
    assert result["newly_correct_vs_unpruned"] == 1
    assert result["paired_accuracy_delta"] == 0
    assert result["token_reduction"] == 0.5
    assert result["median_compression_plus_reader_seconds"] == 3


def test_variant_from_another_dataset_is_rejected(tmp_path):
    dataset = tmp_path / "dataset.jsonl"
    dataset.write_text("{}\n", encoding="utf-8")
    variant = tmp_path / "variant.json"
    variant.write_text(json.dumps({"dataset_sha256": "different"}), encoding="utf-8")
    with pytest.raises(ValueError, match="identical QA dataset"):
        load_variant(f"candidate:liw-fast={variant}", dataset, [])


@pytest.mark.parametrize("brand", ["liw", "lesswise"])
def test_variant_uses_liw_selector_with_current_or_archived_reports(tmp_path, brand):
    dataset = tmp_path / "dataset.jsonl"
    case = {"id": "ticket", "text": "Host H8 failed."}
    dataset.write_text(json.dumps(case), encoding="utf-8")
    variant = tmp_path / "variant.json"
    row = dict(
        case, method=f"{brand}-fast", source_sha256=sha256(case["text"].encode()).hexdigest()
    )
    policy = {"profile": "model-v1"}
    variant.write_text(
        json.dumps(
            {
                "dataset_sha256": sha256(dataset.read_bytes()).hexdigest(),
                "rows": [row],
                brand: {"policy": policy},
            }
        ),
        encoding="utf-8",
    )

    label, rows, metadata = load_variant(f"candidate:liw-fast={variant}", dataset, [case])
    assert label == "candidate" and rows == {case["id"]: row}
    assert metadata["method"] == "liw-fast" and metadata["policy"] == policy
