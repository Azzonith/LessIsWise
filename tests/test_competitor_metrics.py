"""Keep compression diagnostics distinct from factual or semantic accuracy."""

import pytest

from benchmarks.compare_llmlingua import measure, summarize


class CharacterCounter:
    def encode(self, text, **kwargs):
        return list(text)


def test_spacing_is_tolerated_but_lost_negation_is_detected():
    case = {
        "id": "negation",
        "text": "Do not restart node N7; it is the active leader.",
        "retain": ["Do not restart node N7"],
    }
    spaced = measure(
        case, "Do not restart node N7 ; it is the active leader .", "x", 0, CharacterCounter()
    )
    lost = measure(case, "Do restart node N7; it is the active leader.", "x", 0, CharacterCounter())
    assert spaced["missing_required_fragments"] == []
    assert lost["missing_required_fragments"] == ["Do not restart node N7"]


def test_exact_material_checks_do_not_claim_configuration_values_were_lost():
    case = {
        "id": "configuration",
        "text": "retry_count=0\nfail_open=false",
        "retain": ["retry_count=0", "fail_open=false"],
        "exact": ["retry_count=0\nfail_open=false"],
    }
    row = measure(case, " retry_count=0\n fail_open=false", "x", 0, CharacterCounter())
    assert row["missing_required_fragments"] == []
    assert row["missing_exact_material"] == [case["text"]]


def test_corpus_reduction_weights_long_and_short_documents_by_token_count():
    long = {"id": "long", "text": "a" * 100, "retain": []}
    short = {"id": "short", "text": "b", "retain": ["b"]}
    rows = [
        measure(long, "", "x", 1, CharacterCounter()),
        measure(short, "b", "x", 1, CharacterCounter()),
    ]
    summary = summarize(rows)[0]
    assert summary["token_reduction"] == pytest.approx(100 / 101)
    assert summary["passed_required_checks"] == 1
    assert summary["cases_with_missing_checks"] == 0
