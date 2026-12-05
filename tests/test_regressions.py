"""Cases where a superficially valid extraction can violate the public contract."""

import json
import os
from decimal import Decimal

import pytest

from benchmarks.legacy.jev import JevProvider
from lessiswise import ConfigurationError, Pruner, TargetProfile
from lessiswise.cli import main
from lessiswise.models import PriceSchedule, text_hash
from lessiswise.providers import FixtureProvider, OpenAIDecisionsProvider
from lessiswise.rendering import validate_mapping
from lessiswise.segmentation import segment


def test_indented_code_keeps_indentation_and_newline_when_surroundings_are_deleted():
    text = "Hello!\n\n    print(1)\n\nThanks!"
    provider = FixtureProvider(
        {
            "s00001.filler": 1,
            "s00001.information": 0,
            "s00003.filler": 1,
            "s00003.information": 0,
        },
        source_sha256=text_hash(text),
    )
    result = Pruner(provider).prune(text)
    assert result.text == "    print(1)\n"
    code = result.decisions[1]
    assert code.keep
    assert text[code.source.start : code.source.end] == "    print(1)\n"
    validate_mapping(text, result.text, result.source_map, (code.source,))


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
@pytest.mark.parametrize(
    "heading", ["### Issue Description", "Issue Description\n================="]
)
def test_markdown_headings_do_not_protect_all_following_prose(newline, heading):
    text = (
        heading + "\n\nHello support team!\n\nThe backup failed.\n\n"
        "### Error Messages\n\n```text\nVSS timeout.\n```\n\n"
        "- Version 12.3.2\n- Production server\n\n"
        "Do not restart production.\n\nThank you for your help!"
    ).replace("\n", newline)
    units = segment(text)
    social = {"Hello support team!", "Thank you for your help!"}
    candidates = {
        text[unit.source.start : unit.source.end]: unit for unit in units if unit.eligible
    }
    assert social <= candidates.keys()
    assert "The backup failed." in candidates
    scores = {
        f"{unit.id}.{kind}": value
        for passage, unit in candidates.items()
        if passage in social
        for kind, value in (("filler", 1), ("information", 0))
    }
    provider = FixtureProvider(scores, source_sha256=text_hash(text))
    result = Pruner(provider).prune(text)
    assert result.status == "pruned"
    assert all(passage not in result.text for passage in social)
    assert "The backup failed." in result.text
    retained = (
        heading.replace("\n", newline),
        "### Error Messages",
        "```text" + newline + "VSS timeout." + newline + "```",
        "- Version 12.3.2" + newline + "- Production server",
        "Do not restart production.",
    )
    assert all(passage in result.text for passage in retained)
    validate_mapping(text, result.text, result.source_map)
    for unit in units:
        if not unit.eligible:
            assert text[unit.source.start : unit.source.end] in result.text


def test_mid_sentence_deletion_joins_cannot_fuse_words():
    from lessiswise.models import SourceRange
    from lessiswise.rendering import render

    text = "first REMOVE last"
    output, mapping = render(text, (SourceRange(0, 5), SourceRange(13, 17)))
    assert output == "first\nlast"
    validate_mapping(text, output, mapping)


@pytest.mark.parametrize(
    "url",
    [
        "http://localhost.evil.example/v1",
        "ftp://example.com/v1",
        "https://user:password@example.com/v1",
        "https://[invalid",
        "https://example.com:notaport/v1",
    ],
)
def test_endpoint_configuration_rejects_invalid_or_insecure_urls(url):
    with pytest.raises(ConfigurationError):
        OpenAIDecisionsProvider(url=url)


def test_request_plan_labels_heuristic_and_reserves_retry_cost():
    provider = JevProvider(model="jev-1.13.0", pricing=PriceSchedule(Decimal("0.042")))
    plan = Pruner(provider).plan("Hello!")
    assert plan.estimated_cost_usd > 0
    assert "heuristic" in plan.estimate_basis
    report = json.dumps(plan.to_dict())
    assert "Hello" not in report


def test_cost_gate_can_skip_small_work_before_a_request():
    class Counter:
        basis = "test:word-count"
        exact = False

        def count(self, text):
            return len(text.split())

    provider = JevProvider(model="jev-1.13.0", pricing=PriceSchedule(Decimal(10)))
    result = Pruner(provider, target=TargetProfile(Counter(), Decimal("0.01"))).prune("Hello!")
    assert result.reason == "uneconomic_upper_bound"
    assert result.stats.attempts == 0


def test_cli_prevents_output_report_hardlink_collision(tmp_path, capsys):
    source = tmp_path / "source.txt"
    source.write_text("Hello!")
    output, report = tmp_path / "out.txt", tmp_path / "report.json"
    output.write_text("keep me")
    os.link(output, report)
    assert (
        main(
            [
                "prune",
                str(source),
                "--provider",
                "openai",
                "--output",
                str(output),
                "--report",
                str(report),
                "--overwrite",
            ]
        )
        == 2
    )
    assert output.read_text() == "keep me"
    assert "same file" in capsys.readouterr().err
