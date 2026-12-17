import json

import httpx

from lessiswise.cli import main
from lessiswise.models import text_hash


def test_encoding_without_price_flows_to_both_services_and_cli(monkeypatch, tmp_path, capsys):
    class Counter:
        exact = True

        def __init__(self, encoding):
            self.basis = encoding

        def count(self, text):
            return len(text)

    calls = []
    monkeypatch.setattr("lessiswise.cli.TiktokenCounter", Counter)
    monkeypatch.setattr("lessiswise.api.serve", lambda **kwargs: calls.append(kwargs))
    monkeypatch.setattr("lessiswise.web.serve", lambda **kwargs: calls.append(kwargs))
    monkeypatch.setenv("LESSISWISE_ENCODING", "server-default")
    assert main(["serve", "--backend", "perplexity", "--encoding", "override"]) == 0
    assert main(["web"]) == 0
    assert [c["target"].counter.basis for c in calls] == ["override", "server-default"]
    assert all(c["target"].input_per_million is None for c in calls)
    source, _ = prepare(tmp_path)
    assert (
        main(
            [
                "plan",
                str(source),
                "--provider",
                "perplexity",
                "--encoding",
                "counter",
                "--policy-profile",
                "model-v1",
                "--max-output-tokens",
                "5",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["requests"]


def prepare(tmp_path, text="Hello! My name is George."):
    source = tmp_path / "source.txt"
    source.write_text(text, encoding="utf-8", newline="")
    fixture = tmp_path / "fixture.json"
    fixture.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "source_sha256": text_hash(text),
                "scores": {"s00001.filler": 1, "s00001.information": 0},
            }
        ),
        encoding="utf-8",
    )
    return source, fixture


def test_offline_cli_output_and_private_report(tmp_path, capsys):
    source, fixture = prepare(tmp_path)
    output, report = tmp_path / "cleaned.txt", tmp_path / "report.json"
    assert (
        main(
            [
                "prune",
                str(source),
                "--provider",
                "fixture",
                "--fixture",
                str(fixture),
                "--output",
                str(output),
                "--report",
                str(report),
            ]
        )
        == 0
    )
    assert output.read_text() == "My name is George."
    data = json.loads(report.read_text())
    assert "text" not in data
    assert "George" not in report.read_text()
    assert data["provenance"]["policy"]["calibrated"] is False
    assert source.read_text() == "Hello! My name is George."
    assert "fixture_scores" in capsys.readouterr().err


def test_plan_needs_no_endpoint_key_and_omits_text(tmp_path, capsys, monkeypatch):
    source, _ = prepare(tmp_path)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert main(["plan", str(source), "--provider", "openai"]) == 0
    output = capsys.readouterr().out
    assert "George" not in output
    assert "state" not in json.loads(output)["requests"][0]
    assert main(["plan", str(source), "--provider", "openai", "--include-state"]) == 0
    assert "George" in capsys.readouterr().out


def test_cli_preserves_crlf_in_unchanged_output(tmp_path):
    source, fixture = prepare(tmp_path, "One fact.\r\n\r\nAnother fact.\r\n")
    output = tmp_path / "cleaned.txt"
    assert (
        main(
            [
                "prune",
                str(source),
                "--provider",
                "fixture",
                "--fixture",
                str(fixture),
                "--output",
                str(output),
                "--protect",
                "0:3",
            ]
        )
        == 0
    )
    assert output.read_bytes() == source.read_bytes()


def test_cli_refuses_source_overwrite_even_with_flag(tmp_path, capsys):
    source, fixture = prepare(tmp_path)
    args = ["prune", str(source), "--provider", "fixture", "--fixture", str(fixture)]
    assert main([*args, "--output", str(source), "--overwrite"]) == 2
    assert "source file" in capsys.readouterr().err
    assert main([*args, "--report", str(source), "--overwrite"]) == 2


def test_cli_checks_destinations_before_provider_access(tmp_path, capsys):
    source, _ = prepare(tmp_path)
    output = tmp_path / "existing.txt"
    output.write_text("keep me")
    assert (
        main(
            [
                "prune",
                str(source),
                "--provider",
                "openai",
                "--output",
                str(output),
            ]
        )
        == 2
    )
    assert output.read_text() == "keep me"
    assert "Destination exists" in capsys.readouterr().err


def test_cli_stdin_and_stdout(tmp_path, monkeypatch, capsys):
    import io

    _, fixture = prepare(tmp_path)
    monkeypatch.setattr("sys.stdin", io.StringIO("Hello! My name is George."))
    assert main(["prune", "-", "--provider", "fixture", "--fixture", str(fixture)]) == 0
    assert capsys.readouterr().out == "My name is George."


def test_cli_invalid_goal_and_offsets_are_user_errors(tmp_path, capsys):
    source, fixture = prepare(tmp_path)
    args = ["prune", str(source), "--provider", "fixture", "--fixture", str(fixture)]
    assert main([*args, "--mode", "task-focused"]) == 2
    assert main([*args, "--protect", "0:9999"]) == 2
    assert "9999" not in capsys.readouterr().out


def test_openai_cli_plans_offline_and_uses_decisions(tmp_path, capsys, monkeypatch):
    from test_providers import handler_for

    from lessiswise.providers import OpenAIDecisionsProvider

    source, _ = prepare(tmp_path, "Hello!")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert main(["plan", str(source), "--provider", "openai"]) == 0
    assert json.loads(capsys.readouterr().out)["requests"]
    with httpx.Client(transport=httpx.MockTransport(handler_for())) as client:
        provider = OpenAIDecisionsProvider(api_key="fake-key", client=client)
        monkeypatch.setattr(OpenAIDecisionsProvider, "from_env", lambda **kwargs: provider)
        assert main(["prune", str(source), "--provider", "openai", "--strict"]) == 0
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "fallback" not in captured.err
