"""Offline contract checks. The research corpora and model weights stay outside CI."""

import json

import pytest

from benchmarks.cross_domain import cases, report, sources
from benchmarks.cross_domain.reader import score
from benchmarks.cross_domain.run import CLEAN, GOAL, MAIN, OTHER


def test_released_benchmark_still_includes_every_baseline():
    assert set(GOAL) == {"sentence", "paragraph", "two_stage", "adaptive", "selective", "evidence"}
    assert tuple(MAIN) == (*GOAL, *CLEAN)
    assert len(set(MAIN + OTHER)) == 15


def test_offsets_ignore_whitespace_but_never_credit_a_duplicate_from_another_source():
    case = cases.blocks(
        "example", "1", ["identical", "identical", "ñ  µ"], {1, 2}, "keep", multiple=True
    )
    assert case.sources == ("0", "1", "2")
    first = report.overlap(case, [(0, 9)])
    assert first["miss"] == 1 and first["recall"] == 0 and first["density"] == 0
    second = report.overlap(case, [(11, 20), (22, 23), (25, 26)])
    assert second["whole"] == 2
    assert second["complete"] == second["recall"] == second["density"] == 1
    assert report.overlap(case, [])["density"] == 0
    with pytest.raises(ValueError):
        report.overlap(case, [(0, 12), (11, 20)])


def test_labeled_rows_keep_the_correct_text_after_table_insertion():
    table = dict(
        id="doc",
        pre_text=["Intro."],
        post_text=["Later."],
        table=[["name", "2025"], ["Ada", "1"]],
        qa=dict(gold_inds={"table_1": "", "text_1": ""}, question="Which year?"),
    )
    (case,) = cases.documents(lambda page: [table] if page == "tables" else [])
    assert [case.text[a:b] for a, b in case.references] == ["Ada | 1", "Later."]
    assert "Later." not in case.goal


@pytest.mark.parametrize("index", ["text_-1", "text_2", "table_1", "table_-1"])
def test_invalid_financial_labels_never_select_a_different_row(index):
    table = dict(
        id="bad",
        pre_text=["Before"],
        post_text=["After"],
        table=[["Heading"]],
        qa=dict(gold_inds={"table_0": "", index: ""}, question="Which row?"),
    )
    assert not list(cases.documents(lambda page: [table] if page == "tables" else []))


def test_meeting_holdout_rejects_repeated_long_turns(monkeypatch):
    from benchmarks.cross_domain import holdout

    def meeting(key, statement):
        return cases.blocks("meetings", key, [statement, key], {0}, "query")

    shared = "A repeated turn from an earlier development study."
    new = "A different discussion that is available for this study."
    stream = [meeting("1", shared.upper()), meeting("2", new), meeting("3", new)]
    monkeypatch.setattr(cases, "meetings", lambda *args, **kwargs: iter(stream))
    assert list(holdout.meeting_cases([meeting("0", shared)])) == [stream[1]]


def test_agent_labels_are_the_last_action_and_observation():
    def turn(role, text):
        return {"role": role, "text": text}

    seq = [
        turn("system", "start"),
        turn("user", "task"),
        turn("ai", "prose"),
        turn("user", "old"),
        turn("ai", "Reason\n" + "\x60" * 3 + "sh\npwd\n" + "\x60" * 3),
        turn("user", "/home/a"),
    ]
    (case,) = cases.agents(lambda _: [dict(trajectory=seq, instance_id="id")])
    assert [case.text[a:b] for a, b in case.references] == ["pwd", "/home/a"]


def test_meeting_evidence_uses_inclusive_turn_indices(tmp_path):
    meeting = dict(
        meeting_transcripts=[dict(speaker="Ann", content=s) for s in ("a", "b", "c", "d")],
        specific_query_list=[dict(query="which?", relevant_text_span=[["1", "2"]])],
    )
    (tmp_path / "meetings").write_text(json.dumps(meeting), "utf8")
    (case,) = cases.meetings(tmp_path)
    assert [case.text[a:b] for a, b in case.references] == ["Ann: b", "Ann: c"]


def test_loader_refuses_changed_and_truncated_data(tmp_path, monkeypatch):
    path = tmp_path / "raw"
    path.mkdir()
    (path / "sample").write_bytes(b"edited")
    monkeypatch.setattr(sources, "SOURCES", {"sample": {"url": "unused", "sha256": "wrong"}})
    with pytest.raises(ValueError, match="source changed"):
        sources.prepare(tmp_path)
    data = {"rows": [{"row": {}, "row_idx": 0, "truncated_cells": ["text"]}]}
    monkeypatch.setattr(sources, "fetch", lambda _: json.dumps(data).encode())
    with pytest.raises(ValueError, match="truncated"):
        sources.download("web", "https://example.test?offset=0&length=1")
    with pytest.raises(ValueError, match="indices"):
        sources.download("web", "https://example.test?offset=1&length=1")


def test_summary_rejects_missing_and_duplicate_arms():
    case = cases.Case("tiny", "id", "text", "keep", ((1, 3),))
    data = dict(
        version="0.4.0",
        case=case.fingerprint,
        domain="tiny",
        input_tokens=4,
        results=[dict(mode=k, cap=None) for k in OTHER],
    )
    data["results"][-1] = data["results"][0]

    class Counter:
        count = staticmethod(len)

    with pytest.raises(ValueError, match="duplicate"):
        report.verify(case, data, True, Counter())
    with pytest.raises(ValueError, match="Unpaired"):
        report.common_fit({k: [{"case": k, "over": 0}] for k in GOAL})


def test_unicode_qa_and_unpruned_baseline():
    case = cases.Case("multilingual", "key", "¿Él?", "keep", ((1, 3),), "¿Quién?", ("Él", "ella"))
    assert score(case, "él.") == (1, 1.0)
    assert score(case, "Ella") == (1, 1.0)
    assert score(case, "el") == (0, 0.0)
    baseline = report.measure(case, report.original(case, 3), 3)
    assert baseline["cut"] == baseline["calls"] == 0
    assert baseline["complete"] == 1


def test_common_fit_excludes_the_same_overflow_case_from_every_policy():
    arms = {}
    for mode in GOAL:
        rows = []
        for key in ["fits", "over"]:
            case = cases.Case("tiny", key, "text", "keep", ((1, 3),))
            record = report.original(case, 4)
            if mode == "evidence" and key == "over":
                record["cap"] = 2
            rows.append(report.measure(case, record, 4))
        arms[mode] = rows
    stats = report.summary(arms["evidence"])
    assert stats["over"] == 1 and stats["complete"] == 2 and stats["fit_and_complete"] == 1
    for eligible in report.common_fit(arms).values():
        assert eligible["n"] == eligible["complete"] == 1
        assert eligible["over"] == 0


def test_unified_benchmark_only_sends_task_metadata_to_the_focused_run():
    from test_inline_limits import PricedProvider
    from test_inline_pruning import WordCounter

    from benchmarks.cross_domain.unified import candidate
    from lessiswise import Pruner, TargetProfile

    case = cases.blocks(
        "example", "id", ["First.", "Second."], {1}, "Find the evidence.", multiple=True
    )
    provider = PricedProvider(keep_scores={"First": 0.4, "Second": 0.3})
    counter = WordCounter()
    with Pruner(provider, target=TargetProfile(counter)) as engine:
        selected = candidate(engine, case, "unified", None, counter)
        clean = candidate(engine, case, "unified_cleanup", None, counter)
        with pytest.raises(ValueError):
            candidate(engine, case, "adaptive", None, counter)
    assert case.goal in provider.requests[0].state
    assert case.goal not in provider.requests[1].state
    assert selected["text"] == case.text and clean["text"] == ""
    assert selected["calls"] == clean["calls"] == 1


def test_candidate_report_rejects_mixed_versions_and_duplicate_budget_arms():
    from benchmarks.cross_domain.unified import CANDIDATE

    class Counter:
        count = staticmethod(len)

    case = cases.Case("tiny", "id", "text", "goal", ((1, 3),))
    records = [
        {**report.original(case, 4), "mode": mode, "cap": cap}
        for cap in (None, 2)
        for mode in CANDIDATE
    ]
    data = dict(
        version="0.5.0", case=case.fingerprint, domain=case.domain, input_tokens=4, results=records
    )
    with pytest.raises(ValueError, match="Mixed version"):
        report.verify(case, data, False, Counter())
    report.verify(case, data, False, Counter(), version="0.5.0", modes=CANDIDATE)
    records[-1] = records[0]
    with pytest.raises(ValueError, match="duplicate"):
        report.verify(case, data, False, Counter(), version="0.5.0", modes=CANDIDATE)


def test_paired_report_credits_real_density_gain_and_checks_identity():
    case = cases.Case("tiny", "id", "ab cd", "goal", ((0, 2),))
    original = report.original(case, 5)
    before = report.measure(case, original, 5)
    after = report.measure(case, {**original, "text": "ab", "copied": [(0, 2)], "tokens": 2}, 5)
    change = report.paired([after], [before])
    assert change["density"]["interval"] == [50, 50]
    assert change["recall"]["delta"] == 0 and change["changed"] == 1
    with pytest.raises(ValueError, match="Unpaired"):
        report.paired([{**after, "case": "unrelated"}], [before])


def test_dashboard_escapes_embedded_report(tmp_path):
    from benchmarks.cross_domain.unified import dashboard

    output = tmp_path / "report.html"
    dashboard({"reader": "</script><script>unexpected()"}, output)
    html = output.read_text("utf8")
    assert "REPORT_JSON" not in html
    assert "</script><script>unexpected()" not in html
    assert 'unified_cleanup:"Unified cleanup"' in html


def test_transfer_budgets_round_down_without_a_zero_cap():
    from benchmarks.cross_domain.transfer_run import BUDGETS, cap_for

    assert [cap_for(11, b) for b in BUDGETS] == [None, 8, 5, 2]
    assert cap_for(1, "25") == 1


def test_holdout_requires_exactly_two_versions_and_rejects_cached_development_data(tmp_path):
    from types import SimpleNamespace

    from benchmarks.cross_domain import transfer_report as tr

    case = cases.Case("tiny", "sample", "a", "task", ((0, 1),))
    study = SimpleNamespace(ROOT=tmp_path, EXPECTED="fresh")
    for arm, version in (("baseline", "0.5.0"), ("candidate", "0.6.0")):
        rows = [
            dict(
                mode=m,
                budget=b,
                cap=tr.cap_for(1, b),
                status="unchanged",
                assessed=True,
                tokens=1,
                text="a",
                copied=[[0, 1]],
            )
            for m in ("goal", "cleanup")
            for b in tr.BUDGETS
        ]
        data = dict(
            version=version,
            domain="tiny",
            input_tokens=1,
            case=case.fingerprint,
            arm=arm,
            suite=study.EXPECTED,
            results=rows,
        )
        path = tmp_path / arm / (case.fingerprint + ".json")
        path.parent.mkdir()
        path.write_text(json.dumps(data), "utf8")
        assert len(tr.records(case, arm, len, study=study)[1]) == 8
        path.write_text(json.dumps(dict(data, suite="development")), "utf8")
        with pytest.raises(ValueError, match="wrong case, sample or arm"):
            tr.records(case, arm, len, study=study)
        data["controls"] = [dict(rows[0], variant="gate")]
        path.write_text(json.dumps(data), "utf8")
        with pytest.raises(ValueError, match="unknown or repeated"):
            tr.records(case, arm, len, study=study)


@pytest.mark.parametrize("error", ["repeat", "coordinates", "budget", "version", "partial"])
def test_transfer_matrix_rejects_bad_pairs(monkeypatch, error):
    from benchmarks.cross_domain import transfer_report as tr

    case = cases.Case("tiny", "id", "aaaba", "goal", ((0, 1),))
    data = dict(version="0.6.0", domain="tiny", input_tokens=5, results=[], controls=[])
    for mode in ("goal", "cleanup"):
        for budget in tr.BUDGETS:
            row = dict(
                mode=mode,
                budget=budget,
                cap=tr.cap_for(5, budget),
                assessed=True,
                status="pruned",
                tokens=2,
                text="aa",
                copied=[[0, 1], [1, 2]],
            )
            data["results"].append(row)
            if mode == "goal":
                data["controls"].extend(dict(row, variant=v) for v in tr.VARIANTS)
    monkeypatch.setattr(tr, "read_case", lambda *_, **kw: data)
    _, checked = tr.records(case, "candidate", len)
    assert len(checked) == 24
    if error == "repeat":
        data["controls"][-1] = data["controls"][0]
    elif error == "coordinates":
        data["results"][0]["copied"] = [[0, 1], [0, 1]]
    elif error == "budget":
        data["results"][0]["cap"] = 5
    elif error == "version":
        data["version"] = "0.5.0"
    elif error == "partial":
        data["results"][0]["assessed"] = False
    with pytest.raises(ValueError):
        tr.records(case, "candidate", len)


def test_individual_controls_restore_production_hooks_on_failure(monkeypatch):
    from types import SimpleNamespace

    from benchmarks.cross_domain import transfer_controls as tc

    original = tc.current._with_dependencies
    plan = tc.engine.inline_program
    standin = SimpleNamespace(
        inline_program=object(), _adaptive_selection=object(), _targets=object()
    )
    monkeypatch.setattr(tc, "historical", lambda: standin)
    for name in ("gate", "packing"):
        with pytest.raises(RuntimeError), tc.control(name):
            assert (
                tc.engine.inline_program is not plan
                or tc.current._with_dependencies is not original
            )
            raise RuntimeError("interrupted")
        assert tc.current._with_dependencies is original
        assert tc.engine.inline_program is plan
