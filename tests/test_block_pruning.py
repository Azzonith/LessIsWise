"""Hierarchy, deferred inference, protections and source-map contracts; not model accuracy."""

import asyncio
import json
from dataclasses import replace

import pytest
from test_boilerplate_scope import ScopedProvider

from lessiswise import AsyncPruner, ExecutionLimits, Pruner, PruningPolicy, SourceRange
from lessiswise.block_pruning import BLOCK_NAMES, block_units
from lessiswise.rendering import validate_mapping


class BlocksProvider(ScopedProvider):
    def __init__(self, actions=None, boilerplate=(), *, vetoes=(), final_reject=False, **kwargs):
        super().__init__(boilerplate, **kwargs)
        self.actions = actions or {}
        self.vetoes = set(vetoes)
        self.final_reject = final_reject
        self.questions = []
        self.capabilities = replace(self.capabilities, supports_shared_scoring=True)

    def evaluate(self, request, **kwargs):
        response = super().evaluate(request, **kwargs)
        self.questions.extend(request.questions)
        entries = {e["id"]: e for e in json.loads(request.state)["edits"]}
        answers = dict(response.answers)
        for q in request.questions:
            selected = entries[q.unit_id]["selected"].strip()
            if q.name.endswith(tuple("." + n for n in BLOCK_NAMES)):
                chosen = self.actions.get(selected, "keep")
                vector = (
                    chosen
                    if isinstance(chosen, tuple)
                    else tuple(0.98 if n == "block_" + chosen else 0.01 for n in BLOCK_NAMES)
                )
                answers[q.name] = vector[q.option_index]
            elif q.unit_id.startswith("b") and q.name.endswith((".information", ".author_intent")):
                answers[q.name] = 0.9 if selected in self.vetoes else 0.01
            elif q.unit_id.startswith("s"):
                if q.options:
                    chosen = 1 if selected in self.boilerplate else 0
                    answers[q.name] = (
                        1 - 0.01 * (len(q.options) - 1) if q.option_index == chosen else 0.01
                    )
                else:
                    answers[q.name] = 0.9 if selected in self.vetoes else 0.01
            if self.final_reject and q.unit_id == "material_check":
                answers[q.name] = 0.98 if q.option_index == 2 else 0.01
        return replace(response, answers=answers)


def policy(**kwargs):
    return PruningPolicy.model_driven(
        shared_scoring=True, passage_strategy="block-first", remove_boilerplate=True, **kwargs
    )


def test_paragraphs_lists_headings_crlf_and_fences_group_without_semantic_labels():
    text = (
        "First list:\r\n- A: 1\r\n- B: 2\r\nSecond list:\r\n- C: 3\r\n"
        "\r\n```\r\nHi.\r\n\r\nBye.\r\n```\r\n\r\nTail."
    )
    units = block_units(text, ())
    assert [text[u.source.start : u.source.end] for u in units] == [
        "First list:\r\n- A: 1\r\n- B: 2",
        "Second list:\r\n- C: 3",
        "```\r\nHi.\r\n\r\nBye.\r\n```",
        "Tail.",
    ]
    assert units[2].kind == "structured_block"


def test_uniform_list_gets_one_block_decision_and_no_fine_calls():
    text = "Environment:\n- Host: A7\n- Version: 12.1\n- Address: 10.0.0.8"
    provider = BlocksProvider()
    result = Pruner(provider, policy=policy()).prune(text)
    assert result.text == text
    assert not any(q.unit_id.startswith("r") for q in provider.questions)
    assert len({q.unit_id for q in provider.questions if q.unit_id.startswith("b")}) == 1
    audit = result.provenance["word_pruning"]["block_pruning"]
    assert audit["block_count"] == 1 and audit["refinement_passages"] == 0


def test_mixed_block_refines_only_itself_with_full_document_context():
    mixed = "Hello there. Server C7 fails. Retry failed. Goodbye now."
    text = mixed + "\n\nEnvironment:\n- Version: 12.1\n- Host: C7\n- Enabled: false"
    provider = BlocksProvider({mixed: "refine"}, ["Hello there.", "Goodbye now."])
    result = Pruner(provider, policy=policy()).prune(text)
    assert (
        result.text == "Server C7 fails. Retry failed.\n\nEnvironment:\n"
        "- Version: 12.1\n- Host: C7\n- Enabled: false"
    )
    assert all(call["original"] == text for call in provider.calls)
    refined = [e["selected"] for c in provider.calls for e in c["edits"] if e["id"].startswith("r")]
    assert refined and all("Version:" not in item for item in refined)
    validate_mapping(text, result.text, result.source_map)


def test_guard_veto_on_whole_block_triggers_refinement_instead_of_deletion():
    text = "Hello there. Server C7 fails. Retry failed. Keep the log."
    provider = BlocksProvider({text: "remove"}, ["Hello there."], vetoes=[text])
    result = Pruner(provider, policy=policy()).prune(text)
    assert result.text == "Server C7 fails. Retry failed. Keep the log."
    block = result.provenance["word_pruning"]["block_pruning"]["blocks"][0]
    assert block["initial_action"] == "remove" and block["action"] == "refined"


@pytest.mark.parametrize(
    ("kept_before", "removable", "kept_after"),
    [
        ("  > Error on A7.\r\n  >\r\n", "  > Best wishes!\r\n", "  > Retry failed.\r\n"),
        ("| State | Note |\n| --- | --- |\n| A7 | Error |\n", "| — | Thanks |\n", ""),
        ("State | Note\n--- | ---\nA7 | Error\n", "— | Thanks\n", ""),
        ("```python\n    update()\n", "    # Best wishes!\n", "    verify()\n```\n"),
    ],
)
def test_structured_refinement_drops_only_selected_lines(kept_before, removable, kept_after):
    text = kept_before + removable + kept_after
    provider = BlocksProvider({text.strip(): "refine"}, [removable.strip()])
    result = Pruner(provider, policy=policy()).prune(text)
    assert result.text == kept_before + kept_after
    audit = result.provenance["word_pruning"]["block_pruning"]
    assert audit["blocks"][0]["action"] == "refined"
    assert audit["refinement_shared_guard_batch"]
    validate_mapping(text, result.text, result.source_map)


def test_structured_lines_receive_the_model_veto_and_respect_caller_protections():
    required = "    values = load_configuration()"
    protected_line = "    # User-protected wording."
    text = f"```python\n{required}\n{protected_line}\n    update(values)\n```"
    start = text.index(protected_line)
    protected = (SourceRange(start, start + len(protected_line)),)
    provider = BlocksProvider(
        boilerplate=[required.strip(), protected_line.strip()], vetoes=[required.strip()]
    )
    result = Pruner(provider, policy=policy()).prune(text, protected_ranges=protected)
    assert result.text == text
    assert any("behavior or validity" in q.instructions for q in provider.questions)
    assert all(
        protected_line not in e["selected"]
        for c in provider.calls
        for e in c["edits"]
        if e["id"].startswith("s")
    )
    validate_mapping(text, result.text, result.source_map, protected)


@pytest.mark.parametrize("vector", [(0.05, 0.9, 0.05), (0.34, 0.33, 0.33)])
def test_uncertain_or_tied_coarse_removal_refines(vector):
    text = "Hello there. Keep this case. Retry failed. Keep the log."
    provider = BlocksProvider({text: vector}, ["Hello there."])
    result = Pruner(provider, policy=policy()).prune(text)
    assert result.text == "Keep this case. Retry failed. Keep the log."
    assert result.provenance["word_pruning"]["block_pruning"]["refined_blocks"] == 1


def test_late_refinement_budget_keeps_the_unexamined_block():
    text = "Hello there. Keep this case. Retry failed. Keep the log."
    provider = BlocksProvider({text: "refine"}, ["Hello there."])
    result = Pruner(
        provider, policy=policy(), limits=ExecutionLimits(max_provider_requests=3)
    ).prune(text)
    assert result.text == text
    assert not any(q.unit_id.startswith("r") for q in provider.questions)
    assert (
        result.provenance["word_pruning"]["block_pruning"]["refinement_skip_reason"]
        == "request_budget"
    )


def test_initial_budget_fails_before_any_model_call():
    provider = BlocksProvider()
    result = Pruner(
        provider, policy=policy(), limits=ExecutionLimits(max_provider_requests=1)
    ).prune("Keep this case.")
    assert result.status == "skipped" and not provider.calls


def test_protected_child_does_not_prevent_cleaning_the_other_lines():
    text = "Hello there.\r\nID: AB-42\r\nGoodbye now."
    protected = (SourceRange(text.index("AB-42"), text.index("AB-42") + 5),)
    provider = BlocksProvider(boilerplate=["Hello there.", "Goodbye now."])
    result = Pruner(provider, policy=policy()).prune(text, protected_ranges=protected)
    assert result.text == "ID: AB-42\r\n"
    assert not any(q.unit_id.startswith("b") for q in provider.questions)
    validate_mapping(text, result.text, result.source_map, protected)


def test_review_guard_keeps_the_complete_original_without_refining():
    text = "Review this wording.\n\nHello there. Goodbye now."
    provider = BlocksProvider({"Hello there. Goodbye now.": "remove"}, meta_review=True)
    result = Pruner(provider, policy=policy()).prune(text)
    assert result.text == text
    assert len(provider.calls) == 1


def test_final_review_rolls_back_coarse_deletion_and_audit():
    text = "Keep this case.\n\nGeneric notice."
    provider = BlocksProvider(
        {"Generic notice.": "remove"}, boilerplate=["Generic notice."], final_reject=True
    )
    result = Pruner(provider, policy=policy()).prune(text)
    assert result.text == text and all(d.keep for d in result.decisions)
    audit = result.provenance["word_pruning"]
    assert audit["scope_removals"] == []
    assert audit["block_pruning"]["output_rolled_back"]


@pytest.mark.parametrize("asynchronous", [False, True])
def test_word_stage_sees_only_retained_block_output_with_sync_async_parity(asynchronous):
    text = "Generic notice.\n\nKeep this case."
    provider = BlocksProvider(
        {"Generic notice.": "remove"}, boilerplate=["Generic notice."], fine_after=["Keep case."]
    )
    selected = PruningPolicy.word_pruning(
        shared_scoring=True, passage_strategy="block-first", remove_boilerplate=True
    )

    async def run():
        async with AsyncPruner(provider, policy=selected) as p:
            return await p.prune(text)

    result = asyncio.run(run()) if asynchronous else Pruner(provider, policy=selected).prune(text)
    assert result.text == "Keep case."
    calls = [c for c in provider.calls if c["edits"][0]["id"].startswith(("e", "review"))]
    assert calls and all("Generic notice." not in c["original"] for c in calls)
    validate_mapping(text, result.text, result.source_map)
