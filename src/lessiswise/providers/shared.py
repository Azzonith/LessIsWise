"""Shared-state edit formatting used by Flash and the benchmark adapters."""

import json
from typing import Any

from ..errors import ConfigurationError, ResponseError
from ..models import DecisionRequest
from .remote import _unique_object


def compact_edit(original: str, edited: str) -> dict[str, Any]:
    """One exact replacement hunk; no approximate diff or inferred deletion."""
    # Prefix/suffix comparisons run in C rather than scanning every character
    # in Python for every growing request estimate. The resulting hunk is exact.
    start, high = 0, min(len(original), len(edited))
    while start < high:
        middle = (start + high + 1) // 2
        if original[:middle] == edited[:middle]:
            start = middle
        else:
            high = middle - 1
    tail, high = 0, min(len(original), len(edited)) - start
    while tail < high:
        middle = (tail + high + 1) // 2
        if original[-middle:] == edited[-middle:]:
            tail = middle
        else:
            high = middle - 1
    end = len(original) - tail
    replacement = edited[start : len(edited) - tail if tail else len(edited)]
    assert original[:start] + replacement + original[end:] == edited
    return {"start": start, "end": end, "deleted": original[start:end], "replacement": replacement}


def edit_excerpt(original: str, edit: dict[str, Any]) -> tuple[str, str]:
    """Exact containing lines before/after a hunk, including multi-line edits."""
    start, end = edit["start"], edit["end"]
    left = original.rfind("\n", 0, start) + 1
    right = original.find("\n", end)
    if right < 0:
        right = len(original)
    return (
        original[left:right],
        original[left:start] + edit["replacement"] + original[end:right],
    )


def format_shared_questions(
    request: DecisionRequest,
    *,
    max_questions: int,
    temperature: float | None = None,
    choice_temperature: float | None = None,
) -> tuple[dict[str, Any], list[tuple[str, int, int]]]:
    if not 1 <= len(request.questions) <= max_questions:
        raise ConfigurationError("Shared request exceeds the configured question batch size.")
    try:
        state = json.loads(request.state, object_pairs_hook=_unique_object)
    except ValueError:
        raise ResponseError("Malformed shared decision state.") from None
    if not isinstance(state, dict) or not isinstance(state.get("original"), str):
        raise ConfigurationError("Shared scoring requires an indexed original and proposed edits.")
    edits = state.get("edits")
    if not isinstance(edits, list):
        raise ConfigurationError("Shared proposed edits are missing.")
    index = {}
    for entry in edits:
        if (
            not isinstance(entry, dict)
            or not isinstance(entry.get("id"), str)
            or entry["id"] in index
            or not isinstance(entry.get("after"), str)
            or not isinstance(entry.get("parent_passage", ""), str)
            or not isinstance(entry.get("parent_after", ""), str)
        ):
            raise ConfigurationError("Invalid shared proposed edit.")
        index[entry["id"]] = {
            "id": entry["id"],
            "selected": entry.get("selected", ""),
            "after": entry["after"],
            "parent_passage": entry.get("parent_passage", ""),
            "parent_after": entry.get("parent_after", ""),
        }
    stripped = [
        q.instructions.removeprefix(f"For the proposed edit with id {q.unit_id}, ")
        for q in request.questions
    ]
    # Keep the source readable and the actual policy in each question.
    # Passage decisions need no collection of hypothetical deleted documents.
    context = "Original message:\n" + state["original"]
    compares_edits = any(
        entry.get("assessment") not in ("passage_role_edit", "word_candidate_ranking")
        for entry in edits
    )
    if compares_edits:
        if len(edits) == 1:
            context += "\n\nEdited message:\n" + edits[0]["after"]
    if state.get("goal") is not None:
        context += "\n\nUser context:\n" + str(state["goal"])
    slots: list[dict[str, Any]] = []
    readouts = []
    seen = {}
    for q, instructions in zip(request.questions, stripped, strict=True):
        if q.unit_id not in index:
            raise ConfigurationError("A shared question references an unknown edit.")
        options = q.options or ("no", "yes")
        key = (q.unit_id, instructions, options)
        if key not in seen:
            seen[key] = len(slots)
            local_edit = ""
            if compares_edits and len(edits) > 1:
                before, after = edit_excerpt(
                    state["original"],
                    compact_edit(state["original"], index[q.unit_id]["after"]),
                )
                local_edit = (
                    "\nExact local edit, independently applied to the original. "
                    "All text outside this excerpt stays unchanged.\nBefore: "
                    + json.dumps(before, ensure_ascii=False)
                    + "\nAfter: "
                    + json.dumps(after, ensure_ascii=False)
                )
            slot_instructions = instructions
            if index[q.unit_id]["parent_passage"]:
                slot_instructions += "\nEnclosing passage: " + json.dumps(
                    index[q.unit_id]["parent_passage"], ensure_ascii=False
                )
            if index[q.unit_id]["parent_after"] and q.name.endswith(
                (".information", ".keep_confirmation")
            ):
                slot_instructions += "\nEnclosing passage after deletion: " + json.dumps(
                    index[q.unit_id]["parent_after"], ensure_ascii=False
                )
            slot_instructions += "\nSelected span: " + json.dumps(
                index[q.unit_id]["selected"], ensure_ascii=False
            )
            slots.append(
                {
                    "id": f"slot{len(slots)}",
                    "instructions": slot_instructions + local_edit,
                    "options": list(options),
                    "temperature": choice_temperature if q.options else temperature,
                }
            )
        option_index = q.option_index if q.options else 1
        assert option_index is not None
        readouts.append((q.name, seen[key], option_index))
    return {"context": context, "questions": slots}, readouts
