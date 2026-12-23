"""Independent, benchmark-only additions to the pinned v0.5.0 planner.

Run single-threaded. Only the local study process patches these functions.
The two complete versions run outside the patches.
"""

import importlib.util
import subprocess
import sys
from contextlib import contextmanager
from functools import cache
from unittest.mock import patch

from lessiswise import engine
from lessiswise import inline_pruning as current
from lessiswise.rendering import validate_mapping

from . import run
from .sources import digest
from .transfer import ROOT

VARIANTS = ("gate", "context", "packing", "clauses")
OLD_HASH = "cdcee2a3d0742cdd1059fe575afa95d8fbff30470e9c926c7ccae20fe6dc8bd3"


@cache
def historical():
    code = subprocess.check_output(
        ["git", "show", "v0.5.0:src/lessiswise/inline_pruning.py"], cwd=run.ROOT
    ).replace(b"\r\n", b"\n")
    if digest(code) != OLD_HASH:
        raise ValueError("Unexpected v0.5.0 planner")
    path = ROOT / "planner_050.py"
    path.write_bytes(code)
    spec = importlib.util.spec_from_file_location("lessiswise._planner_050", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    # Share record types so the two implementations can exchange span metadata.
    module._InlinePlan = current._InlinePlan
    module._ScoredSpan = current._ScoredSpan
    return module


@contextmanager
def control(name):
    old = historical()
    if name == "packing":
        # Use the old first selection and antecedent rule. On overflow, only
        # budget ranking and its targeted requests change. Already-fitting
        # outputs (including optional refinement) are copied from baseline.
        with (
            patch.object(current, "_adaptive_selection", old._adaptive_selection),
            patch.object(current, "_with_dependencies", lambda text, spans, **kw: tuple(spans)),
            patch.object(current, "_fit_clauses", lambda *args: None),
        ):
            yield
        return
    with patch.object(engine, "inline_program", old.inline_program):
        if name == "gate":
            targets = old._targets
            with patch.object(
                old, "_targets", lambda t, first, fit: set() if fit else targets(t, first, fit)
            ):
                yield
        elif name == "context":
            merge = old._merge_stages

            def with_context(*args, **kwargs):
                return current._with_dependencies(kwargs["text"], merge(*args, **kwargs))

            with (
                patch.object(old, "_adaptive_selection", current._adaptive_selection),
                patch.object(old, "_with_dependencies", current._with_dependencies),
                patch.object(old, "_merge_stages", with_context),
            ):
                yield
        elif name == "replay":
            yield
        else:
            raise ValueError(name)


def boundary_trial(base, result, spans, case, counter):
    """Only revisit oversize rescues. Leave all scoring and other cuts unchanged."""
    if not base["cap"] or base["tokens"] <= base["cap"]:
        return base
    coverage = result.provenance["coverage"]
    if not coverage.get("budget_rescue"):
        return base
    # All reference workloads have empty caller protections.
    plan = current.Plan((), (), (), ())
    clipped = current._fit_clauses(case.text, plan, tuple(spans), base["cap"], counter, case.goal)
    if not clipped:
        return base
    trial, dropped, _ = clipped
    units = tuple(s.unit for s in trial)
    cuts = dropped | {s.unit.id for s in trial if s.removed}
    output, mapping, _ = current._render_selection(
        case.text, units, cuts, current._protections(case.text, plan, units)
    )
    validate_mapping(case.text, output, mapping)
    return dict(
        base,
        text=output,
        tokens=counter.count(output),
        clipped=True,
        status="pruned",
        copied=[[e.source.start, e.source.end] for e in mapping if e.source],
    )


def evaluate(case, base, invoke, counter):
    """Measure each intervention against the same unmodified baseline."""
    if base["mode"] != "goal":
        raise ValueError("Individual controls are task-directed only")
    spans = []
    decide = current._ScoredSpan.decision

    def capture(span, *args):
        spans.append(span)
        return decide(span, *args)

    with control("replay"), patch.object(current._ScoredSpan, "decision", capture):
        result, record = invoke()
    for k in ("text", "tokens", "calls", "provider_tokens", "stage2", "status", "assessed"):
        if record[k] != base[k]:
            raise ValueError((case.key, base["budget"], k, "baseline replay diverged"))
    if [list(r) for r in record["copied"]] != base["copied"]:
        raise ValueError("Baseline replay source map diverged")
    fit = result.provenance["coverage"]["selection"]["paragraph_fit"]
    arms = {"clauses": boundary_trial(base, result, spans, case, counter)}
    for name in ("gate", "context", "packing"):
        if (name == "gate" and not (base["stage2"] and fit)) or (name == "packing" and fit):
            arms[name] = base
        else:
            with control(name):
                _, arms[name] = invoke()
    return [dict(arms[name], variant=name) for name in VARIANTS]
