"""Post-hoc sensitivity at the final budget decision, holding inference fixed."""

from collections import defaultdict
from dataclasses import asdict, replace
from statistics import mean
from unittest.mock import patch

from lessiswise import Pruner, TargetProfile, TiktokenCounter, _budget
from lessiswise import inline_pruning as ip
from lessiswise.providers.flash import FlashV13IsolatedProvider

from . import report, run
from .sources import canonical, digest
from .transfer import ROOT, suite
from .transfer_run import invoke, read_case, restore


class Replay:
    name = "pplx-flash-isolated"
    pricing = None
    capabilities = replace(
        FlashV13IsolatedProvider.capabilities, preferred_passage_guard_batch_tokens=8192
    )

    def estimate_request_tokens(self, request):
        key = digest(canonical(asdict(request)))
        if key in self.cache:
            return self.cache[key][0].usage.input_tokens
        # A proposed layout that was never submitted. Do not query another model.
        return 2 * self.capabilities.max_context_tokens

    def evaluate(self, request, **kwargs):
        response, duration = self.cache[digest(canonical(asdict(request)))]
        self.work += duration
        return response


def by_score(items, fixed, cap, goal, counter, recount):
    """Keep the original candidate groups but substitute the old score ordering."""
    initial = recount(set())
    if initial <= cap or not items:
        return _budget.Fit(set(), initial, 0)
    ordered = sorted(items, key=lambda item: item.score)

    def cuts(k):
        return {key for group in ordered[:k] for key in group.ids}

    lo, hi = 1, len(ordered)
    while lo < hi:
        mid = (lo + hi) // 2
        if recount(cuts(mid)) <= cap:
            hi = mid
        else:
            lo = mid + 1
    dropped = cuts(lo)
    size = recount(dropped)
    for item in reversed(ordered[max(0, lo - 64) : lo]):
        if size >= cap:
            break
        trial = dropped.difference(item.ids)
        cost = recount(trial)
        if cost <= cap:
            dropped, size = trial, cost
    if not fixed and dropped == cuts(len(ordered)):
        for item in sorted(items, key=lambda x: -x.score)[:64]:
            trial = dropped.difference(item.ids)
            if recount(trial) <= cap:
                return _budget.Fit(trial, recount(trial), 0)
        best = max(items, key=lambda x: x.score)
        dropped = dropped.difference(best.ids)
        return _budget.Fit(dropped, recount(dropped), 0, best.ids[0])
    return _budget.Fit(dropped, size, 0)


def rescore(case, args, variant):
    text, plan, spans, policy, counter, goal = args
    cap = policy.max_output_tokens
    if variant == "separate":
        spans = tuple(replace(s, depends_on=None) for s in spans)
    with patch.object(_budget, "fit", by_score if variant == "rank" else _budget.fit):
        fit = ip._fit_selection(text, plan, spans, policy, counter, goal)
    dropped = fit.dropped
    if variant != "whole" and fit.rescue and fit.tokens > cap:
        trial = ip._fit_clauses(text, plan, spans, cap, counter, goal)
        if trial:
            spans, dropped, _ = trial
    units = tuple(s.unit for s in spans)
    cuts = dropped | {s.unit.id for s in spans if s.removed}
    output, mapping, _ = ip._render_selection(text, units, cuts, ip._protections(text, plan, units))
    ip.validate_mapping(text, output, mapping, plan.protected_ranges)
    copied = [(e.source.start, e.source.end) for e in mapping if e.source]
    return output, report.overlap(case, copied) | dict(
        tokens=counter.count(output), n_units=sum(u.id not in cuts for u in units)
    )


def summary(rows):
    return dict(
        n=len(rows),
        recall=round(100 * mean(x["recall"] for x in rows), 2),
        misses=sum(x["miss"] for x in rows),
        over=sum(x["tokens"] > x["cap"] for x in rows),
        excess=sum(max(x["tokens"] - x["cap"], 0) for x in rows),
        safe=sum(x["complete"] and x["tokens"] <= x["cap"] for x in rows),
        tokens=sum(x["tokens"] for x in rows),
        units=sum(x["n_units"] for x in rows),
    )


def main():
    counter = TiktokenCounter("o200k_base")
    cases = suite()
    p = Replay()
    p.model = read_case("baseline", cases[0])["model"]
    results = defaultdict(lambda: defaultdict(list))
    original = ip._fit_selection
    snapshots = []

    def track(*args):
        snapshots.append(args)
        return original(*args)

    with Pruner(p, target=TargetProfile(counter)) as engine:
        for i, c in enumerate(cases, 1):
            p.cache = {}
            data = read_case("candidate", c)
            restore(p, read_case("baseline", c))
            restore(p, data)
            for record in data["results"]:
                if record["mode"] != "goal" or not record["cap"]:
                    continue
                snapshots.clear()
                budget = record["budget"]
                with patch.object(ip, "_fit_selection", track):
                    result, actual = invoke(
                        engine, p, c, "goal", budget, counter, data["input_tokens"]
                    )
                if any(
                    record[k] != actual[k] for k in ("text", "tokens", "calls", "provider_tokens")
                ):
                    raise ValueError(f"{i}: cannot reproduce recorded result")
                for arm in ("full", "separate", "rank", "whole"):
                    if snapshots:
                        text, row = rescore(c, snapshots[-1], arm)
                    else:
                        text = actual["text"]
                        row = report.overlap(c, actual["copied"]) | dict(
                            tokens=record["tokens"], n_units=sum(d.keep for d in result.decisions)
                        )
                    if arm == "full" and text != record["text"]:
                        raise ValueError(f"{i}: final selection mismatch")
                    row["cap"] = record["cap"]
                    for domain in ("all", c.domain):
                        results[budget, domain][arm].append(row)
            if i % 100 == 0:
                print(i, flush=True)
    data = {
        b: {
            d: {arm: summary(rows) for arm, rows in arms.items()}
            for (bb, d), arms in results.items()
            if b == bb
        }
        for b in ("75", "50", "25")
    }
    run.save(ROOT / "diagnostic.json", data)


if __name__ == "__main__":
    main()
