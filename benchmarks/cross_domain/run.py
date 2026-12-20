"""Run the released policies on the same natural input, without sending data off-device."""

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from lessiswise import (
    Pruner,
    PruningPolicy,
    TargetProfile,
    TiktokenCounter,
    __version__,
    prepare_rag_context,
)
from lessiswise.models import DecisionResponse, ProviderUsage
from lessiswise.providers.flash import FlashV13Isolated, FlashV13IsolatedProvider
from lessiswise.rendering import validate_mapping

from .cases import DOMAINS, suite
from .sources import DIRECTORY, canonical, digest, prepare

RAG_MODES = ("adaptive", "selective", "evidence")
GOAL = ("sentence", "paragraph", "two_stage", *RAG_MODES)
CLEAN = ("inline", "clean_paragraph", "clean_two_stage")
MAIN = (*GOAL, *CLEAN)
OTHER = ("guarded", "single-pass", "keep-veto", "block-first", "preserve_facts", "task_focused")
PANEL = 2
ROOT = Path(__file__).resolve().parents[2]


def policy_for(mode, cap):
    if mode in GOAL:
        return PruningPolicy.for_goal(granularity=mode, max_output_tokens=cap)
    if mode in CLEAN:
        return PruningPolicy.cleanup(
            granularity=mode.split("clean_")[-1] if mode != "inline" else "sentence",
            max_output_tokens=cap,
        )
    if mode in ("preserve_facts", "task_focused"):
        return PruningPolicy(mode=mode)
    return PruningPolicy.cleanup(passage_strategy=mode)


def run_one(engine, case, mode, cap, counter):
    options = {}
    if mode in RAG_MODES:
        options["source_ids"] = case.sources or prepare_rag_context([("0", case.text)])[1]
    result = engine.prune(
        case.text,
        goal=case.goal if mode in GOAL or mode == "task_focused" else None,
        policy=policy_for(mode, cap),
        **options,
    )
    return record(case, mode, cap, counter, result)


def record(case, mode, cap, counter, result):
    validate_mapping(case.text, result.text, result.source_map)
    stats = result.stats
    if counter.count(result.text) != stats.output_tokens:
        raise ValueError(f"{case.key} token count mismatch")
    coverage = result.provenance.get("coverage", {})
    return dict(
        mode=mode,
        cap=cap,
        status=result.status,
        reason=result.reason,
        assessed=coverage.get("complete"),
        calls=stats.attempts,
        provider_tokens=sum(u.input_tokens for u in stats.usage),
        tokens=stats.output_tokens,
        text=result.text,
        copied=[(e.source.start, e.source.end) for e in result.source_map if e.source],
        stage2=bool(coverage.get("stage2_windows")),
        verified=coverage.get("selection", coverage.get("adaptive", {})).get(
            "verification_requests", 0
        ),
    )


class PairedFlash(FlashV13IsolatedProvider):
    """Reuse identical requests within one input. Each policy still records its full usage."""

    def evaluate(self, request, **kwargs):
        key = digest(canonical(asdict(request)))
        if key not in self.cache:
            start = perf_counter()
            response = super().evaluate(request, **kwargs)
            self.cache[key] = (response, perf_counter() - start)
        answer, seconds = self.cache[key]
        self.work += seconds
        return answer


def plans(cases, panel, size=PANEL):
    if not panel:
        return cases
    # Shorter inputs keep the legacy non-windowed strategies within provider limits.
    return [
        c
        for domain in DOMAINS
        for c in sorted((x for x in cases if x.domain == domain), key=lambda x: len(x.text))[:size]
    ]


def path_for(directory, case, panel):
    return directory / ("panel" if panel else "main") / (case.fingerprint + ".json")


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_bytes(canonical(data))
    temp.replace(path)


def collect(directory, cases, panel, retry_deadlines=False, *, fresh=False, candidate=None):
    expected = "0.5.0" if candidate else "0.4.0"
    if __version__ != expected:
        raise ValueError(f"Run this step with lessiswise=={expected} on PYTHONPATH")
    config = json.loads((ROOT / "local/flash-v13-profile.json").read_text("utf-8-sig"))
    device = config["runtime"]["device"]
    import torch

    if getattr(torch.cuda.get_device_properties(device), "gcnArchName", "").startswith("gfx1201"):
        os.environ.setdefault("FLA_CONFIG_DIR", str(ROOT / "local/flash-fla-gfx1201"))
        os.environ.setdefault("FLA_CACHE_MODE", "default")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    counter = TiktokenCounter("o200k_base")
    model = FlashV13Isolated.from_checkpoint((ROOT / config["model"]["path"]).parent, device=device)
    try:
        provider = PairedFlash.for_cleanup(model)
        print(torch.cuda.get_device_name(device), provider.model, flush=True)
        with Pruner(provider, target=TargetProfile(counter)) as engine:
            start = perf_counter()
            jobs = [(case, panel) for case in plans(cases, panel, 4 if fresh else PANEL)]
            if retry_deadlines and panel:
                jobs = [(case, False) for case in cases] + jobs
            for i, (case, on_panel) in enumerate(jobs):
                path = path_for(directory, case, on_panel)
                path.parent.mkdir(parents=True, exist_ok=True)
                if path.exists():
                    old = json.loads(path.read_bytes())
                    if not retry_deadlines or not any(
                        r["reason"] == "deadline" for r in old["results"]
                    ):
                        continue
                    archive = directory / "interruptions" / path.parent.name
                    archive.mkdir(exist_ok=True, parents=True)
                    if not (archive / path.name).exists():
                        save(archive / path.name, old)
                elif panel and not on_panel:
                    continue
                provider.cache = {}
                scores = directory.parent / "scores" / path.name
                if candidate and scores.exists():
                    previous = json.loads(scores.read_bytes())
                    if previous["model"] != provider.model or previous["case"] != case.fingerprint:
                        raise ValueError("Mismatched paired request cache")
                    for key, (item, seconds) in previous["requests"].items():
                        response = DecisionResponse(
                            item["answers"], item["model"], ProviderUsage(**item["usage"])
                        )
                        provider.cache[key] = (response, seconds)
                initial = len(provider.cache)
                tokens = counter.count(case.text)
                data = dict(
                    version=__version__,
                    model=provider.model,
                    case=case.fingerprint,
                    input_tokens=tokens,
                    domain=case.domain,
                    results=[],
                )
                modes = ("unified", "unified_cleanup") if candidate else OTHER if on_panel else MAIN
                k = i % len(modes)
                for mode in modes[k:] + modes[:k]:
                    for cap in [None] if on_panel else [None, max(1, tokens // 2)]:
                        provider.work = 0
                        result = (candidate or run_one)(engine, case, mode, cap, counter)
                        result["provider_ms"] = round(provider.work * 1000, 3)
                        data["results"].append(result)
                data["unique_calls"] = len(provider.cache) - initial
                if fresh and not on_panel and not candidate:
                    scores.parent.mkdir(exist_ok=True, parents=True)
                    save(
                        scores,
                        dict(
                            model=provider.model,
                            case=case.fingerprint,
                            requests={k: (asdict(r), s) for k, (r, s) in provider.cache.items()},
                        ),
                    )
                save(path, data)
                print(
                    i + 1,
                    case.domain,
                    len(provider.cache),
                    round(perf_counter() - start, 1),
                    [
                        r["mode"]
                        for r in data["results"]
                        if r["status"] not in ("pruned", "unchanged")
                    ],
                    flush=True,
                )
    finally:
        model.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["prepare", "main", "panel"])
    parser.add_argument("--directory", type=Path, default=DIRECTORY)
    parser.add_argument(
        "--retry-deadlines",
        action="store_true",
        help="Archive interrupted inputs and repeat their entire paired block.",
    )
    args = parser.parse_args()
    cases = suite(prepare(args.directory))
    print(
        "Paired inputs", len(cases), digest(canonical([c.fingerprint for c in cases])), flush=True
    )
    if args.step != "prepare":
        collect(args.directory, cases, args.step == "panel", args.retry_deadlines)


if __name__ == "__main__":
    main()
