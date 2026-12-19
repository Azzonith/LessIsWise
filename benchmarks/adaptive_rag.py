"""Paired HotpotQA replay for LessIsWise 0.1.1 and 0.2.0. See ADAPTIVE_RAG.md."""

import argparse
import hashlib
import json
import os
import random
import re
import string
import urllib.request
from collections import Counter
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

from lessiswise import Pruner, PruningPolicy, TargetProfile, __version__
from lessiswise.models import DecisionResponse, ProviderCapabilities, ProviderUsage
from lessiswise.providers.flash import FlashV13Isolated, FlashV13IsolatedProvider
from lessiswise.rendering import validate_mapping

ROOT = Path(__file__).resolve().parents[1]
ROWS_HASH = "c1681ee8720e5d5765440c6d799b0643f9934e4d2d96d7ab2fb6dc42bc8ee52c"
BUDGETS = (256, 384, 512)
VARIANTS = {
    "0.1.1": {"paragraph": {}, "two_stage": {}},
    "0.2.0": {"adaptive_0": {"min_sources": 0}, "adaptive": {"min_sources": 2}},
}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def dataset(directory):
    path = directory / "rows.json"
    if not path.exists():
        url = (
            "https://datasets-server.huggingface.co/rows?dataset=hotpotqa%2Fhotpot_qa"
            "&config=distractor&split=validation&offset=250&length=100"
        )
        with urllib.request.urlopen(url, timeout=60) as response:
            path.write_bytes(response.read())
    rows = json.loads(path.read_bytes())["rows"]
    if digest(rows) != ROWS_HASH or any(r["truncated_cells"] for r in rows):
        raise ValueError("Unexpected or truncated HotpotQA validation slice")
    return [r["row"] for r in rows]


def prepare(row):
    """One block per article. The supporting annotations are used only for evaluation."""
    docs, offsets = [], {}
    cursor = 0
    titles = row["context"]["title"]
    for title, sentences in zip(titles, row["context"]["sentences"], strict=True):
        doc = title + "\n"
        for i, sentence in enumerate(sentences):
            if i:
                doc += " "
            start = cursor + len(doc)
            doc += sentence.strip()
            offsets[title, i] = (start, cursor + len(doc))
        docs.append(doc)
        cursor += len(doc) + 2
    goal = "Keep only facts needed to answer this question: " + row["question"]
    return "\n\n".join(docs), goal, offsets


def variants(version, row):
    for name, options in VARIANTS[version].items():
        granularity = "adaptive" if name.startswith("adaptive") else name
        policy = PruningPolicy.for_goal(granularity=granularity, **options)
        kwargs = {"source_ids": row["context"]["title"]} if granularity == "adaptive" else {}
        yield name, policy, kwargs


class Recorder(FlashV13IsolatedProvider):
    """Run each unique provider request once across all policy branches."""

    def estimate_request_tokens(self, request):
        estimate = super().estimate_request_tokens(request)
        self.estimates[digest(asdict(request))] = estimate
        return estimate

    def evaluate(self, request, **kwargs):
        key = digest(asdict(request))
        if key not in self.responses:
            self.responses[key] = super().evaluate(request, **kwargs)
        return self.responses[key]


def collection_cases(row):
    # A one-token target forces the overflow branch into the cache.
    for version in VARIANTS:
        for _, policy, kwargs in variants(version, row):
            yield policy, kwargs, 1


def collect(directory, rows, cases=collection_cases, *, reuse=None):
    import torch

    if __version__ not in ("0.2.0", "0.2.1", "0.3.0", "0.4.0"):
        raise RuntimeError("Unsupported LessIsWise version for score collection")
    config = json.loads((ROOT / "local/flash-v13-profile.json").read_text("utf-8-sig"))
    device = config["runtime"]["device"]
    if getattr(torch.cuda.get_device_properties(device), "gcnArchName", "").startswith("gfx1201"):
        os.environ.setdefault("FLA_CONFIG_DIR", str(ROOT / "local/flash-fla-gfx1201"))
        os.environ.setdefault("FLA_CACHE_MODE", "default")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    model = FlashV13Isolated.from_checkpoint((ROOT / config["model"]["path"]).parent, device=device)
    provider = Recorder.for_cleanup(model)
    print(torch.cuda.get_device_name(device), provider.model, flush=True)
    try:
        with Pruner(provider) as engine:
            for i, row in enumerate(rows):
                path = directory / f"{i:03}.scores.json"
                if path.exists():
                    continue
                text, goal, _ = prepare(row)
                provider.responses, provider.estimates = {}, {}
                if reuse is not None:
                    prior = Replay(reuse / path.name, row)
                    assert (
                        prior.model == provider.model
                        and prior.capabilities == provider.capabilities
                    )
                    provider.responses = {
                        k: DecisionResponse(v["answers"], v["model"], ProviderUsage(**v["usage"]))
                        for k, v in prior.data["responses"].items()
                    }
                for policy, kwargs, cap in cases(row):
                    result = engine.prune(
                        text, goal=goal, policy=policy, max_output_tokens=cap, **kwargs
                    )
                    assert result.provenance["coverage"]["complete"]
                data = {
                    "id": row["id"],
                    "model": provider.model,
                    "capabilities": asdict(provider.capabilities),
                    "estimates": provider.estimates,
                    "responses": {k: asdict(v) for k, v in provider.responses.items()},
                }
                pending = path.with_suffix(".tmp")
                pending.write_text(json.dumps(data), "utf8")
                pending.replace(path)
                if i % 10 == 0:
                    print(i, "scored", flush=True)
    finally:
        model.close()


class Replay:
    name = "flash-replay"
    pricing = None

    def __init__(self, path, row):
        self.data = json.loads(path.read_bytes())
        assert row["id"] == self.data["id"]
        self.model = self.data["model"]
        self.capabilities = ProviderCapabilities(**self.data["capabilities"])

    def estimate_request_tokens(self, request):
        return self.data["estimates"][digest(asdict(request))]

    def evaluate(self, request, **kwargs):
        item = self.data["responses"][digest(asdict(request))]
        return DecisionResponse(item["answers"], item["model"], ProviderUsage(**item["usage"]))


class ReaderCounter:
    exact = True
    basis = "llama.cpp:Qwen3.5-4B"

    def __init__(self, client):
        self.client = client
        self.count = lru_cache(maxsize=2048)(self._count)

    def _count(self, text):
        data = {"content": text, "add_special": False, "parse_special": False}
        r = self.client.post("/tokenize", json=data)
        return len(r.raise_for_status().json()["tokens"])


def prune(directory, rows, client):
    counter = ReaderCounter(client)
    results = []
    for i, row in enumerate(rows):
        text, goal, offsets = prepare(row)
        gold = row["supporting_facts"]
        facts = [offsets[key] for key in zip(gold["title"], gold["sent_id"], strict=True)]
        replay = Replay(directory / f"{i:03}.scores.json", row)
        with Pruner(replay, target=TargetProfile(counter)) as engine:
            for name, policy, kwargs in variants(__version__, row):
                for cap in BUDGETS:
                    result = engine.prune(
                        text, goal=goal, policy=policy, max_output_tokens=cap, **kwargs
                    )
                    validate_mapping(text, result.text, result.source_map)
                    coverage = result.provenance["coverage"]
                    assert coverage["complete"] and result.status in ("pruned", "unchanged")
                    assert counter.count(result.text) == result.stats.output_tokens
                    assert result.stats.output_tokens <= cap
                    support = sum(
                        any(
                            m.source and m.source.start <= a and b <= m.source.end
                            for m in result.source_map
                        )
                        for a, b in facts
                    )
                    info = coverage.get("adaptive", {})
                    results.append(
                        dict(
                            id=row["id"],
                            method=name,
                            version=__version__,
                            budget=cap,
                            text=result.text,
                            support=support,
                            facts=len(facts),
                            calls=result.stats.attempts,
                            provider_tokens=sum(u.input_tokens for u in result.stats.usage),
                            tokens=result.stats.output_tokens,
                            refined=bool(coverage.get("stage2_windows")),
                            rescued=bool(info.get("rescued_source_ids")),
                            lost=bool(info.get("lost_to_refinement") or info.get("lost_to_budget")),
                        )
                    )
    (directory / f"pruned-{__version__}.json").write_text(json.dumps(results), "utf8")
    print(__version__, len(results), "outputs verified", flush=True)


def quality(pred, gold):
    def norm(s):
        s = s.lower().translate(str.maketrans("", "", string.punctuation))
        return re.sub(r"\b(a|an|the)\b", " ", s).split()

    a, b = norm(pred), norm(gold)
    overlap = sum((Counter(a) & Counter(b)).values())
    if a != b and any(v in {"yes", "no", "noanswer"} for v in [" ".join(a), " ".join(b)]):
        overlap = 0
    return int(a == b), 2 * overlap / (len(a) + len(b)) if overlap else 0.0


def answer(client, model, text, question):
    system = (
        "Answer using only the supplied context. Return just the shortest correct answer phrase, "
        "without explanation. For a yes/no question, answer yes or no. If there is no evidence "
        "answer noanswer. Return JSON with a single string field named answer."
    )
    schema = dict(
        type="object",
        properties={"answer": {"type": "string"}},
        required=["answer"],
        additionalProperties=False,
    )
    payload = dict(
        model=model,
        temperature=0,
        seed=42,
        cache_prompt=False,
        max_tokens=96,
        chat_template_kwargs={"enable_thinking": False},
        response_format={"type": "json_object", "schema": schema},
        messages=[
            dict(role="system", content=system),
            dict(role="user", content="Context:\n" + text + "\n\nQuestion: " + question),
        ],
    )
    data = client.post("/v1/chat/completions", json=payload).raise_for_status().json()
    choice = data["choices"][0]
    pred = (
        json.loads(choice["message"]["content"])["answer"]
        if choice["finish_reason"] == "stop"
        else ""
    )
    return {
        "prediction": pred,
        "prompt_tokens": data["usage"]["prompt_tokens"],
        "finish": choice["finish_reason"],
    }


def evaluate(
    directory, rows, client, model, *, variants_by_version=VARIANTS, unpruned=True, budgets=BUDGETS
):
    # Identical text within a question receives the same reader answer in every arm.
    counter = ReaderCounter(client)
    results = {r["id"]: [] for r in rows}
    for version in variants_by_version:
        for record in json.loads((directory / f"pruned-{version}.json").read_bytes()):
            results[record["id"]].append(record)
    rng = random.Random(42)
    metrics = []
    expected = {
        (method, cap)
        for modes in variants_by_version.values()
        for method in modes
        for cap in budgets
    }
    for i, row in enumerate(rows):
        items = results[row["id"]]
        assert len(items) == len(expected)
        assert {(r["method"], r["budget"]) for r in items} == expected
        if unpruned:
            text, _, _ = prepare(row)
            facts = items[0]["facts"]
            items.append(
                dict(
                    id=row["id"],
                    method="unpruned",
                    budget=None,
                    text=text,
                    facts=facts,
                    support=facts,
                    tokens=counter.count(text),
                    calls=0,
                    provider_tokens=0,
                )
            )
        contexts = list(dict.fromkeys(r["text"] for r in items))
        rng.shuffle(contexts)
        path = directory / f"{i:03}.answers.json"
        cache = json.loads(path.read_bytes()) if path.exists() else {}
        for context in contexts:
            key = digest([model, row["question"], context])
            if key not in cache:
                cache[key] = answer(client, model, context, row["question"])
                path.write_text(json.dumps(cache), "utf8")
        for record in items:
            key = digest([model, row["question"], record.pop("text")])
            response = cache[key]
            em, f1 = quality(response["prediction"], row["answer"])
            metrics.append(
                {
                    **record,
                    "hash": key,
                    "em": em,
                    "f1": f1,
                    "prompt_tokens": response["prompt_tokens"],
                    "finish": response["finish"],
                }
            )
        if i % 10 == 0:
            print(i, "answered", flush=True)
    (directory / "metrics.json").write_text(json.dumps(metrics), "utf8")


def paired_delta(before, after):
    """Paired percentage-point changes and question-level percentile intervals."""
    deltas = [b - a for a, b in zip(before, after, strict=True)]
    rng = random.Random(42)
    n = len(deltas)
    samples = sorted(sum(rng.choices(deltas, k=n)) * 100 / n for _ in range(10_000))
    return dict(
        change=round(100 * sum(deltas) / n, 2),
        interval_95=[round(samples[249], 2), round(samples[9749], 2)],
        wins=sum(d > 0 for d in deltas),
        losses=sum(d < 0 for d in deltas),
    )


def summarize(directory):
    metrics = json.loads((directory / "metrics.json").read_bytes())
    summary = {
        "dataset": "hotpotqa/hotpot_qa distractor validation rows 250-349",
        "dataset_rows_sha256": ROWS_HASH,
        "versions": VARIANTS,
        "pruner": "Local Flash v1.3 BF16 isolated",
        "reader": "Qwen3.5-4B Q4_K_M",
        "questions": 100,
        "bootstrap": {"paired_questions": 10_000, "seed": 42, "unit": "percentage points"},
        "distinct_reader_inputs": len({r["hash"] for r in metrics}),
        "results": [],
        "adaptive_vs_two_stage": {},
    }
    reference = [r for r in metrics if r["method"] == "unpruned"]
    ids = [r["id"] for r in reference]
    assert len(set(ids)) == len(ids) == 100
    for cap in (None, *BUDGETS):
        groups = {}
        for record in metrics:
            if record["budget"] == cap:
                groups.setdefault(record["method"], []).append(record)
        if cap is not None:
            assert set(groups) == {"paragraph", "two_stage", "adaptive_0", "adaptive"}
        for method, rows in groups.items():
            assert [r["id"] for r in rows] == ids
            assert all(r["facts"] == ref["facts"] for r, ref in zip(rows, reference, strict=True))
            if cap is not None:
                assert all(method in VARIANTS[r["version"]] for r in rows)
            for r in rows:
                r["complete"] = int(r["support"] == r["facts"])
            totals = {
                key: sum(r[key] for r in rows)
                for key in (
                    "facts",
                    "support",
                    "complete",
                    "em",
                    "calls",
                    "provider_tokens",
                    "prompt_tokens",
                    "tokens",
                )
            }
            summary["results"].append(
                dict(
                    method=method,
                    budget=cap,
                    **totals,
                    f1=round(sum(r["f1"] for r in rows) * 100 / len(rows), 2),
                    refined=sum(r.get("refined", False) for r in rows),
                    rescued=sum(r.get("rescued", False) for r in rows),
                    lost=sum(r.get("lost", False) for r in rows),
                    above_target=sum(r["tokens"] > cap for r in rows) if cap else None,
                    reader_incomplete=sum(r["finish"] != "stop" for r in rows),
                )
            )
        if cap is not None:
            summary["adaptive_vs_two_stage"][cap] = {
                key: paired_delta(
                    [r[key] for r in groups["two_stage"]], [r[key] for r in groups["adaptive"]]
                )
                for key in ("complete", "em", "f1")
            }
    (directory / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", "utf8")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["collect", "prune", "evaluate", "summary"])
    parser.add_argument(
        "--directory", type=Path, default=ROOT / "benchmark-results/adaptive-v0.2.0"
    )
    parser.add_argument("--port", type=int, default=8091)
    args = parser.parse_args()
    directory = args.directory
    directory.mkdir(parents=True, exist_ok=True)
    if args.stage == "collect":
        collect(directory, dataset(directory))
    elif args.stage == "summary":
        summarize(directory)
    else:
        import httpx

        profile = json.loads((ROOT / "local/qa-reader-profile.json").read_text("utf-8-sig"))
        model = profile["server"]["alias"]
        with httpx.Client(
            base_url=f"http://127.0.0.1:{args.port}", timeout=60, trust_env=False
        ) as client:
            assert client.get("/v1/models").json()["data"][0]["id"] == model
            if args.stage == "prune":
                prune(directory, dataset(directory), client)
            else:
                evaluate(directory, dataset(directory), client, model)


if __name__ == "__main__":
    main()
