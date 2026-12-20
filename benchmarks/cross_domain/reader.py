"""Evaluate answer-bearing tasks with the project's pinned local reader."""

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from benchmarks.adaptive_rag import answer, quality

from .cases import suite
from .run import ROOT, path_for, plans, save
from .sources import DIRECTORY, canonical, digest, prepare

PROFILE = json.loads((ROOT / "local/qa-reader-profile.json").read_text("utf-8-sig"))
MODEL = PROFILE["server"]["alias"]


def key_for(case, text):
    return digest(canonical([PROFILE["model"]["sha256"], case.question, text]))


def score(case, prediction):
    def pair(gold):
        if case.domain != "multilingual":
            return quality(prediction, gold)
        # Keep German/Spanish articles. Retain accented letters in matching.
        a, b = [re.findall(r"\w+", s.casefold()) for s in (prediction, gold)]
        hits = sum((Counter(a) & Counter(b)).values())
        return int(a == b and bool(a)), 2 * hits / (len(a) + len(b)) if hits else 0

    values = [pair(g) for g in case.answers]
    return max(v[0] for v in values), max(v[1] for v in values)


def read(directory, case, panel):
    data = json.loads(path_for(directory, case, panel).read_bytes())
    if data["case"] != case.fingerprint:
        raise ValueError(f"{case.key}: mismatched input")
    return data


def evaluate(directory, client, *, cases=None, panel_size=2):
    if client.get("/v1/models").raise_for_status().json()["data"][0]["id"] != MODEL:
        raise ValueError("Wrong QA model")
    out = directory / "answers"
    out.mkdir(exist_ok=True)
    rng = random.Random(42)
    paired = cases is not None
    baseline = directory / "baseline" if paired else directory
    if not paired:
        cases = suite(prepare(directory))
    panel_cases = plans(cases, True, panel_size)
    for i, case in enumerate(cases):
        if not case.question:
            continue
        results = read(baseline, case, False)["results"]
        if paired:
            results.extend(read(directory / "candidate", case, False)["results"])
        if case in panel_cases:
            results.extend(read(baseline, case, True)["results"])
        texts = list(dict.fromkeys([case.text] + [r["text"] for r in results]))
        rng.shuffle(texts)
        for text in texts:
            path = out / (key_for(case, text) + ".json")
            if not path.exists():
                result = answer(client, MODEL, text, case.question)
                save(path, result)
        print(i, case.domain, len(texts), flush=True)


def main():
    import httpx

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=DIRECTORY)
    parser.add_argument("--port", type=int, default=PROFILE["server"]["port"])
    args = parser.parse_args()
    with httpx.Client(
        base_url=f"http://127.0.0.1:{args.port}", timeout=90, trust_env=False
    ) as client:
        evaluate(args.directory, client)


if __name__ == "__main__":
    main()
