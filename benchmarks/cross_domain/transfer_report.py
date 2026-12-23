"""Verify the paired runs, score the local reader and produce a text-free report."""

import argparse
import json
import random
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from lessiswise import TiktokenCounter

from . import reader, report, run, transfer
from .cases import DOMAINS
from .transfer_controls import VARIANTS
from .transfer_run import BUDGETS, cap_for, read_case


def records(case, arm, count, *, study=transfer):
    """Fail closed on stale records, unpaired controls, or mixed token budgets."""
    data = read_case(arm, case, study=study)
    version = "0.5.0" if arm == "baseline" else "0.6.0"
    n = count(case.text)
    if (data["version"], data["domain"], data["input_tokens"]) != (version, case.domain, n):
        raise ValueError(f"{case.key}: version, domain or input size mismatch")
    expected = {(arm, mode, b) for mode in ("goal", "cleanup") for b in BUDGETS}
    if arm == "candidate" and study is transfer:
        expected |= {(v, "goal", b) for v in VARIANTS for b in BUDGETS}
    rows = data["results"] + data.get("controls", [])
    for r in rows:
        key = (r.get("variant", arm), r["mode"], r["budget"])
        if key not in expected or r["cap"] != cap_for(n, r["budget"]):
            raise ValueError(f"{case.key}: unknown or repeated result or incorrect budget")
        expected.remove(key)
        if r["status"] not in ("pruned", "unchanged") or r["assessed"] is not True:
            raise ValueError(f"{case.key}: incomplete assessment")
        end = 0
        for a, b in r["copied"]:
            if not end <= a < b <= len(case.text):
                raise ValueError(f"{case.key}: invalid source ranges")
            end = b
        copied = "".join(case.text[a:b] for a, b in r["copied"])
        if "".join(copied.split()) != "".join(r["text"].split()) or count(r["text"]) != r["tokens"]:
            raise ValueError(f"{case.key}: inconsistent extract or token count")
    if expected:
        raise ValueError(f"{case.key}: missing results {expected}")
    return data, rows


def read_answers(study=transfer):
    import httpx

    cases = study.suite()
    port = reader.PROFILE["server"]["port"]
    out = study.ROOT / "answers"
    out.mkdir(exist_ok=True)
    rng = random.Random(42)
    count = lru_cache(64)(TiktokenCounter("o200k_base").count)
    completed = 0
    with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=90, trust_env=False) as client:
        if client.get("/v1/models").raise_for_status().json()["data"][0]["id"] != reader.MODEL:
            raise ValueError("Wrong QA model")
        for i, case in enumerate(cases, 1):
            if not case.question:
                continue
            texts = {case.text: None}
            for arm in ("baseline", "candidate"):
                _, rows = records(case, arm, count, study=study)
                texts.update({r["text"]: None for r in rows})
            contexts = list(texts)
            rng.shuffle(contexts)
            for text in contexts:
                path = out / (reader.key_for(case, text) + ".json")
                if not path.exists():
                    run.save(path, reader.answer(client, reader.MODEL, text, case.question))
                completed += 1
            print(i, case.domain, len(contexts), completed, flush=True)


def summarize(rows):
    out = report.summary(rows)
    out.update(
        fit_nonempty=sum(not r["empty"] and not r["over"] for r in rows),
        extra_tokens=sum(r["excess"] for r in rows),
        max_overrun=max(r["excess"] for r in rows),
        clauses=sum(r["clipped"] for r in rows),
        dependencies=sum(r["dependencies"] for r in rows),
        constraints=dict(Counter(r["constraint"] for r in rows if r["constraint"])),
        reference_over=sum(r["reference_over"] for r in rows),
    )
    return out


def paired(rows, baseline):
    result = report.paired(rows, baseline)
    for metric in ("miss", "over", "calls", "safe"):
        diffs = [r[metric] - b[metric] for r, b in zip(rows, baseline, strict=True)]
        result[metric] = dict(
            increased=sum(x > 0 for x in diffs),
            decreased=sum(x < 0 for x in diffs),
            delta=sum(diffs),
        )
    return result


def build(with_answers=True, *, study=transfer):
    cases = study.suite()
    count = lru_cache(64)(TiktokenCounter("o200k_base").count)
    grouped = defaultdict(lambda: defaultdict(list))
    actual = Counter()
    models = set()
    original = []
    total = 0
    keys = set()
    for case in cases:
        n = count(case.text)
        # A diagnostic only. Source whitespace and tokenizer joins can change
        # this cost. The planner is never given these offsets or this count.
        reference_tokens = count("\n\n".join(case.text[a:b] for a, b in case.references))
        if case.question:
            keys.add(reader.key_for(case, case.text))
            if with_answers:
                original.append(report.measure(case, report.original(case, n), n, study.ROOT))
        for arm in ("baseline", "candidate"):
            data, rows = records(case, arm, count, study=study)
            models.add(data["model"])
            actual[arm] += len(data["requests"])
            for r in rows:
                if case.question:
                    keys.add(reader.key_for(case, r["text"]))
                row = report.measure(case, r, n, study.ROOT if with_answers else None)
                row.update(
                    reference_over=bool(r["cap"] and reference_tokens > r["cap"]),
                    excess=max(0, r["tokens"] - (r["cap"] or n)),
                    clipped=r["clipped"],
                    dependencies=r["dependencies"],
                    constraint=r["constraint"],
                    safe=int(row["complete"] and not row["over"]),
                )
                grouped[r["mode"], r["budget"]][r.get("variant", arm)].append(row)
                total += 1
    if len(models) != 1:
        raise ValueError("Mixed scoring models")
    result = dict(
        sample=study.EXPECTED,
        study=study.ROOT.name,
        n=len(cases),
        outputs=total,
        distinct_requests=dict(actual),
        model=next(iter(models)),
        reader=reader.MODEL if with_answers else None,
        unique_qa_contexts=len(keys),
    )
    if original:
        result["original_qa"] = report.summary(original)
    for mode in ("goal", "cleanup"):
        result[mode] = {}
        for budget in BUDGETS:
            arms = grouped[mode, budget]
            pair = [arms["baseline"], arms["candidate"]]
            fit = [(a, b) for a, b in zip(*pair, strict=True) if not a["over"] and not b["over"]]
            summary = dict(
                overall={k: summarize(rows) for k, rows in arms.items()},
                domains={
                    d: {
                        k: summarize([r for r in rows if r["domain"] == d])
                        for k, rows in arms.items()
                    }
                    for d in DOMAINS
                },
                common_fit={
                    k: summarize([p[i] for p in fit])
                    for i, k in enumerate(("baseline", "candidate"))
                },
                candidate_minus_baseline=paired(pair[1], pair[0]),
            )
            clipped = [(a, b) for a, b in zip(*pair, strict=True) if b["clipped"]]
            if clipped:
                summary["candidate_clipped"] = {
                    k: summarize([p[i] for p in clipped])
                    for i, k in enumerate(("baseline", "candidate"))
                }
            result[mode][budget] = summary
            print(mode, budget, summary["overall"]["candidate"]["recall"], flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("reader", "report", "pruning"))
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--holdout", action="store_true", help="Use the independent two-version comparison."
    )
    args = parser.parse_args()
    study = transfer
    if args.holdout:
        from . import holdout

        study = holdout
    if args.step == "reader":
        read_answers(study)
        return
    results = build(args.step == "report", study=study)
    output = args.out or study.ROOT / (args.step + ".json")
    run.save(output, results)
    if args.step == "report":
        template = Path(__file__).with_name("transfer.html").read_text("utf8")
        payload = json.dumps(results, ensure_ascii=True, separators=(",", ":")).replace(
            "<", r"\u003c"
        )
        (study.ROOT / "Comparison.html").write_text(
            template.replace("REPORT_JSON", payload), "utf8"
        )


if __name__ == "__main__":
    main()
