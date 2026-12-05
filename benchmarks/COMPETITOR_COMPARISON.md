# LessIsWise versus LLMLingua-2

Recorded 2026-10-25. This first local comparison favors LessIsWise for preserving
required wording at a similar output size. LLMLingua-2 can compress much further,
but the inspected outputs include lost constraints and altered quoted evidence.
This is a small synthetic smoke test, not a downstream accuracy benchmark.

Follow-up: [passage quality and downstream QA](PASSAGE_QUALITY.md) tests the
refined LessIsWise recipe and a separate fixed reader on a new corpus. The
wording-check counts below remain the original observations, not answer accuracy.

## Choice of competitor

The original [design](../DESIGN.md#14-evaluation-and-release-criteria) already
named LLMLingua-2 as a baseline. Microsoft's [LLMLingua](https://github.com/microsoft/LLMLingua)
had **6,771 GitHub stars and 446 forks** when checked. For comparison,
[Selective Context](https://github.com/liyucheng09/Selective_Context) had 426 stars,
and [leanctx](https://github.com/jia-gao/leanctx), which also uses LLMLingua-2,
had 322. Stars indicate public interest, not installed users; this is a leading
direct comparator, not a claim that every competing repository was surveyed.

We used the publisher's main
[LLMLingua-2 XLM-RoBERTa-large MeetingBank checkpoint](https://huggingface.co/microsoft/llmlingua-2-xlm-roberta-large-meetingbank),
rather than the smaller BERT alternative. Model revision:
`ebaba9b0e874dadd3003ffcff828e4397e568089`; package: `llmlingua==0.2.2`.

## Test and results

The [20 synthetic messages](datasets/competitor-smoke-v1.jsonl) were written and
annotated before the first inference run. Neither model, prompts, thresholds, nor
annotations were revised in response to results. The cases cover conversational
padding, negation, conditions, uncertainty, numbers, separate requests, contacts,
code, lists, quoted evidence, and wording-review tasks. They are short English
support-style examples, not a representative sample of production documents.

LessIsWise used the current UI default: Decider 4B v3 Q4_K_M, native shared scoring,
passage cleanup, 70% removal threshold, boilerplate cleanup enabled, and contact
cleanup disabled. Experimental word compression was not tested.

All methods received identical source text without the retention labels. Output
sizes use **`cl100k_base`** for every method; no target model or monetary savings
are inferred. There are **953 source tokens** across the 20 cases.

| Configuration | Output tokens | Token reduction | Required wording checks passed | Cases with a failed check |
| --- | ---: | ---: | ---: | ---: |
| Unpruned | 953 | 0% | 78 / 78 | 0 / 20 |
| LessIsWise, passages / fast | 786 | **17.5%** | **78 / 78** | **0 / 20** |
| LLMLingua-2, matched budget | 795 | **16.6%** | **49 / 78** | 12 / 20 |
| LLMLingua-2, keep 75% target | 714 | 25.1% | 26 / 78 | 19 / 20 |
| LLMLingua-2, keep 50% target | 453 | 52.5% | 5 / 78 | 19 / 20 |

The 78 checks comprise 74 required lexical fragments and four explicitly exact
pieces of supplied material. Lexical matching ignores whitespace while retaining
words, punctuation, case, and order. Exact checks require the original substring.
These are **wording-retention diagnostics, not percentages of facts preserved**.
Removing an article can fail a check without changing meaning. The one
pleasantry-only case has no required checks; case-failure counts include it.

The matched configuration supplies each LessIsWise output token count as
LLMLingua-2's `target_token`. This is approximate: 19 cases finish within two
tokens of their target. For the pleasantry-only case, the requested target was
zero but LLMLingua returned nine tokens; LessIsWise returned empty text. These gaps
are retained in the raw report. There was no rate search or quality-based tuning.

LLMLingua used the publisher's demonstrated `force_tokens=['\n', '?']`, a single
context, and token filtering. No gold words, negations, digits, quoted spans, or
configuration lines were manually forced to remain. Its native purpose is token
compression for a downstream reader; LessIsWise's purpose includes source wording
and supplied-material preservation. This test measures the latter goal and does
not establish a winner for every LLMLingua use case.

## What the output inspection shows

Unblinded manual inspection found substantive differences in the matched-budget
outputs, alongside harmless lexical changes. These examples are illustrative;
they do not constitute a separately scored semantic accuracy metric.

**A constraint disappeared at the same output size.** In
`conditional-operating-limit`, both tools returned 44 tokens. LessIsWise retained:

> Run the pump at no more than 2.5 litres per minute when the inlet temperature exceeds 40 C.

LLMLingua-2 returned:

> Run pump at 2.5 litres per minute when inlet temperature exceeds 40 C.

It also removed “immediately” from the stop instruction. The upper-bound
qualification is no longer expressed.

**A negation disappeared from supplied evidence.** In `quotation-is-evidence`,
both tools returned 38 tokens. LessIsWise retained the exact log line:

> 'Permission denied: user ops-reader cannot write /srv/archive'

LLMLingua-2 returned:

> 'Permission denied: user ops-reader write /srv/archive'

It also dropped “only” from the operator's read-access claim.

**Some failed checks are harmless wording differences.** In
`negation-and-authorization`, all three LLMLingua lexical checks fail, but the
output still says the standby is not corrupted, restoration requires approval,
and the primary accepts writes. Describing those failures as three lost facts
would be incorrect. In `code-and-configuration`, configuration values remain,
but LLMLingua adds leading spaces and drops the closing Markdown code fence;
the exact block check includes a formatting difference.

**LessIsWise still under-compresses.** It fully retained three annotated filler
spans: an erroneous-recipient notice, the unrelated blue-notebook aside, and a
generic help-request opening. This is a known tradeoff, not perfect cleanup.
The report lists retained whole spans; breaking one substring is not credited
as removal of all its words. Every LessIsWise output passed source-map validation.

## Local runtime observations

| Configuration | Median warm time per message | Device |
| --- | ---: | --- |
| LessIsWise fast | 0.728 s | Radeon RX 9070 XT, Vulkan |
| LLMLingua-2 matched | 0.599 s | Ryzen 7 9800X3D CPU, eight Torch threads |
| LLMLingua-2 keep 75% | 0.599 s | Same CPU configuration |
| LLMLingua-2 keep 50% | 0.599 s | Same CPU configuration |

These are single-pass warm observations of the installed configurations, excluding
downloads, model loading, and one separate warm-up message. Model loading took
0.891 s for the cached LLMLingua checkpoint. Four matched cases request the full
original size and take LLMLingua's immediate unchanged-output path. LLMLingua
timings exclude later metric calculation; LessIsWise timing includes its pruning
API's internal accounting and validation. The hardware and execution paths
differ, so this table supports neither an equal-hardware speed claim nor an
end-to-end latency or cost saving claim. No downstream reader was run.

## Reproduce

The [runner](compare_llmlingua.py) keeps LessIsWise and LLMLingua dependencies in
separate interpreters. Run the LessIsWise stage in the [Flash environment](../local/README.md)
and select the PyTorch device for your GPU. LLMLingua's exact
installed package versions are in [llmlingua-requirements.txt](llmlingua-requirements.txt).
The large model and baseline environment live under ignored `.tools/baselines/`.

```powershell
uv venv --python 3.13 .tools/baselines/llmlingua
uv pip install --python .tools/baselines/llmlingua/Scripts/python.exe -r benchmarks/llmlingua-requirements.txt --index https://download.pytorch.org/whl/cpu --index https://pypi.org/simple --index-strategy unsafe-best-match
$env:HF_HOME = Join-Path (Get-Location) '.tools/baselines/hf-cache'
$env:PYTHONUTF8 = '1'
uv pip install --python (Get-Command python).Source ".[tokens]"
python -m benchmarks.compare_llmlingua liw --device cuda --output benchmark-results/replay-liw.json
.tools/baselines/llmlingua/Scripts/python.exe benchmarks/compare_llmlingua.py llmlingua --liw-results benchmark-results/replay-liw.json --output benchmark-results/replay-competitor.json
```

The first LLMLingua run downloads the pinned checkpoint. Existing output paths
are refused. The combined report verifies that both stages use the same dataset
hash. The saved [raw results](results/competitor-smoke-v1.json) include all
100 per-case outputs, requested budgets, actual token counts, missed checks,
LessIsWise usage and profile, model hashes, dependency versions, hardware, and
manual inspection notes. That saved copy adds provenance and the manual notes
to the runner's original report; output predictions are unchanged.

The next useful quality test is the same paired comparison on representative
user-labelled documents, with a fixed downstream reader answering several
questions about each document. That is needed to measure actual answer quality
and whether compression repays its preprocessing cost.
