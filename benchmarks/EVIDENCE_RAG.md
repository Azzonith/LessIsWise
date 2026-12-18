# Evidence pruning on 1,000 fresh HotpotQA questions

[Benchmark runner](evidence_rag.py) · [Aggregate results](results/evidence-rag-v0.3.0.json) · [Regression tests](../tests/test_evidence_rag.py)

**Evidence mode improved sentence precision at every tested budget.** At 384 document tokens it retained 2,319 supporting facts among 5,049 sentences. Adaptive retained 2,317 among 6,661. That raised precision from 34.78% to 45.93%, while recall moved from 96.74% to 96.83%. The 95% interval for the recall difference includes a small loss. This experiment does not establish a guarantee of preserved recall.

The aggregate gain of two facts hides **21 losses and 23 recoveries** relative to adaptive. Complete supporting evidence fell from 936 to 930 questions. The reader used 12.73% fewer prompt tokens, and the pruner made 2.48 times as many requests. Against selective, evidence gained 2.40 points of precision and 1.72 points of recall, with 62.6% more pruning calls.

**Recommendation.** Keep evidence mode opt-in. It suits workloads where readers benefit from denser evidence and the application can check budget compliance. Adaptive made the fewest pruning calls, while selective had the best observed answer F1 at 384 and 512. The 384-token targets from the original proposal were 50% precision, 97.36% recall, 94.4% complete evidence, 79.24 answer F1 and a 15% reduction in reader prompts versus adaptive. Evidence missed those absolute targets on this new sample. The paired comparisons below control for changes in sample difficulty.

## What changed

All modes start with the same paragraph scoring and two-source minimum. Evidence mode adds four steps.

1. **Protect context.** Treat a short standalone first line as a title when prose follows it. Protect titles, opening sentences and explicit mentions of other selected titles of at least four characters during sentence refinement. Group degree abbreviations such as `Ph.D.` with their continuation. Caller protections and retention vetoes stay binding.
2. **Score more paragraphs.** Assess eligible paragraphs with at least two body sentences. When the paragraphs already fit, skip rescued paragraphs and require a body sentence with keep probability at least 0.80 before cutting. An optional deletion needs a drop score strictly above both 0.98 and the configured threshold.
3. **Check dependencies.** Batch three additional predicates per proposed sentence cut in its retained window. A direct fact, a bridge between facts or a dependency such as an antecedent vetoes the cut at a score of 0.50 or higher. On overflow, the checks also cover budget candidates. Rank eligible cuts by the strongest keep or verification score. Preserve unchecked candidates if limits block verification.
4. **Recover sources.** Look for absent titles in the goal and retained text, including disambiguated names and links back to selected titles. Prefer exact matches, using paragraph scores to screen weaker matches. Try at most eight candidates and restore at most two distinct sources. Each recovery keeps the title and first sentence in source order only if the rerendered document fits. The matching rules use text, never opaque source ID values.

## Evidence and answers

All scores are percentages. **Gold / kept** counts fully retained supporting sentences and retained original sentences. **Complete** counts questions retaining every annotated supporting sentence. The cap applies to document tokens. **Over** counts results that exceeded it.

| Cap | Mode | Gold / kept | Precision | Recall | Evidence F1 | Complete / 1,000 | EM | Answer F1 | Over |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | Adaptive | 2,268 / 5,272 | 43.02 | 94.70 | 59.16 | 894 | 64.80 | 78.21 | 0 |
| 256 | Selective | 2,250 / 4,601 | 48.90 | 93.95 | 64.32 | 876 | 64.90 | 78.09 | 0 |
| 256 | Evidence | 2,300 / 4,643 | 49.54 | 96.03 | 65.36 | 915 | 64.20 | 77.53 | 56 |
| 384 | Adaptive | 2,317 / 6,661 | 34.78 | 96.74 | 51.17 | 936 | 63.80 | 77.50 | 0 |
| 384 | Selective | 2,278 / 5,233 | 43.53 | 95.11 | 59.73 | 902 | 64.30 | 77.75 | 0 |
| 384 | Evidence | 2,319 / 5,049 | 45.93 | 96.83 | 62.31 | 930 | 63.90 | 77.29 | 11 |
| 512 | Adaptive | 2,323 / 7,146 | 32.51 | 96.99 | 48.70 | 940 | 63.90 | 77.64 | 0 |
| 512 | Selective | 2,283 / 5,395 | 42.32 | 95.32 | 58.61 | 905 | 64.20 | 77.74 | 0 |
| 512 | Evidence | 2,323 / 5,181 | 44.84 | 96.99 | 61.33 | 933 | 63.90 | 77.21 | 5 |

## Individual losses and recoveries

Each row compares evidence mode with the named baseline at the same cap. A question can both lose and gain annotated sentences. A switch between two facts can leave the total unchanged. The two rightmost columns count questions with better or worse scores.

| Cap | Baseline | Facts lost | Facts gained | Regressed questions | Recovered questions | Both | Complete + / − | Answer F1 + / − |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
| 256 | Adaptive | 18 | 50 | 18 (1.80%) | 48 (4.80%) | 3 | 36 / 15 | 19 / 21 |
| 256 | Selective | 13 | 63 | 13 (1.30%) | 61 (6.10%) | 3 | 49 / 10 | 15 / 19 |
| 384 | Adaptive | 21 | 23 | 21 (2.10%) | 20 (2.00%) | 2 | 13 / 19 | 21 / 19 |
| 384 | Selective | 8 | 49 | 8 (0.80%) | 44 (4.40%) | 1 | 35 / 7 | 12 / 16 |
| 512 | Adaptive | 21 | 21 | 21 (2.10%) | 19 (1.90%) | 1 | 13 / 20 | 21 / 21 |
| 512 | Selective | 8 | 48 | 8 (0.80%) | 44 (4.40%) | 0 | 36 / 8 | 12 / 17 |

**Paired 95% intervals** below are in percentage points, measured as evidence mode minus the named baseline.

| Cap | Baseline | Precision | Recall | Complete | Answer F1 |
|---:|:---|---:|---:|---:|---:|
| 256 | Adaptive | [+5.49, +7.56] | [+0.71, +2.01] | [+0.70, +3.50] | [-1.53, +0.15] |
| 256 | Selective | [-0.17, +1.44] | [+1.43, +2.79] | [+2.50, +5.40] | [-1.39, +0.25] |
| 384 | Adaptive | [+10.15, +12.19] | [-0.46, +0.66] | [-1.70, +0.50] | [-1.06, +0.63] |
| 384 | Selective | [+1.72, +3.09] | [+1.08, +2.38] | [+1.60, +4.10] | [-1.18, +0.25] |
| 512 | Adaptive | [+11.34, +13.36] | [-0.54, +0.55] | [-1.80, +0.40] | [-1.34, +0.46] |
| 512 | Selective | [+1.88, +3.18] | [+1.04, +2.35] | [+1.50, +4.10] | [-1.26, +0.19] |

## Budget compliance

The pruner leaves mandatory evidence intact when every remaining cut would violate an anchor or veto. Applications with a hard context limit should check `budget_pruning.budget_met` before submitting the result. Across the three caps, 72 outputs exceeded their targets on 56 distinct questions. At 256 tokens, 48 of the 56 overruns involved at least three selected sources. On row 1628, protecting nine titles, nine opening sentences and nine direct-evidence vetoes left 808 tokens. No additional unprotected candidate remained.

The following sensitivity check uses the **same questions across all three modes within each cap**, excluding a question whenever any mode exceeded that cap. This removes the token advantage of overruns, while also excluding some of the hardest inputs.

| Cap | Questions | Mode | Precision | Recall | Complete % | Answer F1 |
|---:|---:|:---|---:|---:|---:|---:|
| 256 | 944 | Adaptive | 43.32 | 95.14 | 90.15 | 78.58 |
| 256 | 944 | Selective | 49.65 | 94.35 | 88.24 | 78.45 |
| 256 | 944 | Evidence | 51.55 | 96.20 | 91.74 | 77.99 |
| 384 | 989 | Adaptive | 34.90 | 96.84 | 93.83 | 77.56 |
| 384 | 989 | Selective | 43.83 | 95.19 | 90.39 | 77.82 |
| 384 | 989 | Evidence | 46.56 | 96.88 | 93.12 | 77.41 |
| 512 | 995 | Adaptive | 32.55 | 97.02 | 94.07 | 77.69 |
| 512 | 995 | Selective | 42.45 | 95.34 | 90.55 | 77.79 |
| 512 | 995 | Evidence | 45.13 | 97.02 | 93.37 | 77.26 |

## Bridge and comparison questions

There are 796 bridge and 204 comparison questions. This breakdown uses the full sample, including over-budget outputs.

| Cap | Type | Mode | Precision | Recall | Complete % | EM | Answer F1 |
|---:|:---|:---|---:|---:|---:|---:|---:|
| 256 | Bridge | Adaptive | 43.09 | 94.47 | 88.94 | 63.19 | 77.75 |
| 256 | Bridge | Selective | 49.28 | 93.59 | 86.81 | 63.44 | 77.81 |
| 256 | Bridge | Evidence | 49.74 | 95.71 | 90.70 | 62.94 | 77.48 |
| 256 | Comparison | Adaptive | 42.72 | 95.65 | 91.18 | 71.08 | 80.01 |
| 256 | Comparison | Selective | 47.41 | 95.43 | 90.69 | 70.59 | 79.19 |
| 256 | Comparison | Evidence | 48.70 | 97.39 | 94.61 | 69.12 | 77.73 |
| 384 | Bridge | Adaptive | 34.94 | 96.64 | 93.34 | 62.19 | 77.06 |
| 384 | Bridge | Selective | 44.01 | 94.78 | 89.45 | 62.94 | 77.59 |
| 384 | Bridge | Evidence | 46.00 | 96.59 | 92.34 | 62.69 | 77.30 |
| 384 | Comparison | Adaptive | 34.15 | 97.17 | 94.61 | 70.10 | 79.23 |
| 384 | Comparison | Selective | 41.65 | 96.52 | 93.14 | 69.61 | 78.42 |
| 384 | Comparison | Evidence | 45.64 | 97.83 | 95.59 | 68.63 | 77.24 |
| 512 | Bridge | Adaptive | 32.65 | 96.80 | 93.59 | 62.19 | 77.13 |
| 512 | Bridge | Selective | 42.94 | 94.94 | 89.70 | 62.81 | 77.53 |
| 512 | Bridge | Evidence | 45.18 | 96.69 | 92.59 | 62.69 | 77.30 |
| 512 | Comparison | Adaptive | 31.94 | 97.83 | 95.59 | 70.59 | 79.62 |
| 512 | Comparison | Selective | 39.93 | 96.96 | 93.63 | 69.61 | 78.56 |
| 512 | Comparison | Evidence | 43.46 | 98.26 | 96.08 | 68.63 | 76.84 |

At 384, evidence mode gained 0.24 answer F1 points on bridge questions relative to adaptive and lost 1.99 on comparisons. Only seven comparison questions changed F1. Five of the six losses still had all annotated support in both outputs. On row 979 the reader chose the wrong person after the context shrank from five sentences to two. On row 1656 the reader returned “People’s Republic of China” instead of “China”, which also reduced the token overlap score. The comparison results warrant a closer look at reasoning and answer formatting. They do not isolate a single cause.

## Model usage

Each row totals 1,000 questions. Flash calls and input tokens count the requests the strategy would issue independently, including verification. The measured reader prompt usage is attributed to each mode before deduplication. Replaying provider responses does not measure live latency or cost.

| Cap | Mode | Flash calls | Flash input tokens | Document tokens | Reader prompt tokens |
|---:|:---|---:|---:|---:|---:|
| 256 | Adaptive | 1,413 | 2,200,903 | 185,117 | 276,006 |
| 256 | Selective | 1,741 | 2,377,533 | 168,083 | 258,972 |
| 256 | Evidence | 2,828 | 3,463,540 | 174,525 | 265,423 |
| 384 | Adaptive | 1,122 | 1,970,196 | 228,765 | 319,658 |
| 384 | Selective | 1,708 | 2,329,621 | 189,446 | 280,339 |
| 384 | Evidence | 2,777 | 3,329,192 | 188,066 | 278,968 |
| 512 | Adaptive | 1,052 | 1,897,937 | 244,519 | 335,412 |
| 512 | Selective | 1,704 | 2,319,836 | 195,211 | 286,104 |
| 512 | Evidence | 2,771 | 3,292,560 | 192,380 | 283,282 |

At 384 tokens, evidence mode assessed 3,027 candidate sentences and vetoed 122. Recovery added 131 sources across 119 questions. A restored source can contain no annotated supporting sentence. The fact-level gains above include changes from the entire algorithm.

## Protocol

The sample covers [HotpotQA distractor validation](https://huggingface.co/datasets/hotpotqa/hotpot_qa) rows 850–1849, zero-based. The runner pins ten page hashes. The 1,000 questions have distinct IDs and question strings. Neither overlaps the 100 questions in the [adaptive study](ADAPTIVE_RAG.md) or the 500 in the [selective study](SELECTIVE_RAG.md). The earlier 100 questions were used to check the implementation and refine recovery before collecting evidence-mode scores on this sample.

Each article is a title line followed by its sentences. Blank lines separate sources. All modes receive the same question, candidate text, source grouping and two-source minimum. Gold answers, question types and supporting-fact labels are used for evaluation only.

- **Pruner.** Local [Flash v1.3 BF16 isolated](../local/flash-v13-profile.json) on an AMD Radeon RX 9070 XT. The collector uses very small and large caps to record both scoring paths. It reuses identical provider requests, keyed by their complete serialized content. The [v0.2.1 distribution](https://pypi.org/project/lessiswise/0.2.1/) runs adaptive and selective. The v0.3.0 checkout runs evidence. Each interpreter replays its own planner, checks, budget decisions and renderer against the recorded responses. Missing requests fail the run.
- **Reader.** Local [Qwen3.5-4B Q4_K_M](../local/qa-reader-profile.json) on llama.cpp b11669 with temperature 0, seed 42, thinking disabled and a 96-token answer limit. Identical question and context pairs share a single response. Document caps use this reader's tokenizer without additional special tokens. Reader prompt counts also include the question, instructions and chat template.
- **Evidence.** Verify every source map before measuring. Credit a supporting fact only when the entire original annotated sentence survives. Count any original sentence with retained non-whitespace content in the precision denominator, including fragments. Titles and separators are excluded. Report corpus precision and recall and their harmonic mean. Complete evidence is the fraction of questions retaining all annotated supporting facts. Unannotated sentences can still help the reader.
- **Transitions.** For each question, compare the sets of retained gold (article title, sentence index) pairs. Regression and recovery rates use all questions as the denominator. The JSON also includes losses as a fraction of previously retained facts and recoveries as a fraction of previously missing facts.
- **Answers and uncertainty.** Use mean normalized exact match and answer-token F1 with [HotpotQA scoring](https://github.com/hotpotqa/hotpot/blob/master/hotpot_evaluate_v1.py). Paired 95% percentile bootstrap intervals use 10,000 resamples of whole questions with seed 42. Each resample recomputes corpus-level evidence ratios. The budgets reuse the same questions. Conclusions apply to this contiguous sample, candidate set, prompt and reader.
- **Checks.** All 9,000 outputs passed source-map validation and retained at least two sources. All 2,574 distinct reader inputs completed normally. The installed v0.3.0 wheel independently reproduced all 3,000 evidence pruning records.

## Reproduce

From the checkout root with the [local Flash runtime and QA reader](../local/README.md) installed, use PowerShell and the Windows ROCm profile. The Flash interpreter uses the baseline package first for baseline collection, then the checkout for evidence collection. Use isolated Python for pruning to keep the versions separate.

~~~powershell
uv sync --locked --extra all
uv venv --python 3.12 .tools/baseline-021
uv pip install --python .tools/baseline-021/Scripts/python.exe lessiswise==0.2.1 httpx
$previousPath = $env:PYTHONPATH
try {
    $env:PYTHONPATH = (Resolve-Path .tools/baseline-021/Lib/site-packages).Path
    .\.tools\pplx-v13-compiled\Scripts\python.exe -m benchmarks.evidence_rag collect
    $env:PYTHONPATH = (Resolve-Path src).Path
    .\.tools\pplx-v13-compiled\Scripts\python.exe -m benchmarks.evidence_rag collect
} finally {
    $env:PYTHONPATH = $previousPath
}
.\scripts\local-server.ps1 -Action Start
try {
    .\.tools\baseline-021\Scripts\python.exe -I benchmarks/evidence_rag.py prune
    .\.venv\Scripts\python.exe -I benchmarks/evidence_rag.py prune
    .\.venv\Scripts\python.exe -I benchmarks/evidence_rag.py evaluate
} finally {
    .\scripts\local-server.ps1 -Action Stop
}
.\.venv\Scripts\python.exe -I benchmarks/evidence_rag.py summary
~~~

Collection and reader evaluation resume in `benchmark-results/evidence-v0.3.0/`. Use the same fresh `--directory` at each stage if changing hardware, models, scoring requests or prompts. The optional `evaluate --baseline-only` stage can cache baseline answers before evidence scoring completes. Run `evaluate` again for the full comparison. Only aggregate results are tracked. The summary stage needs just `metrics.json`.
