# Evidence pruning in v0.4.0

[Runner](evidence_v04.py) · [Aggregate results](results/evidence-rag-v0.4.0.json) · [Previous unlimited study](UNLIMITED_RAG.md)

**The v0.4.0 release uses risk-based verification, guarded fallback and the evidence graph.** It keeps the v0.3.0 rule for restoring a missing article's title and opening sentence. The targeted sentence recovery experiment stays in the benchmark.

Compared with v0.3.0, v0.4.0 used 9.7–15.9% fewer pruning requests, with higher evidence precision and mean answer F1 at each target. The tradeoff was a net loss of five to seven supporting facts out of 2,419 per target. **Recall declined at every tested target.** Risk-based verification alone produced identical text across all 4,000 comparisons and saved 284 to 459 calls per 1,000 questions.

## Changes under test

- **Risk only** skips the three extra predicates for high-confidence, low-risk optional cuts. It packs the remaining questions by window within provider limits. Overflow and thorough mode retain full verification of proposed cuts.
- **Fallback only** replaces whole-paragraph retention when no body sentence reaches 0.80 keep confidence. It protects the lead, the strongest sentence, title references, goal terms, numbers, conditions and likely dependencies.
- **Graph only** links question mentions, headings, unambiguous aliases and cross-article references. It uses sentence scores to select bridges, preserves likely antecedents and protects the strongest fact for each named comparison source. A disconnected aside above 0.90 drop probability in a well-supported paragraph that fits can be removed only after verification. Stricter caller thresholds apply.
- **Recovery only** ranks omitted sources and sentences using paragraph scores, title links, missing query terms and cues for dates or places. It restores at most two sources with their relevant sentences and context, without evicting existing text or sending an extra inference request.
- **All four** combines all four experiments, including targeted recovery.
- **v0.4.0** (the `candidate` arm in the JSON) uses the normal opt-in `granularity="evidence"` policy with the first three improvements. The public default remains `two_stage`. Only the benchmark controls the individual switches.

## Evidence and answers

Each row covers the same 1,000 questions and 2,419 annotated facts. Scores are percentages. **Gold / kept** counts fully retained supporting sentences and all retained sentences. **Complete** counts questions retaining every annotated fact. **Gained / lost** counts individual facts relative to v0.3.0 at the same target, including swaps within a question. **EM** is answer exact match.

| Target | Mode | Gold / kept | Precision | Recall | Evidence F1 | Complete | Gained / lost | EM | Answer F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | v0.3.0 | 2,347 / 4,547 | 51.62 | 97.02 | 67.38 | 936 | — | 65.70 | 79.12 |
| 256 | Risk only | 2,347 / 4,547 | 51.62 | 97.02 | 67.38 | 936 | 0 / 0 | 65.70 | 79.12 |
| 256 | Fallback only | 2,344 / 4,524 | 51.81 | 96.90 | 67.52 | 933 | 0 / 3 | 65.70 | 79.12 |
| 256 | Graph only | 2,345 / 4,548 | 51.56 | 96.94 | 67.32 | 934 | 4 / 6 | 65.90 | 79.25 |
| 256 | Recovery only | 2,349 / 4,552 | 51.60 | 97.11 | 67.39 | 938 | 3 / 1 | 65.30 | 78.72 |
| 256 | All four | 2,343 / 4,528 | 51.74 | 96.86 | 67.45 | 932 | 6 / 10 | 65.50 | 78.85 |
| 256 | v0.4.0 | 2,342 / 4,525 | 51.76 | 96.82 | 67.45 | 931 | 4 / 9 | 65.90 | 79.25 |
| 384 | v0.3.0 | 2,358 / 4,957 | 47.57 | 97.48 | 63.94 | 945 | — | 65.70 | 79.07 |
| 384 | Risk only | 2,358 / 4,957 | 47.57 | 97.48 | 63.94 | 945 | 0 / 0 | 65.70 | 79.07 |
| 384 | Fallback only | 2,355 / 4,900 | 48.06 | 97.35 | 64.35 | 942 | 0 / 3 | 65.70 | 79.07 |
| 384 | Graph only | 2,355 / 4,943 | 47.64 | 97.35 | 63.98 | 942 | 2 / 5 | 66.00 | 79.34 |
| 384 | Recovery only | 2,361 / 4,986 | 47.35 | 97.60 | 63.77 | 948 | 5 / 2 | 65.20 | 78.57 |
| 384 | All four | 2,355 / 4,913 | 47.93 | 97.35 | 64.24 | 942 | 7 / 10 | 65.50 | 78.84 |
| 384 | v0.4.0 | 2,352 / 4,886 | 48.14 | 97.23 | 64.39 | 939 | 2 / 8 | 66.00 | 79.34 |
| 512 | v0.3.0 | 2,360 / 5,107 | 46.21 | 97.56 | 62.72 | 946 | — | 65.80 | 79.21 |
| 512 | Risk only | 2,360 / 5,107 | 46.21 | 97.56 | 62.72 | 946 | 0 / 0 | 65.80 | 79.21 |
| 512 | Fallback only | 2,357 / 5,039 | 46.78 | 97.44 | 63.21 | 943 | 0 / 3 | 65.80 | 79.21 |
| 512 | Graph only | 2,356 / 5,087 | 46.31 | 97.40 | 62.78 | 942 | 1 / 5 | 66.10 | 79.44 |
| 512 | Recovery only | 2,364 / 5,141 | 45.98 | 97.73 | 62.54 | 950 | 6 / 2 | 65.30 | 78.71 |
| 512 | All four | 2,357 / 5,051 | 46.66 | 97.44 | 63.11 | 943 | 7 / 10 | 65.50 | 78.84 |
| 512 | v0.4.0 | 2,353 / 5,019 | 46.88 | 97.27 | 63.27 | 939 | 1 / 8 | 66.10 | 79.44 |
| Unlimited | v0.3.0 | 2,360 / 5,222 | 45.19 | 97.56 | 61.77 | 946 | — | 65.80 | 79.21 |
| Unlimited | Risk only | 2,360 / 5,222 | 45.19 | 97.56 | 61.77 | 946 | 0 / 0 | 65.80 | 79.21 |
| Unlimited | Fallback only | 2,357 / 5,139 | 45.86 | 97.44 | 62.37 | 943 | 0 / 3 | 65.80 | 79.21 |
| Unlimited | Graph only | 2,356 / 5,198 | 45.33 | 97.40 | 61.86 | 942 | 1 / 5 | 66.10 | 79.44 |
| Unlimited | Recovery only | 2,364 / 5,259 | 44.95 | 97.73 | 61.58 | 950 | 6 / 2 | 65.20 | 78.68 |
| Unlimited | All four | 2,357 / 5,150 | 45.77 | 97.44 | 62.28 | 943 | 7 / 10 | 65.40 | 78.81 |
| Unlimited | v0.4.0 | 2,353 / 5,115 | 46.00 | 97.27 | 62.46 | 939 | 1 / 8 | 66.10 | 79.44 |

**Why keep the original recovery rule?** At unlimited tokens v0.4.0 reached 46.00% precision and 79.44 answer F1, compared with 45.77% and 78.81 for all four. It used the same 2,316 pruning calls and 1,733 fewer reader prompt tokens. Targeted recovery did retain four more supporting facts. With recovery as the only change, answer F1 fell on six questions and improved on none. Both versions already retained every annotated fact on those six questions.

**Recall remains a tradeoff.** Without a cap, v0.4.0 gained one fact and lost eight versus v0.3.0. Seven questions lost complete evidence and none gained it. All four answer F1 wins and the one loss occurred among the 939 questions where both versions retained every annotated fact. The paired recall intervals fall below zero at 384, 512 and unlimited tokens. At 256 tokens v0.4.0 exceeded the cap on 56 questions, compared with 52 for v0.3.0.

Version 0.4.0 met the original unlimited targets for recall (at least 97.08%) and answer F1 (at least 77.5), which the new sample's baseline also met. Complete evidence reached 93.9%, one question short of 94%. Precision, pruning requests and reader prompt tokens missed the respective targets of 50%, 2,000 and 270,000.

## Paired changes for v0.4.0

Intervals are 95% paired percentile bootstrap intervals for the change in percentage points from v0.3.0, using 10,000 resamples of questions with seed 42. Each resample recomputes the evidence ratios. F1 wins and losses count questions with different answer scores.

| Target | Changed texts | Precision Δ | Recall Δ | Answer F1 Δ | F1 wins / losses | Call reduction |
|---|---:|---:|---:|---:|---:|---:|
| 256 | 133 | [-0.16, +0.44] | [-0.49, +0.04] | [-0.05, +0.40] | 3 / 2 | 9.7% |
| 384 | 152 | [+0.29, +0.86] | [-0.50, -0.04] | [+0.03, +0.60] | 4 / 0 | 14.3% |
| 512 | 159 | [+0.41, +0.95] | [-0.53, -0.08] | [-0.04, +0.57] | 4 / 1 | 15.5% |
| Unlimited | 164 | [+0.54, +1.09] | [-0.53, -0.08] | [-0.04, +0.57] | 4 / 1 | 15.9% |

## Inference and token usage

Totals across 1,000 questions. Verification requests are included in pruning calls. The target applies to the document. An overrun means protected content prevented the pruner from fitting the requested cap.

| Target | Mode | Calls | Verification calls | Flash input | Document tokens | Reader prompt | Over cap |
|---|---|---:|---:|---:|---:|---:|---:|
| 256 | v0.3.0 | 2,793 | 812 | 3,437,762 | 171,835 | 262,776 | 52 |
| 256 | Risk only | 2,509 | 528 | 3,210,899 | 171,835 | 262,776 | 52 |
| 256 | Fallback only | 2,805 | 824 | 3,446,025 | 171,462 | 262,403 | 52 |
| 256 | Graph only | 2,798 | 817 | 3,428,089 | 171,890 | 262,831 | 56 |
| 256 | Recovery only | 2,793 | 812 | 3,437,762 | 172,191 | 263,131 | 52 |
| 256 | All four | 2,523 | 542 | 3,205,002 | 171,847 | 262,787 | 56 |
| 256 | v0.4.0 | 2,523 | 542 | 3,205,002 | 171,517 | 262,458 | 56 |
| 384 | v0.3.0 | 2,763 | 782 | 3,323,428 | 184,746 | 275,689 | 9 |
| 384 | Risk only | 2,353 | 372 | 2,926,245 | 184,746 | 275,689 | 9 |
| 384 | Fallback only | 2,780 | 799 | 3,338,549 | 183,589 | 274,532 | 9 |
| 384 | Graph only | 2,768 | 787 | 3,323,421 | 184,409 | 275,352 | 10 |
| 384 | Recovery only | 2,763 | 782 | 3,323,428 | 186,247 | 277,190 | 9 |
| 384 | All four | 2,369 | 388 | 2,931,531 | 184,718 | 275,661 | 10 |
| 384 | v0.4.0 | 2,369 | 388 | 2,931,531 | 183,252 | 274,195 | 10 |
| 512 | v0.3.0 | 2,757 | 777 | 3,279,456 | 189,569 | 280,513 | 3 |
| 512 | Risk only | 2,309 | 329 | 2,816,225 | 189,569 | 280,513 | 3 |
| 512 | Fallback only | 2,774 | 794 | 3,296,117 | 188,213 | 279,157 | 3 |
| 512 | Graph only | 2,762 | 782 | 3,282,253 | 188,948 | 279,892 | 3 |
| 512 | Recovery only | 2,757 | 777 | 3,279,456 | 191,363 | 282,307 | 3 |
| 512 | All four | 2,331 | 351 | 2,829,225 | 189,315 | 280,259 | 3 |
| 512 | v0.4.0 | 2,331 | 351 | 2,829,225 | 187,592 | 278,536 | 3 |
| Unlimited | v0.3.0 | 2,754 | 774 | 3,242,991 | 193,396 | 284,340 | — |
| Unlimited | Risk only | 2,295 | 315 | 2,742,415 | 193,396 | 284,340 | — |
| Unlimited | Fallback only | 2,772 | 792 | 3,262,418 | 191,667 | 282,611 | — |
| Unlimited | Graph only | 2,761 | 781 | 3,250,872 | 192,713 | 283,657 | — |
| Unlimited | Recovery only | 2,754 | 774 | 3,242,991 | 195,200 | 286,144 | — |
| Unlimited | All four | 2,316 | 336 | 2,757,605 | 192,717 | 283,661 | — |
| Unlimited | v0.4.0 | 2,316 | 336 | 2,757,605 | 190,984 | 281,928 | — |

## Results when every configuration fits

This subset excludes a question whenever any of the seven configurations exceeds the given target. Each pair shows v0.3.0 → v0.4.0. This subset depends on the target and is a sensitivity check.

| Target | Questions | Precision | Recall | Answer F1 |
|---|---:|---:|---:|---:|
| 256 | 941 | 53.46 → 53.63 | 97.18 → 96.82 | 79.52 → 79.69 |
| 384 | 988 | 48.22 → 48.79 | 97.49 → 97.24 | 79.55 → 79.82 |
| 512 | 996 | 46.47 → 47.13 | 97.59 → 97.30 | 79.40 → 79.62 |

The [aggregate JSON](results/evidence-rag-v0.4.0.json) also breaks the results down by bridge and comparison questions and includes each individual change's paired intervals, supporting-fact transitions, verified sentences, vetoes and overrun sizes.

## Protocol and reproduction

- **Sample.** [HotpotQA distractor validation](https://huggingface.co/datasets/hotpotqa/hotpot_qa) rows 1850–2849, zero-based. The 1,000 questions comprise 794 bridge questions and 206 comparisons. All IDs and normalized question strings are unique and disjoint from the previous 1,600 benchmark questions. Ten page hashes pin the input. Development used the previous sample and synthetic regression cases. Supporting facts and answers are withheld from the pruner.
- **Pruner.** The baseline uses the published 0.3.0 wheel. Each individual change runs with the other three disabled. The v0.4.0 row uses the unmodified Evidence policy. The recovery-only and four-change experiments load [targeted recovery](targeted_recovery.py) from the benchmark directory. Every run gets the same goal, articles and title-based source grouping with `min_sources=2`. Capped runs use the exact reader tokenizer without special tokens. Unlimited runs omit the cap entirely. Score collection exercises both the fitting and overflowing paths before replay at the real budgets.
- **Reader.** Local [Flash v1.3 BF16 isolated](../local/flash-v13-profile.json) scores the pruning requests. [Qwen3.5-4B Q4_K_M](../local/qa-reader-profile.json) on llama.cpp b11669 answers from the retained text with temperature 0, seed 42, thinking disabled and a separate 96-token answer limit. Reader prompts include the instructions, question and chat template.
- **Reuse.** The runner matches exact serialized Flash requests by digest, then replays every pruning decision and rendering step. Each unique model, question and retained text receives one answer shared across all matching configurations. Costs count the full request workload for each run. Cache reuse precludes a latency comparison.
- **Scoring.** Source maps credit only whole annotated supporting sentences. Any retained non-whitespace content puts a sentence in the precision denominator, including fragments. Titles and separators are excluded. Evidence precision, recall and F1 use corpus counts. Complete evidence requires every annotated fact for the question. Unannotated sentences can still help a reader. Exact match and answer F1 are means of the normalized [HotpotQA scores](https://github.com/hotpotqa/hotpot/blob/master/hotpot_evaluate_v1.py).
- **Checks.** All 28,000 results passed coverage and mapping checks and retained at least two sources. With all changes disabled, the checkout matched all 4,000 baseline records after accounting for the package version. An isolated installation of the built v0.4.0 wheel reproduced all 24,000 v0.4.0 records with the benchmark harness. All 1,599 distinct reader inputs finished normally.
- **Scope.** The four targets reuse the same questions. The released configuration was selected after reviewing the individual and combined experiments on this sample, so its follow-up comparison is exploratory. The intervals describe this contiguous sample and reader. They are unadjusted for multiple comparisons. Individual changes can interact when combined.

From the checkout root with the [local models and runtime](../local/README.md) installed, use PowerShell. Use a new `--directory` consistently across stages when changing models, policies or prompts. Score collection and reader inference resume from per-question caches.

~~~powershell
uv sync --locked --extra all
uv venv --python 3.12 .tools/baseline-030
uv pip install --python .tools/baseline-030/Scripts/python.exe lessiswise==0.3.0 httpx
$previousPath = $env:PYTHONPATH
try {
    $env:PYTHONPATH = (Resolve-Path .tools/baseline-030/Lib/site-packages).Path
    .\.tools\pplx-v13-compiled\Scripts\python.exe -m benchmarks.evidence_v04 collect
    $env:PYTHONPATH = (Resolve-Path src).Path
    .\.tools\pplx-v13-compiled\Scripts\python.exe -m benchmarks.evidence_v04 collect
} finally {
    $env:PYTHONPATH = $previousPath
}
powershell.exe -NoProfile -File .\scripts\local-server.ps1 -Action Start
try {
    .\.tools\baseline-030\Scripts\python.exe -I benchmarks/evidence_v04.py prune
    .\.venv\Scripts\python.exe -I benchmarks/evidence_v04.py prune
    .\.venv\Scripts\python.exe -I benchmarks/evidence_v04.py evaluate
} finally {
    powershell.exe -NoProfile -File .\scripts\local-server.ps1 -Action Stop
}
.\.venv\Scripts\python.exe -I benchmarks/evidence_v04.py summary
~~~
