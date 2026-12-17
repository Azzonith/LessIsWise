# Selective sentence refinement on 500 HotpotQA questions

**Selective refinement recovered some of the precision lost by adaptive pruning.** At 384 document tokens it raised evidence precision from 35.70% to 45.54% and reduced reader prompt tokens by 12.8% versus v0.2.0. It cost 260 more Flash calls and lost complete evidence on 15 questions. Answer F1 rose by 0.59 points, with only eight questions changing score. The evidence tradeoff is much clearer than the answer gain.

Use `adaptive` when missing a supporting fact is expensive or calls to the pruner are limited. Try `selective` when reader input is expensive and some evidence loss is acceptable. The default `two_stage` still had the highest evidence precision, highest evidence F1 and smallest reader prompts at all three caps.

[Runner](selective_rag.py) · [Aggregate results and paired intervals](results/selective-rag-v0.2.1.json) · [Regression tests](../tests/test_selective_rag.py)

## What changed

Both RAG policies score paragraphs across the retrieved articles and keep representatives of the top two distinct scored sources in addition to the normal survivors. The two-source minimum restored a paragraph for 48 of the 500 questions. They use identical full sentence refinement and budget fitting when the selected paragraphs overflow. The minimum applies before these operations. In this experiment **all 3,000 RAG outputs retained at least two sources**.

When the paragraphs fit, v0.2.0 returns them. The experimental v0.2.1 `selective` policy does the following.

1. Check paragraphs with five or more sentence units, or at least three units and a paragraph keep probability below 0.80. A standalone title counts as a unit. Skip rescued paragraphs, protected or unassessed paragraphs, retention vetoes and code fences. Other survivors remain available as read-only context.
2. Allow a cut only if a kept sentence in that paragraph scores at least 0.80 for keep. A removed sentence must score strictly above the larger of 0.98 and the configured deletion threshold for drop. Continue to honor verification, request and cost limits.
3. Render the result with the original offsets. Restore the fitting paragraphs if tokenization expands the output. The audit reports `coverage.adaptive.refinement_trigger` (`none`, `selective` or `overflow`), the targeted paragraph IDs on the optional path, actual refinement and source survival.

These are fixed heuristics. The evaluation questions were held out from rule selection. Ordinary `for_goal()` still defaults to `two_stage`.

## Evidence and answers

All scores are percentages. **Gold / kept** counts fully retained supporting sentences divided by original sentences with any retained non-whitespace content. Precision uses these totals over all 500 questions. Recall divides the same numerator by 1,214 annotated supporting sentences. Evidence F1 combines those two ratios. **Complete** counts questions retaining every annotated sentence. Answer metrics are mean normalized exact match (EM) and answer-token F1, each scored independently of the evidence annotations.

| Cap | Version and mode | Gold / kept | Precision | Recall | Evidence F1 | Complete / 500 | EM | Answer F1 |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
| 256 | v0.1.1 two-stage | 1,070 / 1,861 | 57.50 | 88.14 | 69.59 | 380 | 64.60 | 78.57 |
| 256 | v0.2.0 adaptive | 1,144 / 2,563 | 44.64 | 94.23 | 60.58 | 442 | 65.00 | 79.07 |
| 256 | v0.2.1 selective | 1,133 / 2,255 | 50.24 | 93.33 | 65.32 | 433 | 65.60 | **79.40** |
| 384 | v0.1.1 two-stage | 1,085 / 1,966 | 55.19 | 89.37 | 68.24 | 390 | 64.20 | 78.52 |
| 384 | v0.2.0 adaptive | 1,182 / 3,311 | 35.70 | 97.36 | 52.24 | 472 | 64.20 | 78.65 |
| 384 | v0.2.1 selective | 1,164 / 2,556 | 45.54 | 95.88 | 61.75 | 457 | 65.00 | 79.24 |
| 512 | v0.1.1 two-stage | 1,087 / 2,000 | 54.35 | 89.54 | 67.64 | 391 | 64.20 | 78.52 |
| 512 | v0.2.0 adaptive | 1,189 / 3,546 | 33.53 | 97.94 | 49.96 | 477 | 64.20 | 78.49 |
| 512 | v0.2.1 selective | 1,170 / 2,648 | 44.18 | 96.38 | 60.59 | 461 | 65.00 | 79.24 |

The evaluator maps source offsets back to the dataset's sentence boundaries. A fragment counts in the denominator but cannot earn a supporting fact. Titles, separators and four empty non-gold sentences are excluded. As a sensitivity check, the share of copied non-whitespace characters drawn from annotated sentences, with titles counted in the denominator, was 52.49%, 36.77% and 44.84% respectively at 384. Unannotated context can still help a reader. Evidence precision measures overlap with the annotations.

## What moved answer F1

At 384, 438 paragraph selections fit and 62 overflowed. Selective checked 348 paragraphs across 260 fitting questions, changing 222 contexts. All overflow outputs and all untouched contexts matched v0.2.0. The optional pass removed 755 sentences from the retained count and lost credit for 18 supporting sentences. Of the 15 questions that lost evidence, 12 had unchanged answer F1, two improved and one got worse.

- On row 356, both RAG policies retained the two supporting facts about Bartlett’s Bridge. Selective reduced the context from 12 sentences to two. The reader gave “Worcester County” instead of “Worcester”, raising F1 from 0.67 to 1.
- On row 629, selective retained two of three supporting sentences. The question asked for one actor. The reader gave Michael Seater and Ashley Leggat together instead of Michael Seater alone. F1 fell from 1 to 0.57.

The table reports **selective minus the named baseline**, in percentage points. Ranges are paired 95% percentile bootstrap intervals from 10,000 resamples of whole questions (seed 42). Each sample recomputes the evidence ratios. The p-values are two-sided exact permutation tests of the mean answer F1 difference, swapping paired scores on every combination of non-tied questions.

| Cap | Baseline | Precision interval | Recall interval | Answer F1 change [interval] | F1 wins / losses | p |
|---:|:---|---:|---:|---:|---:|---:|
| 256 | v0.1.1 | [−8.58, −6.00] | [+3.96, +6.53] | +0.83 [−0.02, +1.80] | 9 / 1 | .066 |
| 256 | v0.2.0 | [+4.56, +6.71] | [−1.57, −0.33] | +0.33 [0.00, +0.80] | 3 / 0 | .250 |
| 384 | v0.1.1 | [−11.14, −8.26] | [+5.04, +8.09] | +0.72 [−0.16, +1.71] | 9 / 3 | .137 |
| 384 | v0.2.0 | [+8.54, +11.19] | [−2.30, −0.75] | +0.59 [+0.02, +1.30] | 6 / 2 | .086 |
| 512 | v0.1.1 | [−11.75, −8.74] | [+5.35, +8.43] | +0.72 [−0.16, +1.71] | 9 / 3 | .137 |
| 512 | v0.2.0 | [+9.30, +12.10] | [−2.39, −0.83] | +0.75 [+0.10, +1.53] | 7 / 2 | .043 |

Differences use unrounded scores. With so few non-ties the bootstrap and exact test can disagree near zero. The same 500 questions appear at each cap. None of the six answer F1 comparisons passes a Bonferroni correction at 5%. Treat the downstream gain as tentative for this particular reader and prompt.

## Model usage

Totals across 500 questions per setting. The cap applies to document tokens only. Reader prompt counts also include the question, instructions and chat template. Flash calls and inputs reflect each policy run before deduplication. No latency or price is inferred from replay.

| Cap | Version | Optional passes | Flash calls | Flash input tokens | Document tokens | Reader prompt tokens |
|---:|:---|---:|---:|---:|---:|---:|
| 256 | v0.1.1 | — | 975 | 1,262,286 | 71,695 | 117,406 |
| 256 | v0.2.0 | 0 | 706 | 1,103,351 | 91,340 | 137,059 |
| 256 | v0.2.1 | 139 | 845 | 1,179,451 | 83,737 | 129,456 |
| 384 | v0.1.1 | — | 975 | 1,262,286 | 76,298 | 122,010 |
| 384 | v0.2.0 | 0 | 565 | 990,032 | 115,249 | 160,969 |
| 384 | v0.2.1 | 260 | 825 | 1,155,755 | 94,602 | 140,322 |
| 512 | v0.1.1 | — | 975 | 1,262,286 | 77,720 | 123,432 |
| 512 | v0.2.0 | 0 | 530 | 954,239 | 122,744 | 168,464 |
| 512 | v0.2.1 | 294 | 824 | 1,151,593 | 97,949 | 143,669 |

## Protocol

- **Sample.** [HotpotQA](https://hotpotqa.github.io/) [distractor validation](https://huggingface.co/datasets/hotpotqa/hotpot_qa) rows 350–849, zero-based, disjoint from the [previous 100](ADAPTIVE_RAG.md). The runner pins five page hashes. Each article forms one block with the title on its own line. The article title also supplies the RAG source ID. The pruner sees only the question and retrieved text. Gold annotations and answers are used for scoring.
- **Pruner.** Local [Flash v1.3 BF16 isolated](../local/flash-v13-profile.json) scored each distinct request once. Collection forces both the overflow and optional branches before replay. A missing request fails the run. The [v0.1.1 release](https://pypi.org/project/lessiswise/0.1.1/), archived local v0.2.0 wheel and experimental v0.2.1 checkout each ran their own planning, pruning and rendering in separate interpreters on the same recorded responses. The current two-stage and adaptive modes separately reproduced all 3,000 baseline texts, request counts and output token counts.
- **Reader.** Local [Qwen3.5-4B Q4_K_M](../local/qa-reader-profile.json) on llama.cpp b11669, temperature 0, seed 42, thinking disabled, limit 96 answer tokens. Its tokenizer measured document tokens without added special tokens. The reader answered each distinct question and context once, for 1,151 inputs. The evaluator uses [HotpotQA normalization](https://github.com/hotpotqa/hotpot/blob/master/hotpot_evaluate_v1.py) and handles yes, no and noanswer separately.
- **Checks.** All 4,500 outputs passed source-map validation, completed pruning and fit their cap. All reader answers finished normally. These results cover a contiguous slice with supplied candidates and a single local reader.

## Reproduce

Run from the checkout root with the [local Flash runtime and QA reader](../local/README.md) installed. The original v0.2.0 wheel was built before modifying the checkout. Its SHA-256 is `40c4be140f0c6415fa37c153678fcd93afcfe36b1c7379eac6d6ef5625aa335f`. The following PowerShell commands use that wheel.

~~~powershell
uv sync --locked --extra all
uv venv --python 3.12 .tools/baseline-011
uv pip install --python .tools/baseline-011/Scripts/python.exe lessiswise==0.1.1 httpx
uv venv --python 3.12 .tools/baseline-020
uv pip install --python .tools/baseline-020/Scripts/python.exe dist/lessiswise-0.2.0-py3-none-any.whl httpx
$env:PYTHONPATH = (Resolve-Path -LiteralPath src).Path
.\.tools\pplx-v13-compiled\Scripts\python.exe -m benchmarks.selective_rag collect
.\scripts\local-server.ps1 -Action Start
try {
    .\.tools\baseline-011\Scripts\python.exe -I benchmarks/selective_rag.py prune
    .\.tools\baseline-020\Scripts\python.exe -I benchmarks/selective_rag.py prune
    .\.venv\Scripts\python.exe -I benchmarks/selective_rag.py prune
    .\.venv\Scripts\python.exe -I benchmarks/selective_rag.py evaluate
} finally {
    .\scripts\local-server.ps1 -Action Stop
}
.\.venv\Scripts\python.exe -I benchmarks/selective_rag.py summary
~~~

If you lack the unreleased wheel, omit the two `baseline-020` setup commands and replace its prune command with `.\.venv\Scripts\python.exe -I benchmarks/selective_rag.py prune --reproduce-v020`. This runs the current adaptive mode and writes the baseline only if the digest of all 1,500 records matches the original wheel run. A different Flash model or tokenizer can invalidate that check.

The working directory is `benchmark-results/selective-v0.2.1/`. Collection and reader evaluation resume cached work. Pass the same fresh `--directory` to each stage if changing hardware, models or prompts. The summary stage uses only `metrics.json`. Only aggregate results are included in the repository.
