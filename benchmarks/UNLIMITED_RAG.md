# Unlimited RAG versus regular two-stage pruning

[Runner](evidence_rag.py) · [Aggregate results](results/unlimited-rag-v0.3.0.json) · [Same questions with token targets](EVIDENCE_RAG.md)

All four modes ran on the same 1,000 HotpotQA questions with no output token target. **Two-stage produced the shortest prompts and the highest evidence precision. Evidence retained the most annotated facts.** Adaptive had the fewest pruning requests and the most questions with complete evidence. None of the three RAG modes showed a clear improvement in answer F1 over two-stage with this reader.

## Evidence and answers

The sample contains 2,395 annotated supporting sentences. **Gold / kept** counts fully retained supporting sentences and retained original sentences. **Complete** counts questions retaining every supporting sentence. Scores are percentages.

| Mode | Gold / kept | Precision | Recall | Evidence F1 | Complete / 1,000 | Exact match | Answer F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Two-stage | 2,155 / 4,103 | **52.52** | 89.98 | **66.33** | 797 | **64.10** | 77.49 |
| Adaptive | 2,323 / 7,645 | 30.39 | 96.99 | 46.27 | **940** | 63.70 | 77.45 |
| Selective | 2,283 / 5,615 | 40.66 | 95.32 | 57.00 | 905 | **64.10** | **77.68** |
| Evidence | **2,325** / 5,365 | 43.34 | **97.08** | 59.92 | 935 | 63.90 | 77.21 |

Evidence kept all 2,155 supporting facts retained by two-stage and added 170 of the 240 it missed. The extra 1,262 sentences included 1,092 without a supporting-fact annotation. That trade-off raised recall by 7.10 percentage points and lowered precision by 9.18 points. Unannotated text can still help a reader.

### What happened when support became complete?

Each row compares a RAG mode with two-stage. The last column covers only questions that moved from incomplete to complete evidence.

| Mode | Facts gained / lost | Complete gained / lost | Answer F1 wins / losses overall | F1 wins / ties / losses on newly complete questions |
|---|---:|---:|---:|---:|
| Adaptive | 168 / 0 | 143 / 0 | 30 / 35 | 16 / 122 / 5 |
| Selective | 129 / 1 | 109 / 1 | 25 / 24 | 16 / 89 / 4 |
| Evidence | 170 / 0 | 138 / 0 | 22 / 25 | 14 / 120 / 4 |

For Evidence, the reader's answer F1 stayed the same on 120 of the 138 newly complete questions. On the other 862 questions, F1 improved on 8 and declined on 21. The reader can answer correctly with partial support or make a mistake even with every annotated sentence present. These counts describe the changes without isolating their cause.

### Paired 95% intervals

The intervals are percentage-point differences from two-stage. All three answer F1 intervals include zero.

| Mode | Precision | Recall | Complete | Answer F1 |
|---|---:|---:|---:|---:|
| Adaptive | [−23.45, −20.89] | [+5.96, +8.09] | [+12.20, +16.50] | [−1.19, +1.11] |
| Selective | [−13.00, −10.78] | [+4.38, +6.36] | [+8.90, +12.70] | [−0.81, +1.22] |
| Evidence | [−10.25, −8.21] | [+6.03, +8.20] | [+11.70, +16.00] | [−1.25, +0.72] |

## Model usage

The original documents contained 1,375,948 tokens. Document reduction measures the share removed. Reader prompts also include the question, instructions and chat template. Totals attribute all requests and prompt tokens to each mode independently, before sharing identical responses.

| Mode | Flash calls | Flash input tokens | Document tokens | Document reduction | Reader prompt tokens | Prompt change vs two-stage |
|---|---:|---:|---:|---:|---:|---:|
| Two-stage | 1,946 | 2,525,192 | 156,393 | 88.63% | 247,277 | — |
| Adaptive | 1,000 | 1,823,238 | 259,643 | 81.13% | 350,536 | +41.76% |
| Selective | 1,704 | 2,313,768 | 202,244 | 85.30% | 293,137 | +18.55% |
| Evidence | 2,764 | 3,239,857 | 198,066 | 85.61% | 288,969 | +16.86% |

The two-source minimum restored a missing source on 89 questions in each RAG mode. Adaptive stopped after paragraph scoring in every case. Selective refined 697 questions. Evidence refined 981 and recovered 144 additional source introductions across 127 questions.

Evidence checked 2,430 proposed sentence cuts. **No verification score reached the veto threshold of 0.50.** With no output target, the checks covered only high-confidence proposed deletions. The [budgeted runs](EVIDENCE_RAG.md) also checked weaker candidates for budget fitting and did produce vetoes. On this sample the extra verification calls did not change unlimited output. The other evidence protections and source recovery were still active.

## Protocol and checks

- **Sample.** [HotpotQA distractor validation](https://huggingface.co/datasets/hotpotqa/hotpot_qa) rows 850–1849, zero-based, with 796 bridge and 204 comparison questions. The runner verifies ten page hashes and unique IDs and question strings. This reuses the budgeted study's sample for direct comparison. The JSON includes results by question type.
- **Inputs.** Each mode used the v0.3.0 checkout with the same goal and article text, each title on its own first line. The baseline uses the default `PruningPolicy.for_goal()`. The three RAG modes use article IDs for grouping and `min_sources=2` before refinement. All four use `max_output_tokens=None`. Model context and request limits still apply. The algorithms never receive the answer or supporting-fact labels.
- **Models.** Local [Flash v1.3 BF16 isolated](../local/flash-v13-profile.json) and [Qwen3.5-4B Q4_K_M](../local/qa-reader-profile.json) with llama.cpp b11669, temperature 0, seed 42, thinking disabled and a 96-token answer limit. The answer limit is independent of the pruning target. Document counts use the reader tokenizer without special tokens.
- **Reuse.** We reran selection, refinement, rendering and measurement for every mode. The local cache matched Flash requests by a hash of the full serialized request, and reader inputs by model, question and exact context under the same reader settings. Collection required 139 new Flash requests. Of 2,609 distinct reader inputs, 2,215 matched the prior study and 394 required new answers. The counts above describe model work per mode. Replay does not measure live latency.
- **Scoring.** Source maps credit only entire original supporting sentences. Any retained non-whitespace content counts a sentence in the precision denominator, including fragments. Titles and separators are excluded. Evidence precision and recall use corpus counts. Answer exact match and F1 use mean [HotpotQA scores](https://github.com/hotpotqa/hotpot/blob/master/hotpot_evaluate_v1.py). Paired percentile intervals use 10,000 resamples of whole questions with seed 42, recomputing corpus ratios each time.
- **Validation.** All 4,000 outputs passed mapping and coverage checks. All 3,000 RAG outputs retained at least two sources. Every distinct reader response finished normally. A second replay reproduced the pruning and metric records. The earlier 9,000 capped cases also matched their stored output text, token counts, credited facts and pruning call counts.

## Reproduce

From the checkout root with the [local models](../local/README.md) installed, use Windows PowerShell. A clean run collects every required score and answer. The stages resume in `benchmark-results/unlimited-v0.3.0/`. Use the same fresh `--directory` throughout if the models or prompts change.

~~~powershell
uv sync --locked --extra all
$previousPath = $env:PYTHONPATH
try {
    $env:PYTHONPATH = (Resolve-Path src).Path
    .\.tools\pplx-v13-compiled\Scripts\python.exe -m benchmarks.evidence_rag collect --unlimited
} finally {
    $env:PYTHONPATH = $previousPath
}
powershell.exe -NoProfile -File .\scripts\local-server.ps1 -Action Start
try {
    .\.venv\Scripts\python.exe -I benchmarks/evidence_rag.py prune --unlimited
    .\.venv\Scripts\python.exe -I benchmarks/evidence_rag.py evaluate --unlimited
} finally {
    powershell.exe -NoProfile -File .\scripts\local-server.ps1 -Action Stop
}
.\.venv\Scripts\python.exe -I benchmarks/evidence_rag.py summary --unlimited
~~~
