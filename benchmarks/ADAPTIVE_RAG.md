# Adaptive multi-hop RAG compared with v0.1.1

17 December 2026 · [Runner](adaptive_rag.py) · [Results and paired intervals](results/adaptive-rag-v0.2.0.json) · [Published baseline](https://pypi.org/project/lessiswise/0.1.1/)

On 100 fresh HotpotQA validation questions with a 384-token document target, adaptive pruning retained all annotated evidence on **96 questions**, up from **83** with v0.1.1 two-stage pruning. It made **42.3% fewer Flash calls** and used **21.2% fewer Flash input tokens**. Reader prompt tokens increased **29.7%**. The reader answered one fewer question exactly and F1 fell by 0.77 points.

Use adaptive pruning when keeping evidence from distinct documents matters and the reader has room for it. The existing `two_stage` default used fewer reader tokens and produced the highest exact match score among the pruned methods at each budget. This sample supports an evidence retention improvement. It does not establish an answer accuracy, latency or total cost improvement.

## Results

Each row covers the same 100 questions and 243 annotated supporting sentences. **Complete** counts questions for which the source map contains every supporting sentence in full. **Support** counts individual sentences retained. **EM** counts exact answers and **F1** is mean normalized answer token F1 on a 0–100 scale. Flash and reader input counts are totals across the 100 questions.

| Document target | Method | Complete | Support | EM | F1 | Flash calls | Flash input | Reader prompt |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| — | Unpruned | 100 | 243 | 57 | 68.75 | 0 | 0 | 144,137 |
| 256 | v0.1.1 paragraph | 60 | 197 | 56 | 66.61 | 100 | 179,595 | 26,142 |
| 256 | v0.1.1 two-stage | 81 | 222 | 63 | 73.92 | 196 | 246,913 | 23,144 |
| 256 | Adaptive, minimum 0 | 85 | 227 | 62 | 73.15 | 135 | 212,107 | 26,621 |
| 256 | **Adaptive, minimum 2** | **93** | **235** | 62 | 73.15 | 135 | 212,107 | 27,610 |
| 384 | v0.1.1 paragraph | 82 | 224 | 59 | 70.15 | 100 | 179,595 | 30,075 |
| 384 | v0.1.1 two-stage | 83 | 224 | 62 | 72.92 | 196 | 246,913 | 24,026 |
| 384 | Adaptive, minimum 0 | 88 | 231 | 61 | 72.15 | 113 | 194,592 | 30,176 |
| 384 | **Adaptive, minimum 2** | **96** | **239** | 61 | 72.15 | 113 | 194,592 | 31,165 |
| 512 | v0.1.1 paragraph | 88 | 231 | 60 | 71.15 | 100 | 179,595 | 32,219 |
| 512 | v0.1.1 two-stage | 83 | 224 | 62 | 72.92 | 196 | 246,913 | 24,182 |
| 512 | Adaptive, minimum 0 | 88 | 231 | 60 | 71.15 | 104 | 185,041 | 32,080 |
| 512 | **Adaptive, minimum 2** | **96** | **239** | 60 | 71.15 | 104 | 185,041 | 33,069 |

All 1,200 pruned outputs fit the specified document target, had complete scoring coverage and passed source-map validation. The target excludes the question, chat template and generated answer. The reader prompt column includes the question and template. No reader generations were truncated.

## Which changes mattered

- At 384 tokens, 87 questions fit immediately after adaptive paragraph selection. The remaining 13 required sentence scoring. The v0.1.1 two-stage policy refined 96 questions and used a sentence pass directly for the four short inputs.
- Setting `min_sources=0` isolates the effect of using paragraphs first on every input and refining only on overflow. Adding the two-source minimum restored a paragraph on nine questions and recovered complete evidence for eight of those nine. At all three budgets it left exact match unchanged relative to minimum zero. Here the rescued text fit without additional calls. A longer rescued paragraph can trigger extra calls on other inputs.
- At 384 tokens, adaptive minimum two gained complete support on 13 questions and lost it on zero compared with v0.1.1 two-stage. A paired bootstrap over questions gave a 95% interval of **+7 to +20 percentage points**. The F1 change interval was **−3.00 to +0.69 points**. Intervals use 10,000 resamples with seed 42. The three budgets reuse the same questions.
- The sample tests two-hop questions with supplied candidate documents. A source minimum may add distractors for questions with one or zero relevant documents. Repeated IDs, protected text, oversize paragraphs and later loss of a source have separate [regression cases](../tests/test_adaptive_rag.py).

## Protocol

The sample uses [HotpotQA](https://hotpotqa.github.io/) [distractor validation](https://huggingface.co/datasets/hotpotqa/hotpot_qa) rows 250–349, zero-based. The first 250 rows were excluded because of prior experiments. The runner checks the hash of the fetched rows. It joins each title and its sentences into a block, separates blocks with blank lines, and uses the title as a source ID. The pruner sees the question and context. Only the evaluator uses gold annotations and answers.

Local [Flash v1.3](../local/flash-v13-profile.json) BF16 isolated scored each distinct request once on a Radeon RX 9070 XT. The runner collected the potential overflow paths with a one-token target. During evaluation the actual [v0.1.1 wheel](https://pypi.org/project/lessiswise/0.1.1/) and v0.2.0 checkout ran in separate interpreters. Both executed their own planners, decisions, budget fitting, and renderers against the same recorded responses. The lookup key covers the entire request, including the marked context and questions. A missing key fails the run. Call and input totals count each policy's requests independently. No cloud requests or wall-clock savings are inferred from replay.

The [Qwen3.5-4B Q4_K_M reader](../local/qa-reader-profile.json) ran on llama.cpp b11669 with temperature zero, seed 42, thinking disabled and a 96-token answer limit. Its tokenizer counted the returned document without added special tokens. The reader answered each distinct question and context pair once, for 344 unique inputs. The scorer uses [HotpotQA normalization](https://github.com/hotpotqa/hotpot/blob/master/hotpot_evaluate_v1.py) and handles yes, no and noanswer separately. Results apply to this reader, prompt and sample.

## Reproduce

Run from the checkout root with the [local Flash runtime and QA reader](../local/README.md) installed. The example uses PowerShell and the Windows ROCm profile. The Flash interpreter must import the current checkout. The baseline uses isolated Python so it loads the installed release even if `PYTHONPATH` points at `src`.

~~~powershell
uv sync --locked --extra all
uv venv --python 3.12 .tools/baseline-011
uv pip install --python .tools/baseline-011/Scripts/python.exe lessiswise==0.1.1 httpx
uv venv --python 3.12 .tools/baseline-020
uv pip install --python .tools/baseline-020/Scripts/python.exe dist/lessiswise-0.2.0-py3-none-any.whl httpx
$env:PYTHONPATH = (Resolve-Path -LiteralPath src).Path
.\.tools\pplx-v13-compiled\Scripts\python.exe -m benchmarks.adaptive_rag collect
.\scripts\local-server.ps1 -Action Start
.\.tools\baseline-011\Scripts\python.exe -I benchmarks/adaptive_rag.py prune
.\.tools\baseline-020\Scripts\python.exe -I benchmarks/adaptive_rag.py prune
.\.venv\Scripts\python.exe -I benchmarks/adaptive_rag.py evaluate
.\scripts\local-server.ps1 -Action Stop
.\.venv\Scripts\python.exe -I benchmarks/adaptive_rag.py summary
~~~

By default the runner keeps the dataset, scores, pruned inputs, answers and per-question metrics in `benchmark-results/adaptive-v0.2.0/`. The summary stage needs only `metrics.json`. Collection and evaluation resume cached work. For a fresh model or prompt run, pass a new `--directory` to each stage. The repository includes aggregate results only.
