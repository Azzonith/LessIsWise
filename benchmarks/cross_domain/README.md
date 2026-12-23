# Cross-domain evaluation protocol

The [v0.6.0 transfer study](#unified-v060) compares Unified with the v0.5.0 release and checks the four changes separately.

The [Unified follow-up](#unified-v050) evaluates v0.5.0 on fresh inputs. The original v0.4.0 baseline contains 32 inputs per workload, 352 in total. The [source lock](sources.json) records the retrieval URLs and SHA-256 digests. The [adapters](cases.py) take the first eligible distinct texts in a deterministic order, never using model performance for selection. The resulting input fingerprint is `b6051f966d4b546c9703c0a827660cebbc2c727536d530f1af0f7c637a06cf97`.

## What is measured

The pruner receives text and, for task-focused policies, a task description. Source-aware policies receive opaque IDs for the original articles, posts or web passages. Other inputs have one source even when they have several paragraphs. The two-source setting stays at its released default. Reference labels, accepted-answer flags, extraction offsets, QA answers, evaluation logs and generated patches are excluded from model metadata. Some references are necessarily present in the input text.

| Workload and source | Input and reference | Interpretation |
|---|---|---|
| Multi-hop QA · [HotpotQA](https://huggingface.co/datasets/hotpotqa/hotpot_qa) | Distractor validation from row 2850. Ten titled articles, annotated supporting sentences. | New slice after the v0.4.0 study. This is the only multi-hop benchmark here. |
| Single passage · [SQuAD](https://huggingface.co/datasets/rajpurkar/squad) | Distinct validation contexts. Up to eight per page. Most frequently annotated exact answer span, first annotation breaks ties. | Answer survival can overstate evidence preservation. |
| Multilingual · [XQuAD](https://huggingface.co/datasets/google/xquad) | 16 German and 16 Spanish contexts with their translated questions and answer spans. English task prefix. | A transfer check within the SQuAD family. The 96 QA question IDs are distinct. |
| Support · [Ask Ubuntu](https://askubuntu.com/) via [Stack Exchange](https://api.stackexchange.com/docs/answers-on-questions) | Use the question title as the task and competing replies in ID order as input. Score the full accepted reply. Strip HTML, decode entities. | A proxy for useful advice. Other answers may be equally good. The pinned request IDs came from highly voted 2022–23 threads. |
| Email · [Enron QA](https://huggingface.co/datasets/MichaelR207/enron_qa_0922) | Original forwarded/replied email bodies with quoted history. Preserve explicit questions. | Mechanical check of line prefixes through the first question mark, at least 12 characters, excluding common headers. Can include preceding prose and miss wrapped questions. No generated QA labels used. |
| Meetings · [QMSum](https://github.com/Yale-LILY/QMSum) | One specific query per test meeting. Use a single annotated interval of at most 2,400 characters, padded with intact nearby turns to at most 4,900. | Measures retention of relevant discussion in excerpts. The reference is broader than a minimal summary. |
| Documentation · [IBM TechQA via NVIDIA](https://huggingface.co/datasets/nvidia/TechQA-RAG-Eval) | Answerable forum questions with a unique verbatim answer in a 350–5,200 character technical note. | Measures retention of the published answer in documentation. |
| System logs · [Loghub HDFS](https://github.com/logpai/loghub/tree/master/HDFS) | Non-overlapping windows of 20 real records. Select the first component appearing 2–8 times. Preserve every complete record for that component. | An exact filtering task. Only the original log fields enter the text. No event templates or labels. |
| Agent history · [Nebius SWE-agent trajectories](https://huggingface.co/datasets/nebius/SWE-agent-trajectories) | One recorded trace per repository issue. Last eligible two command/observation pairs within 5,000 characters. Score the last fenced command and the full next response. | Model-generated agent actions on real software tasks. A state retention proxy, independent of whether the patch succeeded. Nothing is executed. |
| Web retrieval · [MS MARCO](https://huggingface.co/datasets/microsoft/ms_marco) | v2.1 validation search queries with at least two passages and a selected passage. Score all selected passages. | Selection labels can be incomplete. This does not measure HTML extraction. |
| Structured data · [FinQA](https://github.com/czyssrs/FinQA) | Test report excerpts with a table. Retain the annotated evidence rows and text passages. Table cells joined with pipes. | Evidence recovery in flattened tables. An intact schema and correct arithmetic require separate evaluation. |

The threads and documents are public source material, subject to each source's terms. Keep all raw documents, extracted text, email content, individual model responses and intermediate traces in the ignored local directory. Only aggregated metrics and source descriptors belong in the repository. The Ask Ubuntu API and Hugging Face viewer URLs can change. A checksum mismatch stops the study. Preserve the verified cache for exact replay. The API lock hashes canonicalized rows and selected post fields. No dataset scripts are imported.

## Paired design

- Compare sentence, paragraph, two-stage, adaptive, selective and evidence pruning on each goal. For the no-goal control, compare inline cleanup at sentence, paragraph and two-stage granularities. All nine run uncapped and again with a target of half the original token count, rounded down, minimum one. An unpruned baseline shows what each input originally contained.
- A separate panel uses the two shortest examples per workload. The four additional passage strategies (guarded, single-pass, keep-veto and block-first) and the two experimental-v1 modes (preserve facts and task focused) lack inline budget fitting. Compare their uncapped outputs with the same 22 inputs from the main study. The small panel screens for failures and estimates cost, with a bias towards short inputs.
- The pruner is local Flash v1.3. The runner rotates policy order and reuses identical requests within one input. Each policy gets charged for all requests it would make. Median and p95 provider times sum measured request times, including reused work. They are hardware-sensitive diagnostics, unsuitable for end-to-end latency claims. No cloud requests or prices are assumed.
- Validate the source map at generation. At aggregation, recheck the extract, case fingerprint, library version, full paired matrix and exact document token count with `o200k_base`. Count all statuses including skipped and fallback. An unchanged original can have perfect retention and zero savings.
- **Reference coverage** is the fraction of labeled non-whitespace Unicode characters retained at their original offsets. **Reference density** divides the same intersection by retained non-whitespace characters, with zero for empty output. This is a precision proxy. Sparse labels leave relevant context uncredited. **Complete** requires every labeled character on an input. **Miss** means none survived. **Whole** counts individual fully retained labeled spans. Repeated text elsewhere cannot earn credit.
- Average coverage, density and token reduction per input. The balanced suite gives each domain equal weight. Report total tokens separately for cost analysis. Count overruns even if protected material explains them. The common-fit slice includes only cases where every goal policy meets the cap, and will favor easier cases. The report also shows all workloads excluding HotpotQA.
- Run the pinned Qwen3.5-4B reader on original and pruned contexts for the 96 short-answer questions. Use the existing fixed greedy JSON prompt and reuse identical contexts per question. Score against the best accepted answer. English uses the project's QA scorer. German and Spanish use case-folded Unicode word tokens without removing articles. Answer F1 is a downstream check only for these tasks. The reader uses its own tokenizer for prompt usage.
- Use 2,000 paired bootstrap resamples within domains, seed 42, for exploratory 95% percentile intervals against two-stage. These intervals describe variation among these examples. They cannot establish transfer to unseen domains or account for all within-document correlations. No new pruning thresholds or router are trained on the suite. Reserve fresh sources for confirming any recommended policy.

## Reproducing the first study

Use the isolated wheel installation in the [Unified instructions](#unified-v050). Run from the repository root. See [Flash setup](../../local/README.md) and [the reader profile](../../local/qa-reader-profile.json). The Flash Python environment needs the same tiktoken encoding as the evaluation environment. The first run downloads public inputs. The commands below use the repository's Windows ROCm setup and a separate tokenizer installation. Use an unused loopback reader port. Only stop a server started for this run.

~~~powershell
uv pip install --target .tools/cross-tokenizer --no-deps "tiktoken==0.14.0"
.venv/Scripts/python.exe -m benchmarks.cross_domain.run prepare
$prior = $env:PYTHONPATH
try {
    $env:PYTHONPATH = "$(Resolve-Path .tools/unified-baseline);$(Resolve-Path .tools/cross-tokenizer)"
    .tools/pplx-v13-compiled/Scripts/python.exe -m benchmarks.cross_domain.run main
    .tools/pplx-v13-compiled/Scripts/python.exe -m benchmarks.cross_domain.run panel
} finally {
    $env:PYTHONPATH = $prior
}
powershell.exe -NoProfile -File scripts/local-server.ps1 -Action Start
try {
    .venv/Scripts/python.exe -m benchmarks.cross_domain.reader
} finally {
    powershell.exe -NoProfile -File scripts/local-server.ps1 -Action Stop
}
.venv/Scripts/python.exe -m benchmarks.cross_domain.report
~~~

Each command accepts `--directory`. Use a new directory for changed policies, providers, prompts or models. Each paired block is saved atomically and can be resumed. In the event of a documented machine interruption, `--retry-deadlines` archives and repeats the entire affected case. The aggregate defaults to `benchmark-results/cross-domain/summary.json`. The report command refuses to aggregate a partially completed matrix.

## Unified v0.5.0

See the [comparison](../UNIFIED.md) and [aggregate](../results/unified-v0.5.0.json). The follow-up doubles the main sample to 64 per workload, 704 overall, and the matched short panel to four per workload, 44 overall. The two Unified runs are the same public planner with and without a goal. All nine main v0.4.0 configurations and both Unified uses run on every input both uncapped and at half the original token count. The six other v0.4.0 configurations run uncapped on the short panel. Include every status in comparisons. The QA reader evaluates all 192 questions with their original contexts and every distinct extract for those questions.

The [new source lock](fresh.json) and [sample builder](fresh.py) reuse the same data families. The builder excludes normalized input text, matching workload IDs, previous QA IDs, report pages and overlapping log records from the original sample. HotpotQA starts at validation row 3000. XQuAD contributes 32 examples in each language. The support threads change, QMSum uses training excerpts and HDFS uses 15-record windows to avoid reusing any of the earlier log records. The inputs are fresh within these datasets. Source families, entities and topics may overlap. The ordered suite SHA-256 is `9d016a46ed42e2c30c66e593ea1ef797e36604d5609e821cdf6869cc2e46c4e7`.

Historical algorithms and their mode names are confined to the benchmark environment. The [wheel pin](baseline-requirements.txt) identifies the released implementation. The [baseline test runner](check_baseline.py) retrieves the original tests and helpers from commit `20bbdb2` in local Git history, extracts them to a temporary directory, runs them against that wheel, then removes the temporary checkout. Fetch the v0.4.0 tag if your checkout is shallow. Neither the checkpoint nor the historical wheel is required for normal v0.5.0 use or CI.

Use the same [local Flash runtime](../../local/README.md) and [reader profile](../../local/qa-reader-profile.json) as the first study. The example uses PowerShell and the project's existing ROCm environment. Run the GPU steps sequentially. Start the reader only when its configured port is unused. Check the exit code of each command before continuing.

~~~powershell
uv sync --locked --all-extras
uv pip install --target .tools/unified-baseline --no-deps --require-hashes -r benchmarks/cross_domain/baseline-requirements.txt
uv pip install --target .tools/cross-tokenizer --no-deps "tiktoken==0.14.0"
.venv/Scripts/python.exe -m benchmarks.cross_domain.unified prepare

$prior = $env:PYTHONPATH
try {
    $env:PYTHONPATH = "$(Resolve-Path .tools/unified-baseline);$(Resolve-Path .tools/cross-tokenizer)"
    .venv/Scripts/python.exe -m benchmarks.cross_domain.check_baseline
    .tools/pplx-v13-compiled/Scripts/python.exe -m benchmarks.cross_domain.unified baseline
    $env:PYTHONPATH = "$(Resolve-Path src);$(Resolve-Path .tools/cross-tokenizer)"
    .tools/pplx-v13-compiled/Scripts/python.exe -m benchmarks.cross_domain.unified candidate
} finally {
    $env:PYTHONPATH = $prior
}
powershell.exe -NoProfile -File scripts/local-server.ps1 -Action Start
if ($LASTEXITCODE -ne 0) { throw "Reader startup failed" }
try {
    .venv/Scripts/python.exe -m benchmarks.cross_domain.unified reader
} finally {
    powershell.exe -NoProfile -File scripts/local-server.ps1 -Action Stop
}
.venv/Scripts/python.exe -m benchmarks.cross_domain.unified report
~~~

The run writes to `benchmark-results/unified-v050`. The report produces `summary.json` (or `--output PATH`) and a standalone `Compare.html`. The dashboard contains only the aggregate. Resume only an unchanged run. Use a fresh results directory when changing algorithms, checkpoints or prompts. `--retry-deadlines` is for documented interruptions. Identical request reuse requires a matching case fingerprint, model name and SHA-256 of the entire serialized request. Every arm still reports the full number of calls and input tokens it would use independently. Scores, raw inputs, per-input extracts and answers stay in the ignored directory.

In the JSON, `vs_unified` contains differences in percentage points for each named arm minus Unified. `vs_two_stage` uses the same convention against the previous default. Each bootstrap resamples paired inputs within domains. `common_fit` uses the exact same subset for all seven main goal-directed configurations.

## Revised v0.6.0 holdout

[Results](../HOLDOUT.md) · [Frozen source manifest](holdout.json) · [Selection](holdout.py)

This comparison uses 160 new inputs per workload, including 480 questions for the downstream reader. It tests the released v0.5.0 and the frozen revised v0.6.0 engine with and without a goal. Both receive the same original input under four budgets. The target is unset or 75%, 50% or 25% of the original `o200k_base` count rounded down to at least one token. The same scoring, source mapping, reader, call accounting and paired resampling rules apply as in the transfer study below. The holdout excludes experimental controls.

The ordered case fingerprints have SHA-256 `66fcc2649c53b61cb9a3edf71e8857720961a48b4537b887fc5609f89ee65ee9`. The selection excludes case and whitespace normalized inputs, task IDs and QA IDs from all 2,464 inputs in the earlier cross-domain studies. It also excludes repeated normalized QA questions and financial report pages. The loader verifies all four manifests. Some inputs come from previously downloaded pages that had unused rows.

- Multi-hop QA uses HotpotQA validation rows starting at 4300. The multilingual sample includes 80 German and 80 Spanish XQuAD questions. A translated question cannot reuse an ID from English SQuAD or another selected translation.
- QMSum supplies one contiguous labeled interval per task from the test, validation and training splits. The loader excludes repeated turns of at least 30 characters including the speaker prefix, comparing normalized case and whitespace. Short turns and meeting identities can recur. The interval limit increases from 2,400 to 6,000 characters, with up to 2,500 characters of adjacent discussion. The sample contains 89 meetings, including 69 represented by different excerpts in earlier studies.
- The maximum TechQA document length increases from 5,200 to 7,000 characters. FinQA uses training report pages. Invalid negative or out-of-range evidence indices disqualify an example.
- Logs consist of 80 Hadoop and 80 ZooKeeper windows, each with 15 consecutive records. The remaining workloads keep their earlier labeling rules.

Use the Flash and reader prerequisites below. Build the revised wheel from the frozen source, point `PYTHONPATH` at each wheel in turn and run the following in a fresh checkout. The runner resumes completed cases in `benchmark-results/unified-v060-holdout`. Keep that directory separate from the earlier transfer study. If the code or models change, use a fresh results directory.

~~~powershell
uv build --wheel --out-dir .tools/holdout
$prior = $env:PYTHONPATH
try {
    $wheel = Resolve-Path benchmark-results/unified-v050/dist/lessiswise-0.5.0-py3-none-any.whl
    $env:PYTHONPATH = "$wheel;$(Resolve-Path .tools/cross-tokenizer)"
    .tools/pplx-v13-compiled/Scripts/python.exe -m benchmarks.cross_domain.transfer_run baseline --holdout
    if ($LASTEXITCODE -ne 0) { throw "Baseline interrupted" }
    $wheel = Resolve-Path .tools/holdout/lessiswise-0.6.0-py3-none-any.whl
    $env:PYTHONPATH = "$wheel;$(Resolve-Path .tools/cross-tokenizer)"
    .tools/pplx-v13-compiled/Scripts/python.exe -m benchmarks.cross_domain.transfer_run candidate --holdout
    if ($LASTEXITCODE -ne 0) { throw "Candidate interrupted" }
} finally {
    $env:PYTHONPATH = $prior
}
$status = powershell.exe -NoProfile -File scripts/local-server.ps1 -Action Status
if ($LASTEXITCODE -ne 0) { throw "Reader status check failed" }
powershell.exe -NoProfile -File scripts/local-server.ps1 -Action Start
if ($LASTEXITCODE -ne 0) { throw "Reader startup failed" }
try {
    .venv/Scripts/python.exe -m benchmarks.cross_domain.transfer_report reader --holdout
    if ($LASTEXITCODE -ne 0) { throw "Reader interrupted" }
} finally {
    if ("$status" -match "is not running") { powershell.exe -NoProfile -File scripts/local-server.ps1 -Action Stop }
}
.venv/Scripts/python.exe -m benchmarks.cross_domain.transfer_report report --holdout --out benchmarks/results/unified-v0.6.0-holdout.json
~~~

## Unified v0.6.0

[Results](../TRANSFER.md) · [Frozen source manifest](transfer.json) · [Selection](transfer.py) · [Individual controls](transfer_controls.py)

The [revision check](../TRANSFER.md#revised-planner) used the same sample and the updated planner. The original aggregate JSON and diagnostics describe the earlier joint selection experiment. The commands below run the planner in the current checkout. Start in a separate worktree with an empty results directory when changing the planner, since both builds identify as 0.6.0 and the runner resumes existing cases.

The sample has 128 inputs per workload. The adapters reject text repeated after case and whitespace normalization and task IDs from the 352-input and 704-input studies. QA IDs are disjoint across the three QA workloads. Each financial report contributes at most one question. The SHA-256 of the ordered case fingerprints is `5560d8bf0429d089ed75970938f66243e56593a863b00c0351574ba3c76fd111`.

The sample uses more rows from the sources above. New log windows use 15 consecutive records from the [Spark sample](https://github.com/logpai/loghub/tree/dd61d0952749ee7963bde24220d1be5ede023033/Spark) because too few HDFS records were left. QMSum supplies 128 distinct queries from 72 meetings. No meeting turn of at least 30 characters repeats after normalization. Short turns and meeting identities can recur. The query sample includes 33 additional excerpts from 19 meetings also used in v0.5.0. Several families share source collections with earlier studies. The case-level bootstrap treats distinct queries as independent, so the intervals are approximate.

Each version gets the original text, natural source IDs and task, or just text for cleanup. The cap is absent or 75%, 50% or 25% of the original `o200k_base` count, rounded down with a one-token minimum. No labels are sent to Flash. The extra controls are goal-directed and run only in the benchmark process. Each starts from v0.5.0.

| Control | Intervention |
|---|---|
| Early exit | Skip optional refinement on an already fitting selection. |
| Context recovery | Restore adjacent local context during selection and merging. Keep the historical budget ranker. Only the complete engine enforces hard links during fitting. |
| Budget planner | On overflow, fit whole blocks, choose competing blocks to rescore and fit the result. Retain the old antecedent and fitting-input behavior. This control used joint selection in the original study. |
| Clause cuts | Only for a nonempty rescue that exceeded its target, check contiguous punctuation boundaries locally. |

Use the Flash and reader prerequisites above, a checkout with the v0.5.0 tag, the release wheel and the same v0.6.0 code for both preparation and candidate execution. The original source caches are verified or downloaded automatically. The local wheel used here is `lessiswise-0.5.0-py3-none-any.whl`, SHA-256 `a9cc952ae123633264e45dc27aec040c908fa917c681e187074bd188205cdead`. All 29 Python modules match the tag. A local checkout of the tagged planner is required for the controls, and its content hash is verified separately.

~~~powershell
uv sync --locked --all-extras
uv pip install --target .tools/cross-tokenizer --no-deps "tiktoken==0.14.0"
.venv/Scripts/python.exe -c "from benchmarks.cross_domain.transfer import suite; print(len(suite()))"
$prior = $env:PYTHONPATH
try {
    $wheel = Resolve-Path benchmark-results/unified-v050/dist/lessiswise-0.5.0-py3-none-any.whl
    $env:PYTHONPATH = "$wheel;$(Resolve-Path .tools/cross-tokenizer)"
    .tools/pplx-v13-compiled/Scripts/python.exe -m benchmarks.cross_domain.transfer_run baseline
    if ($LASTEXITCODE -ne 0) { throw "Baseline interrupted" }
    $env:PYTHONPATH = "$(Resolve-Path src);$(Resolve-Path .tools/cross-tokenizer)"
    .tools/pplx-v13-compiled/Scripts/python.exe -m benchmarks.cross_domain.transfer_run candidate
    if ($LASTEXITCODE -ne 0) { throw "Candidate interrupted" }
} finally {
    $env:PYTHONPATH = $prior
}
powershell.exe -NoProfile -File scripts/local-server.ps1 -Action Start
if ($LASTEXITCODE -ne 0) { throw "Reader startup failed" }
try {
    .venv/Scripts/python.exe -m benchmarks.cross_domain.transfer_report reader
    if ($LASTEXITCODE -ne 0) { throw "Reader interrupted" }
} finally {
    powershell.exe -NoProfile -File scripts/local-server.ps1 -Action Stop
}
.venv/Scripts/python.exe -m benchmarks.cross_domain.transfer_report report --out benchmark-results/unified-v060/revised.json
.venv/Scripts/python.exe -m benchmarks.cross_domain.transfer_diagnostics
~~~

The runner saves a case only after all of its checks succeed. Rerunning the same command resumes after completed cases. Use an empty results directory when changing algorithms, prompts or models. All raw texts, request scores and predictions stay in the ignored `benchmark-results/unified-v060` directory. Only aggregate values go into the JSON and standalone `Comparison.html`. The `pruning` step can produce an interim report without reader outputs.

The baseline replay must reproduce each goal-directed extract, source spans, status, token counts, provider input tokens and call count before any individual results are accepted. Flash responses are reused only on an identical case, model and complete serialized request. The reader reuses identical question/context pairs with the pinned model. Provider durations are sums of recorded request times, so they are diagnostic. `candidate_minus_baseline` reports paired differences, with 2,000 within-domain bootstrap resamples for recall, density, tokens cut, complete rate and QA F1. `common_fit` excludes every input where either full engine exceeded the cap.

The optional [final-selection diagnostic](transfer_diagnostics.py) uses cached requests only. It reproduces all 4,224 capped goal-directed v0.6.0 outputs before comparing alternatives at the last budget decision. `rank` uses the older score order on the same candidate groups, `separate` allows linked units to compete independently, and `whole` disables the last clause cut. The diagnostic keeps the original scores and refinement requests fixed. Its results in `diagnostic.json` are exploratory and do not include answer F1.
