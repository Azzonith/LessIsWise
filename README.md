# LessIsWise

LessIsWise is a traceable, extractive text pruner for LLM pipelines (RAG, agents, support/ops automation) powered by Decider models (local Perplexity Flash v1.3, Perplexity Cloud Decisions `pplx-decider-flash-latest`, or OpenAI `gpt-6-luna`). It removes dispensable passages while preserving the exact verbatim wording of everything it keeps, backed by a Unicode `source_map` and continuous per-span probabilities.

## Pruning options

1. **Goal-conditioned extractive pruning (`PruningPolicy.for_goal()`)** — pass any natural-language `goal="..."` (or a built-in preset from `GOALS`) and the Decider scores spans in binary `keep`/`drop` passes. Defaults to **`granularity="two_stage"`** (single sentence pass on short docs; global 16K-char paragraph filter → conservative `0.98`-floor sentence refinement on long multi-paragraph docs — **97.6% answer recall**, **92.6% supporting-fact recall**, **90.0% character reduction** on HotpotQA with local Flash v1.3), or select **`granularity="paragraph"`** for maximum RAG speed/coherence (**97.6% answer recall**, **95.9% supporting-fact recall**, **83.5% character reduction**, **1.23× tokens** on local Flash v1.3), or **`granularity="sentence"`**.
2. **Probability-ranked budget fitting (`max_output_tokens`)** removes low-scoring spans first, then tries to restore shorter spans that fit. Caller protections and verification vetoes take precedence over the budget. Inspect `budget_pruning` for the actual result.
3. **Default verbatim cleanup (`PruningPolicy.cleanup()`)** — removes routine greetings, disclaimers, boilerplate, and unrelated asides when no specific task goal is provided.
4. **[Adaptive multi-hop RAG](#adaptive-multi-hop-rag)** keeps evidence from distinct retrieved sources and only runs sentence refinement when the selected paragraphs exceed the reader budget. On [100 fresh HotpotQA questions](https://github.com/Azzonith/LessIsWise/blob/main/benchmarks/ADAPTIVE_RAG.md) at 384 document tokens, it kept complete supporting evidence on 96 questions versus 83 with v0.1.1 two-stage. It used 42% fewer Flash calls and 30% more reader prompt tokens. Exact answers fell from 62 to 61.

### End-to-End Benchmark: HotpotQA Multi-Hop RAG (50 Queries, Qwen3.5-4B Reader)

| Variant | Reader Tokens | Token Cut | Downstream EM | Downstream F1 | Estimated Total Latency | Pruner Cost (50 q) |
|---|---:|---:|---:|---:|---:|---:|
| **Unpruned** | 80,231 | — | 66.0% | 74.27% | 583 ms | \$0.00 |
| **LessIsWise `paragraph`** *(Perplexity Cloud Flash)* | **18,506** | **-76.9%** | **66.0%** | **76.34% (+2.1)** | **456 ms (-22%)** | **\$0.00097** |
| **LessIsWise `two_stage`** *(Perplexity Cloud Flash)* | **13,628** | **-83.0%** | 62.0% | **75.00% (+0.7)** | **568 ms (-3%)** | **\$0.00131** |
| **LLMLingua-2** (`rate=0.25`, CPU) | 25,630 | -68.1% | 26.0% | 38.34% (-35.9) | 1,899 ms | local CPU |

Latency estimates add the separate pruner and reader medians. See the full methodology and local Flash numbers in [benchmarks/HOTPOTQA_QA_BENCHMARK.md](https://github.com/Azzonith/LessIsWise/blob/main/benchmarks/HOTPOTQA_QA_BENCHMARK.md).

[See the browser demo in action](#passages-on-a-support-email).

## Integrate it into a Python pipeline

Install with the lightweight Perplexity Cloud extra (`pip install "lessiswise[perplexity,tokens]"`), full remote providers (`pip install "lessiswise[remote,tokens]"`), or from a checkout (`python -m pip install ".[perplexity,tokens]"`). Set `PERPLEXITY_API_KEY` for Perplexity Cloud Decisions (`pplx-decider-flash-latest`), `OPENAI_API_KEY` for OpenAI, or load local Flash v1.3 on GPU.

Drop-in runnable scripts live in [`examples/`](https://github.com/Azzonith/LessIsWise/tree/main/examples):
- [examples/rag_perplexity_cloud.py](https://github.com/Azzonith/LessIsWise/blob/main/examples/rag_perplexity_cloud.py) — async multi-document RAG pruning + budget fitting + cost accounting
- [examples/support_ticket_pipeline.py](https://github.com/Azzonith/LessIsWise/blob/main/examples/support_ticket_pipeline.py) — noisy support email cleanup with `GOALS["support_ticket"]` and `protected_ranges`
- [examples/langchain_compressor.py](https://github.com/Azzonith/LessIsWise/blob/main/examples/langchain_compressor.py) — copy-pasteable LangChain `BaseDocumentCompressor` and LlamaIndex `NodePostprocessor` adapters

~~~python
from decimal import Decimal
from lessiswise import GOALS, Pruner, PruningPolicy, TargetProfile, TiktokenCounter
from lessiswise.providers import (
    OpenAIDecisionsProvider,
    OpenAIPassageProvider,
    PerplexityDecisionsProvider,
)

# 1. Goal-focused extractive pruning + budget fitting (Perplexity Cloud Flash — or OpenAI / local Flash)
target = TargetProfile(TiktokenCounter("o200k_base"), Decimal("2.50"))
with Pruner(
    PerplexityDecisionsProvider.from_env(),  # defaults to pplx-decider-flash-latest
    policy=PruningPolicy.for_goal(),  # defaults to granularity="two_stage"
    target=target,
) as pruner:
    result = pruner.prune(
        long_rag_context,
        goal=GOALS["support_ticket"],  # or any custom goal string
        max_output_tokens=1500,
    )
    downstream_input = result.text
    coverage = result.provenance["coverage"]
    budget = result.provenance["budget_pruning"]

# 2. High-recall RAG chunk filtering (paragraph granularity: 16K window, ~1.2x tokens)
with Pruner(
    OpenAIDecisionsProvider.from_env(model="gpt-6-luna"),
    policy=PruningPolicy.for_goal(granularity="paragraph"),
) as pruner:
    result = pruner.prune(retrieved_articles, goal="Keep only facts needed to answer: ...")

# 3. Default no-goal cleanup (one-pass OpenAI Responses, or inline-marked Decider on Flash)
with Pruner(
    OpenAIPassageProvider.from_env(model="gpt-6-luna"),
    policy=PruningPolicy.cleanup(remove_boilerplate=True),
) as pruner:
    result = pruner.prune("Hello! The VPN connection drops after five minutes.")
    downstream_input = result.text
~~~

Reuse the pruner across inputs. With a Decider backend (`FlashV13IsolatedProvider`, `PerplexityDecisionsProvider`, or `OpenAIDecisionsProvider`), `PruningPolicy.cleanup()` uses the **inline-marked (`<sN>`) shared-rubric protocol** (`0.55` default cutoff) and automatically splits long inputs into paragraph-aligned windows (splitting oversized single-paragraph walls of text along sentence boundaries) with read-only overlap context (sequential small packs on Flash; bounded concurrent dispatch in `AsyncPruner` for remote providers). For extra clause-level checks and final review rollback on short `preserve_facts` inputs, pass `thorough=True`. Inspect `result.status`, `result.reason`, and `result.provenance["coverage"]` to distinguish completed, skipped, partially assessed, or fallback runs. [Python API](#python-api).

## Adaptive multi-hop RAG

Use `granularity="adaptive"` when the question may need evidence from several documents. All three RAG modes require a goal and accept an optional `max_output_tokens`. The default for `for_goal()` remains `two_stage`.

| Mode | With no output token target |
|---|---|
| `two_stage` | Score sentences directly on short inputs. On longer multi-paragraph inputs, filter paragraphs before scoring sentences. |
| `adaptive` | Keep selected paragraphs whole, including any restored by the two-source minimum. |
| `selective` | Also check long or less certain paragraphs for sentence cuts. |
| `evidence` | Follow links between sources, verify risky cuts and recover missing article introductions. |

Omit the target on both the policy and the call to skip budget fitting. A call without an override inherits any target on the policy. Provider context, request, cost and time limits still apply. See the [1,000-question comparison without output limits](https://github.com/Azzonith/LessIsWise/blob/v0.3.0/benchmarks/UNLIMITED_RAG.md).

~~~python
from lessiswise import Pruner, PruningPolicy, TargetProfile, TiktokenCounter, prepare_rag_context
from lessiswise.providers import PerplexityDecisionsProvider

text, source_ids = prepare_rag_context([
    ("catalog", "The Aster observatory was designed by Mei Tan."),
    ("catalog", "The observatory opened in 2004."),
    ("biography", "Mei Tan was born in Taipei."),
])
policy = PruningPolicy.for_goal(granularity="adaptive", min_sources=2)
with Pruner(PerplexityDecisionsProvider.from_env(), policy=policy) as pruner:
    result = pruner.prune(
        text,
        goal="Where was the designer of the Aster observatory born?",
        source_ids=source_ids,
    )
print(result.text)
print(result.provenance.get("coverage", {}).get("adaptive"))
~~~

1. `prepare_rag_context` joins `(source_id, text)` pairs with blank lines. It repeats each ID for every paragraph and fenced code block in the chunk. Reuse an ID across chunks from one document. All offsets refer to the joined text. Without IDs, each paragraph or fenced block counts as its own source.
2. The pruner scores paragraphs across all windows, including short inputs. It keeps ordinary survivors plus a representative of each of the top `min_sources` scored sources, ranked by the best chunk's keep probability. Earlier chunks win ties. The default is two. Use zero to disable the minimum or one to allow a single best source.
3. Adaptive returns the selected paragraphs if there is no target or they fit. On overflow, it scores their sentences using a deletion threshold of at least `0.98` and fits the final budget. The minimum applies before those steps. Inspect `coverage.adaptive` for `rescued_source_ids`, `lost_to_refinement`, `lost_to_budget`, and `retained_source_ids`. Only the caller and the audit receive the ID metadata. Use opaque IDs if you store reports.
4. To fit a reader budget, add `max_output_tokens=384` to the call and configure the reader's tokenizer for exact counts. Without a tokenizer, the decision uses an estimate and reports `exact_counter=false`. Only budgeted runs produce a `budget_pruning` report. Check it for any overrun due to protections or the safety floor.

For the CLI, use `--policy-profile model-v1 --mode task-focused --granularity adaptive --goal "..." --min-sources 2`. Add `--max-output-tokens 384` for a budget. Repeat `--source-id` once per paragraph or fenced block to group chunks. The browser demo treats each block as a distinct source. Leave **Target tokens** blank for unlimited pruning.

### Selective sentence refinement

Use `PruningPolicy.for_goal(granularity="selective", min_sources=2)` or pass `--granularity selective`. The two-source minimum and overflow handling stay the same. With no target or when the paragraphs already fit, selective mode checks long or less certain paragraphs for sentence cuts. It skips rescued and protected paragraphs and keeps at least one strongly relevant sentence in each paragraph it trims. Inspect `coverage.adaptive.refinement_trigger` and `target_paragraph_ids` to see why it ran.

On [500 additional HotpotQA questions](https://github.com/Azzonith/LessIsWise/blob/v0.2.1/benchmarks/SELECTIVE_RAG.md) at 384 document tokens, selective mode raised evidence precision from 35.70% to 45.54% versus adaptive mode. It used 12.8% fewer reader prompt tokens and made 46% more pruning calls. Complete supporting evidence fell from 472 to 457 questions. Answer F1 rose from 78.65 to 79.24, with just eight questions changing score.

### Evidence-aware pruning

Choose `granularity="evidence"` to check dependencies between sentences before pruning. This opt-in mode accepts the same goal, optional token target and source IDs as adaptive pruning. For title-based recovery, place the title on a separate first line of the source text. The model never receives source IDs as metadata.

Using the imports and retrieved text from the adaptive example above, enable evidence checks with the following policy.

~~~python
question = "Where was the designer of the Aster observatory born?"
provider = PerplexityDecisionsProvider.from_env()
target = TargetProfile(TiktokenCounter("o200k_base"))
policy = PruningPolicy.for_goal(granularity="evidence", min_sources=2, max_output_tokens=384)
with Pruner(provider, policy=policy, target=target) as pruner:
    result = pruner.prune(text, goal=question, source_ids=source_ids)
    audit = result.provenance.get("coverage", {}).get("adaptive", {})
    print(audit.get("low_risk_cuts"), audit.get("verified_sentences"), audit.get("evidence_vetoes"))
    print(audit.get("recovered_source_ids"))
    print(result.provenance["budget_pruning"]["budget_met"])
~~~

- **Follow evidence across articles.** Link query mentions, titles and sentences. Preserve headings, likely bridges, antecedents and the strongest fact on each side of a comparison. Redundant introductions and incidental mentions can be removed. Use descriptive headings for best results.
- **Preserve uncertain evidence.** Optional refinement considers paragraphs with at least two body sentences and leaves rescued paragraphs intact. When no body sentence reaches a 0.80 keep score, protect the opening, strongest sentence, links, significant query terms, numbers and conditions.
- **Check risky cuts.** High-confidence, low-risk optional cuts above 0.98 removal probability can skip the extra check. In a well-supported paragraph that fits, a disconnected aside above 0.90 can be considered only with verification. Stricter caller thresholds apply. Overflow and thorough mode still require checks on every proposed sentence cut. A direct, bridge or dependency veto blocks a cut. If a required check cannot run, the candidate stays.
- **Recover missing sources.** As in v0.3.0, use the paragraph scores and title links to restore up to two omitted titles with their opening sentences. Recovery needs no additional model request. Each restoration must fit any supplied target and never evicts selected text.

For the CLI, pass `--granularity evidence` with the same task-focused flags as adaptive mode. In the demo, choose **Evidence RAG**. Check `budget_met` before sending the text to a reader with a strict limit. Protected evidence can exceed the requested cap. See the [v0.4.0 comparison](https://github.com/Azzonith/LessIsWise/blob/v0.4.0/benchmarks/EVIDENCE_V04.md) for quality, calls and token usage at four budgets. The link and dependency rules use lexical matches and English cues, so they can miss paraphrases or ambiguous references.

## Integrate over HTTP

The FastAPI service wraps the same pruning library for callers in other languages or on other machines. Each process runs one configured backend.

~~~sh
uv sync --locked --extra api
uv run liw serve --backend perplexity   # uses PERPLEXITY_API_KEY (pplx-decider-flash-latest)
# or: uv run liw serve --backend openai
~~~

Set `PERPLEXITY_API_KEY` (for `--backend perplexity`) or `OPENAI_API_KEY` (for `--backend openai`) in the server's environment before starting a remote backend. Remote providers receive the full input when the service performs inference. To serve Flash v1.3 from a GPU worker, install the checkpoint and runtime in that worker's environment. [Flash service setup](https://github.com/Azzonith/LessIsWise/blob/main/local/README.md#flash-http-service).

~~~sh
curl http://127.0.0.1:8000/v1/prune \
  -H 'Content-Type: application/json' \
  -d '{"text":"Hello! The VPN connection drops after five minutes."}'
~~~

- `POST /v1/prune` requires `text`. Optional fields are `mode` (`passages` by default), `goal` (enables `task_focused` extractive pruning for that goal), `granularity` (`two_stage` by default when `goal` is set, `sentence`, `paragraph`, `adaptive`, `selective`, or `evidence`), `max_output_tokens` (probability-ranked budget fitting), `min_keep_probability` (default `1.0`, lower to `0.95` to protect more high-confidence spans during fitting), `thorough` (default `false`), `remove_boilerplate` (defaults to true), `remove_contact_details` (defaults to false), and `protected_ranges` (an array of `{"start": 0, "end": 5}` objects). Offsets are half-open Unicode code point indices. Text is limited to 100,000 characters and the JSON body to 1 MB.
- For `granularity="adaptive"`, `granularity="selective"` or `granularity="evidence"`, include `goal`. Omit `max_output_tokens` or send `null` for no limit, or supply a positive integer. Optionally send `min_sources` and a `source_ids` array in block order. The response includes source selection details in `coverage.adaptive` when scoring succeeds.
- Regular no-goal OpenAI Passages uses one Responses request. Supplying `"goal"`, `"max_output_tokens"`, `"thorough": true`, or a paragraph or two-stage granularity routes to OpenAI Decisions with continuous span probabilities and concurrent windowing. Flash uses the inline-marked Decider protocol by default (and supports `goal`, `max_output_tokens`, and automatic windowing locally).
- The result includes `text`, `status`, `reason`, `source_map`, `stats`, `warnings`, optional `coverage` and `budget_pruning` metadata, and the selected backend and model. HTTP 200 includes `pruned`, `unchanged`, `skipped`, or `fallback`. For `skipped` or `fallback`, the result carries the original text and a reason. Request validation errors return HTTP 422.
- Set `"include_decisions": true` to include a `decisions` array with each unit's source range, keep/remove decision, reason, and named model probabilities when available. This uses the decisions from the same pruning run. OpenAI passage selection provides keep/remove decisions with empty probability maps.
- `GET /healthz` reports the loaded backend. OpenAI readiness checks configuration at startup. Upstream access is exercised on a prune request. The schema and interactive reference are served at `/openapi.json` and `/docs`.
- `--max-in-flight` bounds active and queued requests. The defaults are eight concurrent OpenAI requests or four Flash requests total, with one active Flash cleanup at a time. When the service is full, it returns HTTP 503 with `Retry-After`.

For exact output counts, install `lessiswise[api,tokens]` and run `liw serve --backend perplexity --encoding o200k_base` with the encoding matching your reader. The same option works with `liw web`. Alternatively, set `LESSISWISE_ENCODING` before starting the service or Flash demo. Python applications can pass `target=TargetProfile(TiktokenCounter("o200k_base"))` to `create_app` or a pruner without specifying a token price. The CLI accepts `--encoding` on its own.

The server binds to `127.0.0.1:8000` by default. For cross-machine calls, direct clients to a TLS-enabled ingress. You can set `LESSISWISE_API_TOKEN` to require `Authorization: Bearer <token>` on pruning requests. That token is separate from the server's OpenAI key.

## Monitor with Prometheus

Start the API with `--metrics` to expose `GET /metrics`. For example, with `OPENAI_API_KEY` set and the `api` extra installed, run `uv run liw serve --backend openai --metrics`. On the same machine, add this job to your Prometheus configuration.

~~~yaml
scrape_configs:
  - job_name: lessiswise
    metrics_path: /metrics
    static_configs:
      - targets: ["127.0.0.1:8000"]
~~~

For remote scraping, use a private TLS route and set `LESSISWISE_METRICS_TOKEN`. When that setting is empty, the service uses `LESSISWISE_API_TOKEN` for scrapes. A non-loopback bind with `--metrics` requires one of these tokens. Supply the matching bearer token in the scrape job with `authorization.credentials_file`. [Prometheus scrape configuration](https://prometheus.io/docs/prometheus/latest/configuration/configuration/#scrape_config).

| Metric | What it measures |
| --- | --- |
| `lessiswise_prune_requests_total` | Validated API requests by backend, mode, and outcome. Alert on `fallback` separately from HTTP errors. |
| `lessiswise_prune_http_requests_total`, `lessiswise_prune_duration_seconds` | HTTP status and time from request handling to response readiness, including work queued for Flash. |
| `lessiswise_active_requests`, `lessiswise_queued_requests` | Work currently running or waiting for the worker. |
| `lessiswise_queue_wait_seconds`, `lessiswise_processing_duration_seconds` | Flash queue wait and worker processing time for each backend. |
| `lessiswise_provider_attempts_total`, `lessiswise_provider_tokens_total` | Attempts and reported input/output tokens from pruning results, including fallback results that carry usage. |

Metrics are process-local. Labels contain only backend, mode, outcome, status, or token direction. The scrape endpoint exports aggregate counts and durations.

## Run the browser demo

The demo shows what was removed and the scores behind each decision. FastAPI serves the browser and the experiment endpoints on localhost. To run it from this checkout with uv, sync the environment first. [Linux setup](https://github.com/Azzonith/LessIsWise/blob/main/local/README.md#linux) · [uv documentation](https://docs.astral.sh/uv/).

~~~sh
uv sync --locked --extra api
~~~

### OpenAI

Set `OPENAI_API_KEY` in the environment of the shell that launches LessIsWise, then start the server.

~~~sh
uv run liw web
~~~

Open [http://127.0.0.1:8088](http://127.0.0.1:8088). The server uses `gpt-6-luna` with Responses for regular passage selection and Decisions for task goals, token budgets, thorough checks, and custom passage thresholds. OpenAI receives the full input when a request runs, and API charges can apply. The key stays in the server process. The status indicator checks local configuration. [OpenAI Responses](https://developers.openai.com/api/docs/guides/structured-outputs) · [OpenAI Decisions](https://developers.openai.com/api/docs/guides/decisions)

### Local Perplexity Flash v1.3

Install the checkpoint and choose the GPU setup for your platform. The browser demo opens on port 8088 with **Perplexity Flash v1.3 · BF16 isolated** selected. It also serves `POST /v1/prune` through the same GPU worker. The model picker also offers **Perplexity · pplx-decider-flash-latest** (`PERPLEXITY_API_KEY`) and **OpenAI · gpt-6-luna** (`OPENAI_API_KEY`). [NVIDIA CUDA on Linux and Windows](https://github.com/Azzonith/LessIsWise/blob/main/local/README.md#flash-with-nvidia-cuda) · [AMD ROCm on Linux](https://github.com/Azzonith/LessIsWise/blob/main/local/README.md#flash-on-linux-with-amd-rocm) · [AMD ROCm on Windows](https://github.com/Azzonith/LessIsWise/blob/main/local/README.md#web-ui).

### Review the result

Start by typing a **Task goal** (or clicking a 1-click preset such as **Support ticket · no contact info** or **Technical details & code**), choose **Granularity** (`Two-stage (default)`, `Adaptive RAG`, `Selective RAG`, `Evidence RAG`, `Paragraphs (RAG · 16K)`, or `Sentences`), and optionally set **Target tokens**. The **Safety floor** defaults to `100%`. The demo labels estimates when no tokenizer is configured. Legacy boilerplate/contact checkboxes and threshold sliders live under **Thresholds & legacy cleanup options**. The **Changes** view crosses out removed text; clear **Show removals** to read or copy the cleaned output. Review high-stakes output before reusing it.

### Passages on a support email

On a fictional backup-support email using the **Support ticket · no contact info** preset and `Two-stage (default)` granularity, local Flash v1.3 cut **2,650 characters to 1,141 (56.9% fewer) in 0.29s** (2,026 model input tokens in 1 request), removing 23 of 41 passages including greetings, small talk, office anecdotes, personal contact details, and the confidentiality footer while retaining every technical server detail verbatim.

![LessIsWise Web UI showing the goal studio, KPI savings cards, and side-by-side support email with crossed-out removals and a 56.9% character reduction in 0.29s](https://raw.githubusercontent.com/Azzonith/LessIsWise/main/docs/screenshots/passages-cleanup.jpg)

**Inspect model decisions** shows per-span **Kept** / **Removed** badges and continuous probability bars. In this example, the greetings scored **99.7–99.8% Drop**, the office move and coffee machine scored **96.1% Drop**, and the nightly Windows Server 2022 / VBR backup failure scored **99.8% Keep**.

![Decision inspector showing per-span Keep and Drop probability bars for the support email](https://raw.githubusercontent.com/Azzonith/LessIsWise/main/docs/screenshots/passage-scores.jpg)

## CLI and offline example

The `liw` command is useful for file and stdin workflows and offline fixture replay. The Python package is `lessiswise`.

~~~powershell
uv run liw prune examples/message.txt --provider fixture --fixture examples/message_fixture.json
~~~

The fixture example produces:

~~~text
My name is George and I have my application broken, please help
~~~

Fixture scores are manually authored decisions bound to the exact input hash. They exercise the pipeline without credentials or inference and do not demonstrate model accuracy. Unspecified fixture scores retain a candidate.

The local environment is also usable directly on Windows:

~~~powershell
.\.venv\Scripts\python.exe -m lessiswise prune examples/message.txt --provider fixture --fixture examples/message_fixture.json
~~~

Save cleaned text and an audit report with:

~~~powershell
uv run liw prune examples/message.txt --provider fixture --fixture examples/message_fixture.json --output cleaned.txt --report report.json
~~~

Reports omit source text and removed snippets. Existing destinations require `--overwrite`. The CLI refuses to overwrite its source input.

## Local Flash from Python

Install the native checkpoint and GPU runtime, then load Flash once in the inference process. The HTTP service provides its own bounded worker if another process owns the pipeline. [Flash setup](https://github.com/Azzonith/LessIsWise/blob/main/local/README.md#flash-http-service).

~~~python
from pathlib import Path

from lessiswise import Pruner, PruningPolicy
from lessiswise.providers.flash import FlashV13Isolated, FlashV13IsolatedProvider

runtime = FlashV13Isolated.from_checkpoint(
    Path(".tools/model-reference/pplx-flash-v1.3"), device="cuda:1"
)
try:
    with Pruner(
        FlashV13IsolatedProvider.for_cleanup(runtime),
        policy=PruningPolicy.cleanup(remove_boilerplate=True),
    ) as pruner:
        result = pruner.prune("Hello! My application crashes.")
finally:
    runtime.close()
~~~

## Python API

~~~python
from lessiswise import Pruner
from lessiswise.providers import FixtureProvider

with open("examples/message.txt", encoding="utf-8", newline="") as source:
    text = source.read()

with Pruner(FixtureProvider.from_file("examples/message_fixture.json")) as pruner:
    result = pruner.prune(text)

print(result.text)
print(result.status)
print(result.stats.character_reduction)
report = result.to_dict(include_text=False)
~~~

`PruningPolicy.cleanup()` removes routine boilerplate by default. Pass `remove_boilerplate=False` to disable it. Passing `thorough=True` with `paragraph` or `two_stage` selects inline verification, including checks before whole-paragraph removal. Without a goal or token budget, thorough sentence cleanup uses the guarded strategy.

Use `AsyncPruner` with `async with` and `await pruner.prune(...)` for asynchronous applications. Caller-injected HTTPX clients remain caller-owned. Sync calls do not start an asyncio event loop.

The general policy supports two modes:

- `PruningPolicy.preserve_facts()` is the default: only confidently classified filler can be removed.
- `PruningPolicy.task_focused()` also permits removal of complete irrelevant passages and requires `goal=...`.

Providing a goal alone does not change the mode. Both policies retain uncertain passages. Their initial thresholds (`0.98` for deletion evidence and `0.02` for information/relevance absence) are **uncalibrated**, configurable experiment settings.

Pass `protected_ranges=(SourceRange(start, end), ...)` to preserve content unconditionally. Offsets use half-open Python string indices, measured in Unicode code points.

## Perplexity & OpenAI Decisions from the CLI

Set `PERPLEXITY_API_KEY` (for `--provider perplexity`, default `pplx-decider-flash-latest`) or `OPENAI_API_KEY` (for `--provider openai`, `gpt-6-luna`) before pruning. Both providers support `--granularity two-stage|sentence|paragraph|adaptive|selective|evidence`, `--max-output-tokens`, and `--endpoint URL` for compatible gateways.

~~~text
liw prune input.txt --provider perplexity --policy-profile model-v1 --mode task-focused --goal "Diagnose the application failure"
liw prune input.txt --provider openai --policy-profile model-v1 --mode task-focused --goal "Diagnose the application failure"
~~~

Provider or response failures return the original text with `status="fallback"`. Use `on_provider_error="raise"` in the policy or CLI `--strict` to raise instead. Cancellation propagates.

Synchronous `Pruner` runs windows and batches sequentially (and Flash always runs small windows sequentially to stay inside GPU VRAM). `AsyncPruner` runs independent windows concurrently up to the provider's `max_concurrency` (`8` on OpenAI Decisions) while enforcing an overall deadline; synchronous HTTP uses finite I/O timeouts and checks elapsed budgets between requests and response chunks. A blocking sync read can overrun the overall budget.

## Counts and costs

Without a target tokenizer, token counts in `stats` stay unavailable. Budget fitting then estimates one token per four UTF-8 bytes, rounded up. This can undercount identifiers and other dense text. With `max_output_tokens`, inspect `result.provenance["budget_pruning"]` in Python or `budget_pruning` in the API response. The `budget_status` field reports `met` or `exceeded` for exact counters and `estimated_fit` or `estimated_over` otherwise. Check both `exact_counter` and `budget_met` before relying on a fit. The target covers only the returned text.

Budget fitting tries up to 64 restorations in descending keep-score order and recounts the rendered text for each trial. Only passages removed for budget reasons may return. Protected or unassessed content, verified retention and the keep-probability floor can leave the result above the target.

If the remaining request, time or estimated cost allowance cannot cover a deferred stage, `coverage.complete` is false. Check `coverage.refinement_skip_reason` or `coverage.verification_skip_reason` and the warnings. The engine retains the paragraph result when refinement cannot start and retains passages whose removal could not be verified.

The `tokens` extra provides `TiktokenCounter`. For example, `TargetProfile(TiktokenCounter("o200k_base"), Decimal("2.00"))` measures that explicit encoding and estimates savings at a caller-chosen price. Select an encoding matching your target model; this example does not assert a model-to-encoding mapping.

Provider prices are opt-in `PriceSchedule` configuration. No price is silently assumed. All pruning batches/retries contribute to accounting; ambiguous failures mark cost incomplete. Cache-read/write counts are subsets of total input, not extra tokens.

`ExecutionLimits` controls attempts, timeout/deadline, response size, and estimated spend. Planning uses a labeled UTF-8 size heuristic for provider tokens, not an exact tokenizer or guaranteed billing bound. `plan` needs no credentials; `--include-state` explicitly includes source text in its JSON.

## Tests and benchmark scaffold

~~~powershell
uv run python -m pytest -q
uv run ruff check src tests benchmarks scripts examples
uv run ruff format --check src tests benchmarks scripts examples
uv run mypy src/lessiswise
uv run python -m build
uv run python -m benchmarks.run --output benchmark-smoke.json
~~~

Automated tests block live HTTP. They cover provenance properties, Unicode/CRLF, protected content, provider contracts, malformed answers, budgets/retries, cancellation, async parity, and CLI file handling.

For the running Flash web UI, the [Flash regression suite](https://github.com/Azzonith/LessIsWise/blob/main/docs/FLASH_REGRESSION.md) reports quality and compute per case, pairs each method with guarded passage scoring, and exports inputs for the downstream reader.

The scaffold includes eight synthetic fixture cases and reports selection metrics and required-span retention. The [OpenAI Decisions and Flash comparison](https://github.com/Azzonith/LessIsWise/blob/main/benchmarks/OPENAI_FLASH_COMPARISON.md) runs both backends on the same frozen cases. The [initial LLMLingua-2 comparison](https://github.com/Azzonith/LessIsWise/blob/main/benchmarks/COMPETITOR_COMPARISON.md) measures wording retention. The newer [passage quality and downstream QA benchmark](https://github.com/Azzonith/LessIsWise/blob/main/benchmarks/PASSAGE_QUALITY.md) compares unpruned input, LessIsWise v2/v3, and LLMLingua-2 with a separate fixed local generative reader, 60 questions, paired answer changes, and raw outputs. V3 refines the useful-information question and improves filler removal in the known regression corpus. These synthetic tests do not establish representative production accuracy or monetary savings.

GitLab CI runs the offline checks on Python 3.12 and attaches the wheel and source distribution to the job. GitHub Actions checks Python 3.12, 3.13, and 3.14 across Linux, Windows, and macOS.

## Current boundaries

The inline-marked Decider strategy supports `two_stage` (default for `for_goal()` and the Web UI), `adaptive`, `selective` and `evidence` for RAG with an optional output target, `paragraph` (16K-char windows for multi-doc RAG), and `sentence` (3.5K-char windows, automatically splitting oversized single-paragraph walls of text along sentence boundaries) with atomic fenced code blocks and explicit `result.provenance["coverage"]`. Legacy clause-level `guarded`, `block-first`, and `keep-veto` strategies remain available via explicit policy options. (For the archived note on experimental word-level pruning, see [docs/WORD_PRUNING.md](https://github.com/Azzonith/LessIsWise/blob/main/docs/WORD_PRUNING.md).)

When using Perplexity Cloud or OpenAI, the input text (including protected ranges) is sent to that provider. With local Flash v1.3, all inference stays on-machine. Distant cross-section dependencies beyond a single window can still be missed in windowed mode (use `two_stage` or `paragraph` to keep up to 16K-char multi-paragraph contexts in one global pass).

Retaining source wording does not guarantee that deleting other passages preserves meaning. See the [design notes](https://github.com/Azzonith/LessIsWise/blob/main/DESIGN.md) and [benchmark index](https://github.com/Azzonith/LessIsWise/blob/main/benchmarks/README.md).

## License

LessIsWise is available under the [Apache License 2.0](https://github.com/Azzonith/LessIsWise/blob/main/LICENSE). Downloaded model weights, runtimes and dependencies carry their own upstream licenses.


