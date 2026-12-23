# LessIsWise

LessIsWise shortens text by copying selected passages from the original. Every result includes a source map so you can check what survived and where it came from. Use it for documents, support threads, logs, retrieved passages or other text destined for a model.

**LessIsWise has one pruning engine, Unified.** Provide a goal to select relevant content. Leave it out to clean up routine boilerplate while keeping substantive information. A token target is optional in either case. The planner picks the scoring units automatically.

## Python API

Install from this checkout with Python 3.12 or later. Set `PERPLEXITY_API_KEY` for the following example. The [offline example](#cli-and-offline-example) needs no credentials.

~~~sh
python -m pip install ".[perplexity,tokens]"
~~~

~~~python
from lessiswise import Pruner, TargetProfile, TiktokenCounter
from lessiswise.providers import PerplexityDecisionsProvider

text = "Hello! The backup failed at 06:10. Please restart the agent."
with Pruner(
    PerplexityDecisionsProvider.from_env(),
    target=TargetProfile(TiktokenCounter("o200k_base")),
) as pruner:
    cleaned = pruner.prune(text)
    focused = pruner.prune(text, goal="Keep the failure and timestamp.", max_output_tokens=32)

print(focused.text, focused.status)
print(focused.provenance.get("budget_pruning"))
~~~

Reuse the same pruner for different goals. `AsyncPruner` provides the equivalent asynchronous API. Use `PruningPolicy(thorough=True)` to check proposed content removals, `remove_contact_details=True` to remove routine contact lines during cleanup, or `preserve_tone=True` to request that the scorer preserve tone. The built-in goal strings are available in `GOALS`. Inspect `result.status`, `result.reason`, `result.warnings` and `result.provenance.get("coverage")` before using the extract.

### Multiple sources

~~~python
from lessiswise import Pruner, prepare_rag_context
from lessiswise.providers import PerplexityDecisionsProvider

text, ids = prepare_rag_context([
    ("incident", "The primary server stopped responding.\n\nFailover started at 06:10."),
    ("runbook", "Verify replication before restoring writes."),
    ("calendar", "Lunch begins at noon."),
])
with Pruner(PerplexityDecisionsProvider.from_env()) as pruner:
    result = pruner.prune(text, goal="What must we check after failover?", source_ids=ids)
print(result.provenance.get("coverage", {}).get("selection"))
~~~

Group chunks with the same ID when they come from one document. Each paragraph or fenced block receives an ID. These labels stay out of scoring prompts. The default source minimum is two for multiple identified sources and one for a single document. Setting `PruningPolicy(min_sources=2)` without IDs explicitly treats blocks as separate sources. A minimum of zero disables rescue. This minimum applies before further cuts. Inspect `retained_source_ids`, `lost_to_refinement` and `lost_to_budget` for the final outcome.

### What Unified does

- A single prose block with a goal goes straight to sentence scoring. Across blocks, the engine ranks whole paragraphs, preserves source identity and restores representatives of highly ranked sources when necessary.
- With a goal, a confident selection can restore nearby context from the same source. Explicit pairs such as an action and its result stay together. Headings, questions and references are weaker clues, so the planner can separate them under budget pressure.
- Uncapped and already fitting selections skip sentence refinement. On overflow, Unified ranks whole passages by relevance. It may score sentences in competing blocks if a whole-block cut would lose important context.
- When no complete passage fits, Unified can extract a single clause from high-confidence prose without another model call. It needs a distinctive match to the goal. Cleanup skips this step. If a safe cut is unavailable, the result can exceed the target. Check `budget_met`.
- Goal-directed pruning treats fenced code and pipe-delimited blocks as whole units.
- Without a goal, scoring providers check sentences for routine filler. Fenced code is protected during cleanup. Explicit `protected_ranges=(SourceRange(start, end),)` protect the specified text in either use case. Offsets are half-open Unicode code point indices in the input.

See the [implementation notes](https://github.com/Azzonith/LessIsWise/blob/main/docs/CURRENT_STATE.md), [v0.6.0 comparison on 1,760 fresh inputs](https://github.com/Azzonith/LessIsWise/blob/main/benchmarks/HOLDOUT.md) and [earlier 11-domain comparison](https://github.com/Azzonith/LessIsWise/blob/main/benchmarks/UNIFIED.md).

### Moving from v0.4.0

The API changed in v0.5.0. Replace policy factories with `PruningPolicy(...)` for constraints or omit the policy. Supply `goal` per call. Remove `mode`, `granularity`, `passage_strategy`, profile flags and shared-scoring switches. Use `coverage.selection` for source details. The benchmark suite loads the pinned v0.4.0 package separately for historical comparisons.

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

- `POST /v1/prune` requires `text`. Optional fields include `goal`, `max_output_tokens`, `min_keep_probability`, `thorough`, `remove_boilerplate`, `remove_contact_details`, and `protected_ranges` (an array of `{"start": 0, "end": 5}` objects). With a goal, you can pass `source_ids` and `min_sources`. Omit the token target or send `null` for unlimited pruning. Requests are limited to 100,000 characters and 1 MB.
- The OpenAI backend uses one Responses request for simple cleanup. With a goal, budget or thorough verification it uses the Decisions endpoint. Flash and Perplexity use categorical scoring.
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

Enter a **Task goal** or choose a preset. Leave both goal and **Target tokens** empty for ordinary cleanup. The inspector explains the initial selection, any extra sentence checks and the final budget. Toggle **Show removals** to switch between the changes and the extract. Treat the pasted text as one document. Use Python or the HTTP API for multiple source IDs.

## CLI and offline example

The `liw` command is useful for file and stdin workflows and offline fixture replay. The Python package is `lessiswise`.

~~~powershell
uv run liw prune examples/message.txt --provider fixture --fixture examples/message_fixture.json
~~~

The fixture produces the following output.

~~~text
My name is George and I have my application broken, please help
~~~

Fixture scores are manually authored decisions bound to the exact input hash. They exercise the pipeline without credentials or inference and do not demonstrate model accuracy. Unspecified fixture scores retain a candidate.

The local environment is also usable directly on Windows.

~~~powershell
.\.venv\Scripts\python.exe -m lessiswise prune examples/message.txt --provider fixture --fixture examples/message_fixture.json
~~~

To save both the extract and its audit report, specify both output paths.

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
        policy=PruningPolicy(),
    ) as pruner:
        result = pruner.prune("Hello! My application crashes.")
finally:
    runtime.close()
~~~

## CLI with a scoring provider

Set `PERPLEXITY_API_KEY` or `OPENAI_API_KEY` before pruning. Use `liw plan` to inspect scoring requests offline. Repeat `--source-id` once per paragraph or fenced block for grouped inputs. Add `--min-sources` to override the source minimum.

~~~sh
liw plan input.txt --provider perplexity --goal "Keep all failures."
liw prune input.txt --provider perplexity --goal "Keep all failures." --max-output-tokens 384
liw prune input.txt --provider openai --thorough
~~~

## Counts and costs

Without a target tokenizer, token counts in `stats` stay unavailable. Budget fitting then estimates one token per four UTF-8 bytes, rounded up. This can undercount identifiers and other dense text. With `max_output_tokens`, inspect `result.provenance["budget_pruning"]` in Python or `budget_pruning` in the API response. The `budget_status` field reports `met` or `exceeded` for exact counters and `estimated_fit` or `estimated_over` otherwise. Check both `exact_counter` and `budget_met` before relying on a fit. The target covers only the returned text.

Budget fitting ranks distinct passages by keep probability. Source diversity, goal matches and nearby context break ties. Repeated copies come last. The planner checks the rendered token count, including separators, and tries up to 64 additions in the remaining space. Protected or unassessed content, verified retention and the keep-probability floor can leave the result above the target.

If the remaining request, time or estimated cost allowance cannot cover a deferred stage, `coverage.complete` is false. Check `coverage.refinement_skip_reason` or `coverage.verification_skip_reason` and the warnings. The engine retains the paragraph result when refinement cannot start and retains passages whose removal could not be verified.

The `tokens` extra provides `TiktokenCounter`. For example, `TargetProfile(TiktokenCounter("o200k_base"), Decimal("2.00"))` measures that explicit encoding and estimates savings at a caller-chosen price. Select an encoding matching your target model.

Provider prices are opt-in `PriceSchedule` configuration. No price is silently assumed. All pruning batches/retries contribute to accounting. Ambiguous failures mark cost incomplete. Cache-read/write counts are subsets of total input.

`ExecutionLimits` controls attempts, timeout/deadline, response size, and estimated spend. Planning uses a labeled UTF-8 size heuristic for provider tokens. `plan` needs no credentials. `--include-state` explicitly includes source text in its JSON.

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

The [benchmark index](https://github.com/Azzonith/LessIsWise/blob/main/benchmarks/README.md) includes the real-world cross-domain suite and reproduction instructions. The fixture smoke test checks mechanics only.

## Current boundaries

The planner works on text. Convert structured files into text first and protect any required schema or delimiters. A valid source map proves the retained wording is original. It cannot guarantee that context, negations or distant dependencies survived. Review high-impact extracts against the input.

Remote providers receive the input, including protected text. For local inference, use Flash v1.3. See the [design notes](https://github.com/Azzonith/LessIsWise/blob/main/DESIGN.md).

## License

LessIsWise is available under the [Apache License 2.0](https://github.com/Azzonith/LessIsWise/blob/main/LICENSE). Downloaded model weights, runtimes and dependencies carry their own upstream licenses.


