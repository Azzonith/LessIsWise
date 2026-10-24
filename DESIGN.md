# LessWise: design document

Current implementation update, 2026-10-24: the active UI defaults to Decider 4B v3 with native shared scoring and passage cleanup. Boilerplate and redundant contacts are judged in one joint scoring phase; a document review guard shares that evaluation, and changed output receives a final material check. Optional word compression retains conservative combined checks. The original meaning-preservation and cost-saving aims below remain evaluation objectives, not guarantees. **[Current state](docs/CURRENT_STATE.md)** is the canonical implementation overview; **[shared scoring](docs/SHARED_SCORING.md)** records the runtime, API, measurements, and limitations.

## Original scope and earlier implementation notes

The following sections preserve the initial scope and earlier implementation history. References to old default adapters, social profiles, or v0.1-only sentence scope describe that history; consult the current-state page for the active application.

- Status: initial offline implementation, version 0.1.0a1; semantic policy remains experimental
- Date: 2026-10-23
- Runtime: CPython 3.14
- Deliverable: a Python library with a command-line interface

Implementation note: the extraction engine, sync/async APIs, CLI, fixture replay, provider adapters, and cost accounting are implemented. Windows CPython 3.14.9 checks use fixtures and mocked HTTP. Real local inference through `LlamaCppProvider` is verified with the Qwen3.5-based Decider 0.8B GGUF. Hosted inference, threshold calibration, the full downstream benchmark, and observed hosted CI results remain pending. The sections below retain the intended version 0.1 scope and release objectives.

An opt-in `decider-social-v1` profile now provides an initial scoped threshold-selection experiment for the installed local model. It uses candidate-only social classification and an explicit-request guard. Its development, failed first validation, and fresh confirmation results are recorded in [the evaluation report](benchmarks/SOCIAL_EVALUATION.md). General defaults remain unchanged; representative calibration and downstream validation are still pending.

## 1. Purpose

LessWise reduces the amount of text sent to a downstream language model by selecting which source passages to retain. Cheap decision models evaluate candidate passages; Python applies the decisions and assembles the output.

The product promise is measurable reduction in input cost while preserving the information needed by the application. Retained content stays verbatim and traceable to the original. Semantic preservation is an empirical quality objective, not a losslessness guarantee.

Two modes support the original text-cleaning use case and a more selective variant:

| Mode | Goal required? | Eligible content for removal |
| --- | --- | --- |
| `preserve_facts`, the default | No | Social padding and filler that the preservation policy considers nonessential. Facts, requests, constraints, and qualifications remain. |
| `task_focused` | Yes | Filler and complete passages judged irrelevant to the supplied task, subject to preservation rules. |

In `preserve_facts` mode, the expected behavior for the motivating example is:

~~~text
Input:
Hello, nice to meet you and how are you doing this morning? My name is George and I have my application broken, please help

Possible output:
My name is George and I have my application broken, please help
~~~

This is an illustrative desired result, not a recorded model response. Version 0.1 removes complete sentences or blocks. The more aggressive word removal in the original example is a later experiment.

Tone and social information can matter to some applications. Callers can protect those passages or use a preservation profile that retains tone. Default cleaning is intended for preparing factual working context.

## 2. Goals and scope

Version 0.1 will provide:

- An installable, typed Python 3.14 package and a small CLI.
- English prose pruning with sentence and paragraph boundaries.
- Explicit support for caller-protected source ranges.
- Jev and OpenAI Decisions adapters behind a shared decision interface.
- Sync and async APIs with equivalent results and failure semantics.
- Source maps, per-span decisions, provider usage, and transparent metrics.
- An offline benchmark harness and opt-in live provider evaluation.

Version 0.1 will not include generated summaries, paraphrasing, token-by-token deletion, semantic deduplication, model training, a web service, or a graphical interface. It will not execute the downstream application or assume ownership of its conversation history.

Markdown is accepted conservatively: recognized structured blocks are preserved, and unsupported structure is kept intact. Rich document extraction, HTML cleanup, conversation-message pruning, and arbitrary-language support are later extensions.

## 3. Decisions and rationale

| Decision | Rationale |
| --- | --- |
| Python package first; CLI over the same API | Supports application integration and reproducible experiments without a server. |
| CPython 3.14 as the initial supported runtime | Matches the requested platform and keeps the initial compatibility matrix small. |
| Sentence selection before clause or word selection | Reduces segmentation and meaning-change risks while testing the economics. |
| Preserve factual content by default | Generic cleaning must work without requiring a downstream question. |
| Stronger pruning requires an explicit task | Relevance depends on what the downstream model must do. |
| Copy source spans rather than ask for rewritten output | Makes edits inspectable and prevents generated replacement wording. |
| Keep uncertain candidates | Incorrect deletion usually costs more than retaining unnecessary text. |
| No automatic provider switching | Avoids changing model behavior or sending text to another service unexpectedly. |
| Explicit cost and tokenizer configuration | Prices, tokenizer mappings, and cache behavior vary by application. |
| Benchmark before selecting shipped thresholds | Provider probabilities do not establish omission risk on our workload. |

The working package and command name are `lesswise`. Registry availability and licensing remain release decisions.

## 4. Architecture

~~~mermaid
flowchart TD
    A[Text, policy, optional goal and protected ranges] --> B[Validate and segment]
    B --> C[Apply structural and caller protections]
    C --> D[Plan provider requests and estimate cost]
    D --> E{Work fits configured limits?}
    E -->|No| F[Return original with skip reason]
    E -->|Yes| G[Evaluate indexed candidates]
    G --> H[Validate answers and apply retention policy]
    H --> I[Retain dependency groups and uncertain passages]
    I --> J[Render source spans and source map]
    J --> K[Measure result and return report]
    G -->|Provider or response failure| L[Return original with failure report]
~~~

The planner, policy, renderer, and metric calculations are deterministic given their inputs. Remote model decisions may vary. Replaying stored decisions must reproduce the same output for the same document and component versions.

The engine will use immutable dataclasses and small `typing.Protocol` interfaces. Provider-specific wire formats stay inside adapters.

## 5. Input and result contracts

### Input

| Field | Contract |
| --- | --- |
| `text` | Original Python `str`. No normalization before calculating offsets. |
| `policy` | Mode, preservation rules, calibrated threshold profile, and provider-error behavior. |
| `goal` | Optional in default mode; a nonempty string in `task_focused` mode. |
| `protected_ranges` | Source ranges that must survive unchanged. |
| `target` | Optional downstream tokenizer and price profile for token and savings estimates. |
| `limits` | Request count, estimated spend, time, response-size, and concurrency limits. |

Source ranges use half-open Python string indices: `[start, end)`, measured in Unicode code points. They are not UTF-8 byte offsets or JavaScript UTF-16 positions. Invalid or out-of-bounds ranges raise a validation error; overlapping valid ranges are merged.

Supplying a goal alone never changes the selected mode or enables stronger deletion.

Empty or whitespace-only text returns unchanged with no provider request. Non-text input is a type error.

### Internal records

| Record | Responsibility |
| --- | --- |
| `SourceRange` | Start and end in the original string. |
| `Unit` | Stable identifier, range, block identifier, kind, eligibility, and protection reasons. |
| `DecisionRequest` | Versioned shared state plus uniquely named predicate questions. |
| `PredicateAnswer` | Question identifier and finite probability in `[0, 1]`. |
| `ProviderUsage` | Reported token categories, model identity, request identity where available, and completeness. |
| `SpanDecision` | Keep/drop outcome, contributing probabilities, and rule-based reason codes. |
| `SourceMapEntry` | Output range linked to a source range or an inserted whitespace separator. |

A `Unit` references the original text; it does not hold a separately normalized copy.

### Result

`PruneResult` contains:

- `text`: output text.
- `status`: `pruned`, `unchanged`, `skipped`, or `fallback`.
- `reason`: a stable machine-readable outcome code.
- `decisions`: candidate outcomes and protection reasons.
- `source_map`: provenance for all output characters.
- `stats`: character counts, optional target-token counts, timing, request attempts, and provider usage.
- `cost`: known or estimated pruning cost, optional downstream input savings, and completeness flags.
- `provenance`: input hash, mode, goal hash, policy/prompt/segmenter versions, and requested/reported model identities.
- `warnings`: unsupported structure, unavailable cost information, or incomplete usage accounting.

The caller retains the original. A source map and an input hash cannot reconstruct deleted content on their own. The library does not persist originals automatically.

A skipped result made no provider request. An unchanged result completed normally but retained the original; it may have incurred pruning cost. A fallback result retained the original after a provider or response failure and may also have incurred cost.

## 6. Segmentation and preservation

### Segmentation

The segmenter identifies paragraphs and sentence boundaries while preserving offsets. It handles common abbreviations, decimals, URLs, email addresses, punctuation, and line endings. When a boundary is ambiguous, it emits a larger unit instead of splitting more aggressively.

Version 0.1 keeps recognized fenced code, inline-code-containing blocks, tables, lists, headings, quoted blocks, and structured data intact. Ambiguous Markdown blocks are protected rather than partially parsed. Unknown input layouts do not receive a fidelity guarantee.

Headings are retained so that selected content keeps its section labels. Ordinary prose paragraphs beneath a heading can be classified with the whole indexed document, including its headings, as context. Headings do not unconditionally protect all subsequent sections. A sentence referring to another sentence, such as "That is the one that fails," should retain its paragraph when the dependency cannot be resolved confidently. Deterministic cues can enlarge retention groups, but cannot prove that all discourse dependencies have been found.

### Protection

Caller-protected ranges are unconditional. Any unit intersecting a protected range is retained in full.

Default preservation also favors complete statements carrying facts, names, identifiers, values, units, dates, requests, conditions, exceptions, and negation. Exact values remain attached to their describing statements. The engine does not preserve an isolated number while dropping what it measures.

In `preserve_facts` mode, information-bearing statements are retained even when no goal is supplied. In `task_focused` mode, unrelated factual passages can be removed, but caller and structural protections still apply.

Protection rules operate on complete units or retention groups. They do not attempt a universal stop-word list.

## 7. Decision policy

The first experiment uses predicate questions because both providers expose them. Arbitrary numerical importance scores are unnecessary for an initial keep/drop decision.

For each eligible unit, the default policy asks two narrow questions:

1. Does the candidate consist of social padding or filler under the supplied rubric?
2. Does the candidate carry information that the preservation policy requires retaining?

In task-focused mode, a further predicate asks whether the candidate contributes evidence or context to the supplied goal.

Questions reference stable candidate identifiers. Python computes offsets and token counts; the model is never asked to calculate character positions, count tokens, or generate an edit script.

Deletion requires all of the following:

- No caller or structural protection applies.
- The required predicate answers are valid and present.
- The candidate passes the calibrated deletion rule for its mode.
- Its retention group does not require it.
- No detected unresolved dependency requires retaining its paragraph.

Low or conflicting evidence results in retention. Numerical thresholds are experimental configuration until calibration establishes a versioned profile. A value such as `0.95` must not be described as a measured 95% probability of preserving all necessary information.

Questions are evaluated against the same indexed document. They do not see the other answers from that request. The policy therefore does not ask "can this be removed because another copy exists?" Version 0.1 retains duplicates. A later deduplicator must explicitly choose a representative while respecting source, timing, and emphasis.

No target compression ratio overrides the preservation policy. A dense text may legitimately remain unchanged.

## 8. Provider adapters and batching

The provider contract exposes capabilities, request estimation, evaluation, response validation, and normalized usage. Separate sync and async protocols allow custom implementations without requiring every backend to support both.

Initial remote adapters will use HTTPX directly, keeping the package independent of provider SDK release schedules. HTTPX offers sync and async clients; dependency versions still require installation and contract checks on CPython 3.14 before implementation is considered supported. See the [HTTPX documentation](https://www.python-httpx.org/).

The dedicated local `LlamaCppProvider` uses loopback llama.cpp `/completion` with Decider's plain prompt format and one answer slot per prompt. It reads exact A=no and B=yes pre-sampling log-probabilities and computes a temperature-scaled two-option softmax. It does not read generated text as a decision, modify the GGUF, or require hosted credentials. Both option scores must be present in the returned top-K (default 64); missing scores, truncation, incorrect model aliases, and malformed batch indices cause retention through the existing fallback. Each inference batch is preceded by a bounded `/props` check of alias and context; this metadata request shares the attempt timeout and is additional to the inference-attempt count. Sync and async execution share the existing bounded HTTP transport. The local extra requires HTTPX; llama.cpp remains a separately managed runtime. See [local usage](local/README.md).

| Adapter | Wire contract | Initial evaluation model |
| --- | --- | --- |
| `JevProvider` | `POST https://api.typesafe.ai/v1/systemone`; `state` and named `noul` questions; normalize `noul` as a predicate probability. | Explicitly pinned `jev-1.13.0`; evaluate `jev-1.14.0` separately. |
| `OpenAIDecisionsProvider` | `POST https://api.openai.com/v1/decisions`; shared `input` and named `predicate` questions; normalize returned probability. | `gpt-6-luna`, recording returned identity and alias limitations. |

Provider details were checked on 2026-10-23 against the [TypeSafe API reference](https://docs.typesafe.ai/api/system-one), [TypeSafe model documentation](https://docs.typesafe.ai/models), and [OpenAI Decisions documentation](https://developers.openai.com/api/docs/guides/decisions). These contracts must be rechecked when adapters are implemented.

Jev's documented default budgets are 64k tokens per request and 32k for the state plus an individual question. OpenAI Decisions currently permits up to 400 questions per request. The planner uses provider-specific capabilities rather than a shared hardcoded question limit. Jev's opt-in long-context mode is outside the initial default profile.

The shared state contains the policy context, optional goal, and the complete document represented as ordered indexed units. Each passage appears once in that state. Question text identifies candidates without copying their entire contents again.

Question batches reuse the complete state. The planner accounts for repeated state, question text, serialization, and framing in every request estimate. It uses shared-input caching when supported, while treating cache hits as unconfirmed until usage reports them.

If the complete state plus one question does not fit, version 0.1 returns the original with `context_limit`. It never silently truncates the document or substitutes local windows. Longer-document strategies require a separate quality evaluation.

Validate unique question identifiers, exact answer coverage, expected answer types, finite probability ranges, and required response fields. A malformed response triggers whole-document fallback. An optional strict error mode raises a typed exception instead.

Provider credentials come from explicit arguments or standard environment variables: `TYPESAFE_API_KEY` and `OPENAI_API_KEY`. A missing credential or unsupported configuration raises a configuration error before a request. There is no automatic cross-provider retry.

## 9. Rendering and invariants

The renderer copies retained source units in their original order. Adjacent retained ranges are coalesced. Original whitespace between retained adjacent units is preserved.

When a removed passage separates retained units, the renderer inserts a newline, or a paragraph boundary when appropriate, so unrelated words cannot be fused. Inserted whitespace is represented explicitly in the source map. It does not generate words, punctuation, explanations, or omission markers inside the cleaned text.

The core invariants are:

1. Every non-whitespace output character maps to the same character in the original.
2. Retained source ranges are ordered and do not overlap.
3. Every protected range survives unchanged and in order.
4. Every output character is covered by a source mapping or an explicit whitespace separator.
5. Protected structured blocks are copied as whole blocks.
6. Failure or cancellation cannot expose a partially applied result.
7. With an exact target tokenizer, the engine never returns a pruned result containing more target tokens than the input.

If reconstruction violates an invariant, return the original as an internal-validation fallback or raise in strict mode. Without an exact tokenizer, token non-expansion is unknown; enforce character non-expansion and report the limitation.

These structural invariants do not prove preservation of meaning. Downstream evaluation addresses semantic failures.

## 10. Python API

The following public interface is implemented. Policy profiles currently expose explicit experimental thresholds and are not calibrated. Examples using remote providers require credentials and endpoint access.

~~~python
from lesswise import Pruner, PruningPolicy
from lesswise.providers import JevProvider

text = (
    "Hello, nice to meet you and how are you doing this morning? "
    "My name is George and I have my application broken, please help"
)

with Pruner(
    provider=JevProvider.from_env(model="jev-1.13.0"),
    policy=PruningPolicy.preserve_facts(),
) as pruner:
    result = pruner.prune(text)

print(result.text)
print(result.status)
~~~

Task-focused pruning is explicit:

~~~python
with Pruner(
    provider=JevProvider.from_env(model="jev-1.13.0"),
    policy=PruningPolicy.task_focused(),
) as pruner:
    result = pruner.prune(
        text,
        goal="Identify the application problem and the help being requested.",
    )
~~~

`AsyncPruner` exposes `await pruner.prune(...)` under an async context manager. The sync implementation uses a sync transport; it does not invoke `asyncio.run()` inside a caller's event loop. Both variants share planning, policy, validation, and rendering functions.

A pruner owns clients it creates and closes them on context exit. Caller-injected clients remain caller-owned. Async clients stay within their originating event loop. Concurrency is bounded and results are reassembled by request and candidate identifiers, independent of completion order.

The library has no implicit provider, no import-time network access, and no global mutable configuration.

## 11. CLI and configuration

Proposed commands:

~~~text
lesswise prune input.txt --provider jev --model jev-1.13.0 --output cleaned.txt
lesswise prune input.txt --provider openai --model gpt-6-luna --mode task-focused --goal "Diagnose the reported application failure" --output cleaned.txt --report report.json
lesswise prune - --provider jev --model jev-1.13.0
lesswise plan input.txt --provider jev --model jev-1.13.0
~~~

`plan` performs segmentation and request estimation without contacting a provider. It cannot predict semantic deletion decisions. Provider-side and downstream cache hits remain unknown.

Input is UTF-8 text from a file or stdin. Newline translation is disabled when reading source files so offsets refer to the actual decoded input. Output goes to stdout unless an output path is supplied. The CLI does not modify the source file in place; existing destination files require an explicit overwrite option.

Diagnostics go to stderr. Reports contain ranges, decisions, versions, and metrics; they omit source text and removed snippets by default. Writing a report is explicit.

Exit code `0` covers a completed result, including unchanged or skipped input. A default provider fallback also writes the original with a clear stderr diagnostic and report status. Exit code `2` denotes invalid input/configuration; `3` denotes a provider failure in strict mode.

Version 0.1 uses Python arguments, environment credentials, and CLI flags. A persistent configuration format is deferred until the options stabilize.

## 12. Token, cost, and latency accounting

Target-model tokens and pruning-provider tokens are separate quantities. They must never be substituted for one another.

A `TokenCounter` returns a count and its basis: exact for a named encoding, estimated, or unavailable. An optional tokenizer integration may use `tiktoken` once compatible wheels and model mappings are verified on Python 3.14. Unknown model mappings require an explicit encoding or caller-supplied counter; the library does not guess.

Without a target tokenizer, report character reduction and provider usage. Target-token reduction and token-based savings remain unavailable.

Pruning cost includes every batch, question, repeated state, retry, and any applicable cache pricing. Returned usage is the authority for completed requests. Cache read/write counts must not be double-counted when they are already included in total input usage.

Price schedules are dated configuration using `Decimal` values. Documentation prices are informational snapshots, not permanent constants. As of the checked documentation, Jev input is $0.042 per million tokens and OpenAI Decisions uncached input is $0.10 per million; their decision outputs are uncharged. Provider-specific premiums and cache pricing require their own configuration.

For a single downstream use with unchanged output behavior:

~~~text
estimated net input saving =
    downstream input cost before
    - downstream input cost after
    - total pruning cost
~~~

This excludes unmeasured downstream output changes. Only the benchmark can establish total end-to-end cost savings.

A target profile can describe uncached, cached, and cache-write pricing. When the actual cache state is unknown, provide labeled scenarios rather than a single claimed saving. Rewriting earlier context can invalidate prefix reuse; callers should reuse stable pruning results where appropriate. See [OpenAI prompt caching](https://developers.openai.com/api/docs/guides/prompt-caching).

A configured economics gate skips a request when even its optimistic maximum downstream saving cannot cover the planned pruning estimate. Without a target profile, the engine makes no economic claim and applies only the configured execution limits. After pruning, a non-beneficial result can return unchanged, but incurred pruning costs remain visible.

`max_estimated_cost_usd` is an estimate limit, not a guaranteed billing cap. `max_provider_requests` counts inference attempts, including retries, and can be enforced locally. Local server metadata checks are additional bounded reads. An ambiguous network failure may have been billed; accounting marks that attempt unknown instead of assigning zero cost.

Latency metrics separate segmentation, provider wait, rendering, and total wall-clock time. Benchmarks also measure downstream completion time and p50/p95 end-to-end latency.

## 13. Reliability and data handling

Use finite connection/read timeouts, an overall deadline, bounded response bodies, and bounded concurrency. Retry transient rate limits and server failures with bounded backoff, honoring `Retry-After` where applicable. Retry attempts consume the request budget and are included in the estimated spend reservation.

Authentication, permission, schema, and context-limit errors are not retried unchanged. A failure in any required batch defaults to retaining the entire original document, even when earlier batches succeeded.

Explicit cancellation, `KeyboardInterrupt`, and `SystemExit` propagate. They are not converted into successful fallback results.

Source text and goals are data being classified. Provider instructions identify that boundary; text that tries to instruct the classifier remains untrusted content. The library never follows embedded URLs, executes embedded instructions, or treats model decisions as arbitrary code. Prompt-injection resistance still requires adversarial evaluation.

No default telemetry or disk cache is included. Logs omit text, goals, credentials, and raw request/response bodies. Hashes are identifiers, not anonymization guarantees. Passing a document to a remote provider transmits its full indexed content, including passages protected from deletion.

A later cache must be opt-in, scoped to the application or tenant, and keyed by the exact source, goal, policy, prompts, segmenter, and model version. Persistent content retention and encryption are separate product decisions.

## 14. Evaluation and release criteria

### Offline correctness

Use deterministic provider fixtures to exercise:

- Unicode offsets, CRLF input, abbreviations, quotes, code, and ambiguous boundaries.
- Protected ranges and whole-block preservation.
- Rendering provenance and randomized source-map invariants.
- Out-of-order answers, missing/duplicate identifiers, invalid probabilities, and malformed JSON.
- Batching at provider limits, retry budgets, deadlines, and cancellation.
- Known versus unknown usage and cache-accounting categories.
- Equivalent sync/async outcomes and CLI file/stdout behavior.

Fixtures prove engine behavior, not provider quality. Live contract checks are opt-in and require explicit credentials.

### Semantic benchmark

Begin with 500-1,000 labeled examples from realistic support messages and noisy prose, including short examples. Add a separate task-focused set with known questions and answer evidence.

Include difficult cases: negation, exceptions, numeric units, dates, corrections, pronouns, repeated facts, quoted instructions, code identifiers, and details that appear unimportant until a later question.

Keep calibration and held-out evaluation separated by document or conversation. Tune thresholds on the calibration split only. Freeze prompts, profiles, and model identifiers before evaluating the held-out split.

Compare unpruned input, simple deterministic cleanup, LessWise with each remote provider, LLMLingua-2, and a small-model summary. Add a reranker baseline for task-focused retrieval. Optional local-model baselines can run in an isolated environment if their dependencies do not yet support Python 3.14.

Measure downstream task correctness and required-fact retention alongside compression. Default-mode evaluation must include multiple probe questions per document, so it does not merely reward preserving the one question seen during selection.

Report actual pruning usage, downstream input/output usage, total cost, and latency under a fixed reader model and reader prompt. Include a cached unpruned baseline for conversation-like workloads. Run all compared methods on the same cases; retain raw per-case results and report paired uncertainty intervals.

A model judge can assist labeling, but cannot be the sole evidence of semantic preservation. Use gold answers and human review of changed or failed cases.

### Proposed release gates

These are product targets to test, not measured results:

- All structural invariants and provider contract checks pass.
- No critical omission in the curated regression suite.
- On the target held-out workload, the upper bound of a predeclared 95% paired interval for downstream accuracy loss is at most 1 percentage point.
- At least 30% lower aggregate downstream input cost after pruning costs on a named, suitable workload.
- No unsupported blanket claim of faster latency or equivalent quality across domains.

The pilot sample may be too small to establish the accuracy gate. Expand evaluation when uncertainty is too wide. Failure to meet the economic or quality gate leads to a narrower documented profile, revised policy, or an experimental release.

## 15. Proposed repository layout and dependencies

~~~text
pyproject.toml
README.md
DESIGN.md
src/
  lesswise/
    __init__.py
    py.typed
    models.py
    engine.py
    segmentation.py
    policy.py
    planning.py
    rendering.py
    accounting.py
    errors.py
    cli.py
    providers/
      base.py
      jev.py
      openai_decisions.py
tests/
  fixtures/
  test_segmentation.py
  test_policy.py
  test_rendering.py
  test_providers.py
  test_accounting.py
  test_cli.py
benchmarks/
  datasets/
  run.py
  reporting.py
~~~

Use `requires-python = ">=3.14"` and initially test standard CPython 3.14 on Windows, Linux, and macOS. Later runtimes are not claimed as tested automatically. Free-threaded builds are outside the initial test matrix. See the [Python 3.14 documentation](https://docs.python.org/3.14/whatsnew/3.14.html).

The core data model, policy, CLI, and renderer use the standard library. Remote providers depend on an optional `remote` extra containing HTTPX; the local server adapter uses a `local` extra with HTTPX. Exact tokenization uses an optional `tokens` extra. No GPU or local model runtime is required for installation.

Use a `src` package layout, a standard PEP 517 build backend, and a `lesswise` console entry point. Select and lock development-tool versions after confirming Python 3.14 compatibility. Proposed tools are pytest for tests, Hypothesis for source-map properties, Ruff for lint/formatting, and a static type checker. Do not introduce an application framework solely for the CLI.

## 16. Implementation sequence

1. Implement source models, conservative segmentation, protection, rendering, and a fixture provider. Establish invariants before remote calls.
2. Implement provider adapters, planning, usage accounting, bounded execution, and opt-in contract checks.
3. Build the paired benchmark, compare policies/backends, and select calibrated experimental profiles.
4. Expose the stable sync/async API and CLI, finalize Python 3.14 packaging, and document measured limitations.
5. Evaluate clause selection, long documents, deduplication, stable conversation integration, and local token classifiers as separate extensions.

The first milestone produces a deterministic extraction engine; the third determines whether semantic pruning merits the first public release.

## 17. Open decisions

The design proceeds with the defaults above. Before release, resolve:

- Which labeled workload becomes the primary supported quality and cost claim?
- Which provider/profile meets that workload's criteria?
- Does the calibration support a useful default `preserve_facts` policy?
- Should later clause selection use a linguistic parser or remain deliberately conservative?
- What is the package's final public name and license?
- Which optional tokenizer distributions pass the Python 3.14 platform matrix?

The initial implementation has been installed and checked on Windows CPython 3.14.9. Provider tests use mocked HTTP, and the benchmark scaffold contains eight synthetic fixture cases. No live inference or downstream semantic benchmark has been performed.

## 18. Research references

- [LLMLingua-2](https://aclanthology.org/2024.findings-acl.57/): learned token selection is an existing baseline.
- [Context-Aware Prompt Compression](https://ojs.aaai.org/index.php/AAAI/article/view/34639): question-conditioned sentence selection is an existing baseline.
- [fast-jev-compaction](https://github.com/tamaratran/fast-jev-compaction): an existing Jev-based library for retaining agent tool context.
- [Prompt Compression in the Wild](https://arxiv.org/abs/2604.02985): preprocessing overhead must be included in latency evaluation.

These sources establish prior approaches and evaluation concerns. They do not establish LessWise's quality, speed, or savings.

