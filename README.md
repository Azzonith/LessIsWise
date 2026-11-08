# LessWise

An experimental Python 3.14 library, local web UI, and CLI for pruning text with inexpensive decision models. Retained text is copied from the original, with a source map for every edit.

The first implementation includes sync/async APIs, Jev, OpenAI Decisions, and local llama.cpp adapters, offline planning, protected ranges, execution budgets, and usage/cost reports. All adapters have mocked HTTP tests. Local Decider 0.8B and Decider 4B are Qwen3.5-based decision checkpoints that return option probabilities. A small [model comparison](benchmarks/MODEL_COMPARISON.md) is available; hosted endpoint access and representative semantic quality evaluation are pending.

## Try the local web UI

On this configured Windows checkout, double-click **[Open LessWise.cmd](Open%20LessWise.cmd)**. It starts the installed local workers and UI at **http://127.0.0.1:8088**. The default is **Decider 4B · shared scoring** with **Passages · fast**. The same pinned checkpoint shares a document prefix across isolated question sequences. Legacy 4B and 0.8B remain available for comparison.

**Remove routine boilerplate** is enabled; **Remove redundant contact details** is a separate opt-in checkbox. Both map the same substantive/ancillary/contact classifications to actions on sentences and separable clauses. Span-local information and request checks preserve useful context and real secondary topics without protecting neighbouring padding. There is no separate PII inference phase or contact regex detector. Document-review protection and a final supplied-material check remain. Inspect model decisions to see span scores, native decode batches, and actual usage.

Passage and passage/word results open a **Changes** view with all final removals highlighted and crossed out in the original text. Uncheck **Show removals** to read or copy the cleaned text.

**Passages → words · experimental** adds word/pair decisions with exact local before/after excerpts. The model distinguishes dispensable wording from substantive content and review material. The web UI exposes separate passage (70%) and word (90%) removal thresholds; lower settings allow more edits. Word candidates need strong deletion evidence, followed by combined preservation and information-loss checks. These are experimental operating cutoffs, not calibrated safety probabilities. Word mode costs additional evaluations and can still make semantic mistakes. There is no semantic stop-word or pleasantry list in the active path. See [word decisions and threshold controls](docs/WORD_PRUNING.md).

See **[current intent and implementation](docs/CURRENT_STATE.md)** and **[shared scoring, measurements, and limits](docs/SHARED_SCORING.md)** for the active design. [Legacy staged pruning](docs/STAGED_PRUNING.md), [contact-policy history](docs/CONTACT_DETAILS.md), and raw failed reports remain available as history. The Python/CLI policy defaults remain explicit; use `shared_scoring=True` with `NativeSlotsProvider` or CLI `--shared-scoring` and the shared profile. Contact cleanup assumes requester email/phone are already in ticket metadata; it preserves identifiers and recipients needed for the issue and does not promise exhaustive PII removal.

Cleanup aims to preserve all substantive topics, including genuine secondary requests, while removing incidental conversational asides. Mixed sentences can now lose individual clauses, with original punctuation and source mapping retained. Longer originals defer the word candidate limit until after passage cleanup; if fine scoring still cannot fit, checked passage output is returned with an explicit skip notice. See [span decisions, fixes, and remaining quality limits](docs/SPAN_ACTIONS.md) and [conditional budgets](docs/INCIDENTAL_CONTENT.md).

Pasted text stays in the browser and the loopback Python/llama.cpp processes. The UI server does not save or log it; the existing llama.cpp runtime has its own local diagnostic logs. See [local UI controls](local/README.md#web-ui) for startup and shutdown commands. A new checkout needs the Python environment and [local model installation](local/README.md) first.

## Install and try it offline

With a recent [uv](https://docs.astral.sh/uv/) installation:

~~~powershell
uv sync --python 3.14 --all-extras
uv run lesswise plan examples/message.txt --provider jev
uv run lesswise prune examples/message.txt --provider fixture --fixture examples/message_fixture.json
~~~

The fixture example produces:

~~~text
My name is George and I have my application broken, please help
~~~

Fixture scores are manually authored decisions bound to the exact input hash. They exercise the pipeline without credentials or inference and do not demonstrate model accuracy. Unspecified fixture scores retain a candidate.

The local environment is also usable directly on Windows:

~~~powershell
.\.venv\Scripts\python.exe -m lesswise prune examples/message.txt --provider fixture --fixture examples/message_fixture.json
~~~

Save cleaned text and an audit report with:

~~~powershell
uv run lesswise prune examples/message.txt --provider fixture --fixture examples/message_fixture.json --output cleaned.txt --report report.json
~~~

Reports omit source text and removed snippets. Existing destinations require `--overwrite`. The CLI refuses to overwrite its source input.

## Native shared model on Windows

The configured launcher starts the shared worker automatically. Its Python API is:

~~~python
from lesswise import Pruner, PruningPolicy
from lesswise.providers import NativeSlotsProvider

with Pruner(
    NativeSlotsProvider.from_profile("local/decider-4b-shared-profile.json"),
    policy=PruningPolicy.model_driven(
        shared_scoring=True,
        remove_boilerplate=True,
        remove_contact_details=True,
    ),
) as cleaner:
    result = cleaner.prune(text)
~~~

Use `PruningPolicy.word_pruning(shared_scoring=True, ...)` for optional word compression. See [native startup, CLI, and runtime limits](docs/SHARED_SCORING.md).

The optional **Passages · faster** UI mode uses keep scoring with a conditional preservation check. Python/CLI callers can choose `passage_strategy="keep-veto"` / `--passage-strategy keep-veto`. See [measurements and limits](docs/FASTER_PASSAGES.md); existing defaults remain unchanged.

The shared model also offers **Group paragraphs and lists first** in **Passages · fast** and **Passages → words**. It keeps useful whole blocks and refines mixed/uncertain blocks; small blocks use direct span questions. Python/CLI callers choose `passage_strategy="block-first"` / `--passage-strategy block-first`. On the supplied email it produces the guarded output in 3.82 seconds versus 4.04, with 73 questions versus 82. Gains are modest and it leaves more filler on the synthetic checks, so it remains optional. See [block-first behavior, measurements and limits](docs/BLOCK_FIRST.md).

[Project review and improvement plan](docs/IMPROVEMENT_PLAN.md) records the next priorities and acceptance criteria. The focused real-message pilot remains deferred until engineering work is complete.

## Legacy local HTTP adapter on Windows

llama.cpp with Vulkan and the original Q4_K_M of Qwen3.5-based Decider 0.8B are installed in the ignored `.tools/` directory. `LlamaCppProvider` owns the Decider prompt and computes yes/no probabilities from exact option-token log-probabilities at `/completion`. No GGUF metadata modification or TypeSafe credentials are required. See [local setup and usage](local/README.md) for details. A standalone installation needs the optional `local` extra (`pip install 'lesswise[local]'`).

~~~powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/local-server.ps1
.\.venv\Scripts\python.exe scripts/smoke_local.py
.\.venv\Scripts\python.exe -m lesswise prune examples/message.txt --provider local --strict
~~~

~~~python
from lesswise import Pruner
from lesswise.providers import LlamaCppProvider

with Pruner(LlamaCppProvider()) as pruner:
    result = pruner.prune("Hello! My application is broken.")
~~~

Use `LlamaCppProvider.from_profile("local/llama-profile.json")` or CLI `--local-profile local/llama-profile.json` to load explicit model and server settings. Construction and planning are offline. Inference checks the server's model alias and context limit, batches separate prompts, and retains the original on missing candidate scores or truncated input. Async execution uses `AsyncPruner`.

An earlier opt-in **rule-assisted social-cleanup experiment** remains available for the installed Decider 0.8B model. It is not used by the web UI:

~~~powershell
.\.venv\Scripts\python.exe -m lesswise prune input.txt --provider local --policy-profile decider-social-v1 --strict --output cleaned.txt --report report.json
~~~

The Python equivalent is `Pruner(LlamaCppProvider(), policy=PruningPolicy.social_cleanup())`. This narrow profile uses short candidate-only questions and fixed, empirically selected thresholds. It retains explicit requests and material outside the social scope. On a fresh 48-case synthetic confirmation set it removed 14 of 16 pleasantries and kept all 32 required-content examples unchanged. The first validation exposed one bad deletion, which prompted the request guard. These small synthetic results do not establish general quality; see the [evaluation record](benchmarks/SOCIAL_EVALUATION.md). The general policy remains the default.

## Python API

~~~python
from lesswise import Pruner
from lesswise.providers import FixtureProvider

with open("examples/message.txt", encoding="utf-8", newline="") as source:
    text = source.read()

with Pruner(FixtureProvider.from_file("examples/message_fixture.json")) as pruner:
    result = pruner.prune(text)

print(result.text)
print(result.status)
print(result.stats.character_reduction)
report = result.to_dict(include_text=False)
~~~

Use `AsyncPruner` with `async with` and `await pruner.prune(...)` for asynchronous applications. Caller-injected HTTPX clients remain caller-owned. Sync calls do not start an asyncio event loop.

The general policy supports two modes:

- `PruningPolicy.preserve_facts()` is the default: only confidently classified filler can be removed.
- `PruningPolicy.task_focused()` also permits removal of complete irrelevant passages and requires `goal=...`.

Providing a goal alone does not change the mode. Both policies retain uncertain passages. Their initial thresholds (`0.98` for deletion evidence and `0.02` for information/relevance absence) are **uncalibrated**, configurable experiment settings.

Pass `protected_ranges=(SourceRange(start, end), ...)` to preserve content unconditionally. Offsets use half-open Python string indices, measured in Unicode code points.

## Remote providers, when access is available

Credentials use `TYPESAFE_API_KEY` or `OPENAI_API_KEY`. There are no import-time requests or automatic provider switches.

~~~python
from lesswise import Pruner, PruningPolicy
from lesswise.providers import JevProvider

with Pruner(
    JevProvider.from_env(model="jev-1.13.0"),
    policy=PruningPolicy.preserve_facts(),
) as pruner:
    result = pruner.prune("Hello! My application crashes.")
~~~

`OpenAIDecisionsProvider.from_env(model="gpt-6-luna")` selects the Decisions endpoint. Both adapters accept an explicit `api_key`, full endpoint `url`, and optional injected HTTPX clients. Contracts follow the [TypeSafe API reference](https://docs.typesafe.ai/api/system-one) and [OpenAI Decisions documentation](https://developers.openai.com/api/docs/guides/decisions).

CLI equivalents:

Use `--endpoint URL` to configure a compatible custom endpoint for the selected adapter.

~~~text
lesswise prune input.txt --provider jev --model jev-1.13.0
lesswise prune input.txt --provider openai --mode task-focused --goal "Diagnose the application failure"
~~~

Provider or response failures return the original text with `status="fallback"`. Use `on_provider_error="raise"` in the policy or CLI `--strict` to raise instead. Cancellation propagates.

Batches currently run sequentially. Async execution enforces an overall deadline; synchronous HTTP uses finite I/O timeouts and checks elapsed budgets between requests and response chunks. A blocking sync read can overrun the overall budget.

## Counts and costs

Without a target tokenizer, LessWise reports character reduction and provider usage. It does not infer target tokens from characters.

The `tokens` extra provides `TiktokenCounter`. For example, `TargetProfile(TiktokenCounter("o200k_base"), Decimal("2.00"))` measures that explicit encoding and estimates savings at a caller-chosen price. Select an encoding matching your target model; this example does not assert a model-to-encoding mapping.

Provider prices are opt-in `PriceSchedule` configuration. No price is silently assumed. All pruning batches/retries contribute to accounting; ambiguous failures mark cost incomplete. Cache-read/write counts are subsets of total input, not extra tokens.

`ExecutionLimits` controls attempts, timeout/deadline, response size, and estimated spend. Planning uses a labeled UTF-8 size heuristic for provider tokens, not an exact tokenizer or guaranteed billing bound. `plan` needs no credentials; `--include-state` explicitly includes source text in its JSON.

## Tests and benchmark scaffold

~~~powershell
uv run pytest -q
uv run ruff check src tests benchmarks
uv run ruff format --check src tests benchmarks
uv run mypy src/lesswise
uv run python -m build
uv run python -m benchmarks.run --output benchmark-smoke.json
~~~

Automated tests block live HTTP. They cover provenance properties, Unicode/CRLF, protected content, provider contracts, malformed answers, budgets/retries, cancellation, async parity, and CLI file handling.

The scaffold includes eight synthetic fixture cases and reports selection metrics and required-span retention. Live selection runs are explicit via `--provider jev`, `--provider openai`, or `--provider local`. For example, `python -m benchmarks.run --provider local --output benchmark-results/local.json` evaluates the running local model. The [initial LLMLingua-2 comparison](benchmarks/COMPETITOR_COMPARISON.md) measures wording retention. The newer [passage quality and downstream QA benchmark](benchmarks/PASSAGE_QUALITY.md) compares unpruned input, LessWise v2/v3, and LLMLingua-2 with a separate fixed local generative reader, 60 questions, paired answer changes, and raw outputs. V3 refines the useful-information question and improves filler removal in the known regression corpus. These synthetic tests do not establish representative production accuracy or monetary savings.

CI is configured for standard CPython 3.14 on Windows, Linux, and macOS. Local verification uses Windows CPython 3.14.9; hosted CI results have not been observed.

## Current boundaries

The general policy operates on English sentences and blocks; experimental `word-v1` also deletes word/span occurrences inside them. Neither rewrites words or summarizes. The default CLI/general policy conservatively retains code, quotes, lists, tables, headings, inline code, ambiguous structure, detected constraints, and unresolved paragraph references. The separate `model-v1` and `word-v1` experiments use model judgments with only explicit caller-protected ranges retained unconditionally. None of these profiles has established semantic quality on representative real data, and live word-mode tests have demonstrated meaning loss.

The entire indexed document goes to the selected remote provider, including passages protected from deletion. Inputs exceeding the conservative context budget return unchanged; local-window pruning is deferred.

Retaining source wording does not guarantee that deleting other passages preserves meaning. Endpoint evaluation and threshold calibration are the next stage. See [DESIGN.md](DESIGN.md) for release criteria.


