# Local decision model

**Current UI default:** `scripts/web-ui.ps1` also starts the [native shared worker](../docs/SHARED_SCORING.md) on port 8090 using `local/decider-4b-shared-profile.json`, the existing b11669 DLL, and the same 4B GGUF. No compiler or new model download is needed on this configured checkout. Legacy 8089/8087 servers remain for comparison. See [current state](../docs/CURRENT_STATE.md) for active defaults.

This Windows setup runs LessWise against llama.cpp on your AMD Radeon RX 9070 XT using Vulkan. `LlamaCppProvider` supports decision-trained Decider checkpoints using their plain prompt and a one-token A/no, B/yes probability readout. Qwen3.5 is their underlying base model; the checkpoints used here are Jev-like decision models. No hosted model account is needed.

## Web UI

Double-click [Open LessWise.cmd](../Open%20LessWise.cmd) from the project root. It starts the installed model servers and UI at **http://127.0.0.1:8088**. Select a model, paste input, click **Clean text**, then read or copy the output. Expand **Inspect model decisions** to see every passage's removable/information scores. Model changes preserve input and clear output; a failed selection never silently uses another model.

In **Passages · fast** and **Passages → words**, the result pane initially shows **Changes**: the original
text with actual removals highlighted and crossed out. Uncheck **Show removals**
to read or copy the cleaned text. The view uses the final source map, including
deleted passages, individual words, clause punctuation and spacing; rejected edits are shown as retained.
Pasted HTML is displayed as text. Editing input or changing settings clears the
old diff. Word mode also keeps its detailed word inspection view below the result.

| UI selection | Profile | Loopback port | Weight file |
| --- | --- | ---: | ---: |
| Decider 4B · shared scoring (default) | [decider-4b-shared-profile.json](decider-4b-shared-profile.json) | 8090 | Existing 2.71 GB Q4_K_M |
| Decider 4B · legacy comparison | [decider-4b-profile.json](decider-4b-profile.json) | 8089 | Same 2.71 GB Q4_K_M |
| Decider 0.8B · original | [llama-profile.json](llama-profile.json) | 8087 | 0.53 GB Q4_K_M |

[ui-models.json](ui-models.json) is the explicit local allowlist and default selection. The browser submits a model ID; it cannot submit server URLs or profile file paths. Both decision checkpoints are installed in this checkout. Servers use 32,768 context positions and Vulkan GPU offload. The native worker accepts up to 256 isolated question slots per request: it evaluates the document prefix once, then question branches in groups of up to eight. The legacy servers use separate completion prompts. The launcher skips missing weights on other checkouts and shows those models as offline in the UI.

The shared profile's `server.parallel_questions` setting accepts integers 1–32, capped by `max_slots`, and requires a worker restart. Keep the checked-in value of eight: [the 8/16/32 experiment](../docs/NATIVE_GROUPS.md) found the larger settings slower and more memory-intensive on both tested inputs. `/props` reports the running value. This setting does not increase the document token budget.

The optional [QA reader profile](qa-reader-profile.json) is for the
[downstream benchmark](../benchmarks/PASSAGE_QUALITY.md) only. It starts a
generative stock Qwen3.5 4B model on port 8091 with an 8,192-token context, separate
from the pruning workers. It reuses already installed weights in this checkout
and is not in the UI registry. A fresh checkout can install its pinned runtime
and weights with `scripts/install_local.py --profile local/qa-reader-profile.json`.
Start it with `powershell -File scripts/local-server.ps1 -ProfilePath local/qa-reader-profile.json`;
add `-Action Stop` when finished. The reader benchmark verifies the local weight
hash and endpoint alias and sends documents only to the loopback address.

~~~powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/web-ui.ps1 -OpenBrowser
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/web-ui.ps1 -Action Status
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/web-ui.ps1 -Action Stop
~~~

Stopping the UI leaves the models running. Stop the larger model with `scripts/local-server.ps1 -ProfilePath local/decider-4b-profile.json -Action Stop`; use `-ProfilePath local/llama-profile.json` for the smaller model. Both launchers record process identity and only stop their own saved process. UI logs are in `.tools/web-ui/`; model logs use `.tools/local-server-8089/` and `.tools/local-server/`. Input and output are not written by the UI. The UI accepts at most 100,000 characters, while the model's smaller context and execution budgets can still prevent processing.

The UI defaults to **Passages · fast**, with joint passage decisions and a final supplied-material check. **Passages → words · experimental** additionally scores every eligible word/pair deletion on retained text using exact local before/after excerpts. Model choices distinguish dispensable wording, substantive content, and review material. Sliders expose the passage (70% default) and word (90% default) cutoffs; lower values allow more edits. Combined general preservation and separate subject/value/constraint/relation checks still apply. **The model can still misclassify content or lose distinctions; review the output.** [Current word design and evaluation](../docs/WORD_PRUNING.md) records the settings, improvements, and failures.

Choose **Passages · fast** for `PruningPolicy.model_driven()` (`model-v1`). The shared model scores sentences and separable clauses using the complete document. Both modes use model judgments without the earlier social-scope rules, and both honor caller-protected ranges in the Python API. Cutoffs are uncalibrated; ties are retained. Word mode caps fine candidates at 512 and reserves up to eight combined reviews. All word runs defer fine planning until passage cleanup; if retained text still cannot fit, checked passage output is returned with an explicit word-stage skip notice. HTTP inference limits are 128 requests and a 180-second overall deadline; sync I/O can overrun that deadline before returning.

**Remove routine boilerplate** is enabled in the UI. It lets the decision model discard whole ancillary passages even when they contain generic statements or instructions, such as a misdirected-email notice. Case-specific content and text-review requests are retention votes. Word-mode fine edits are checked against the remaining substantive message. Turn the checkbox off for the strict objective, or use `remove_boilerplate=True` / `--remove-boilerplate` to opt in from Python/CLI. The role scores are visible under **Inspect model decisions**. [Details and the reported footer regression](../docs/BOILERPLATE_SCOPE.md).

To run the UI in a foreground terminal with an already running model:

~~~powershell
.\.venv\Scripts\python.exe -m lesswise web --models local/ui-models.json
~~~

The same model-driven policy is available through `prune --provider local --policy-profile model-v1`. Default CLI behavior remains the original conservative general policy. The UI reports failed inference as an error and leaves the input available; an actual keep-all decision shows unchanged output with inspectable scores. Neither result establishes semantic accuracy.

Install or verify the larger decision model with:

~~~powershell
.\.venv\Scripts\python.exe scripts/install_local.py --profile local/decider-4b-profile.json
~~~

The decision-model profiles pin the source revision, file size, and SHA-256. The local adapter accepts the Decider plain layout only. The earlier stock-Qwen chat readout, UI entry, and active profile have been removed; its diagnostic results remain in the historical comparison report.

Decider 4B uses the publisher's v3 Q4_K_M conversion and fitted yes/no readout temperature 2.795. The publisher also ships a benchmark-sharpened 0.05 setting; we do not use it. With the fixed 0.5 decision cutoffs, either positive temperature gives the same binary decisions. Neither setting is calibrated for our pruning task or this Vulkan quantization. See the [publisher's model card](https://huggingface.co/Mapika/decider-4b) and our [comparison and limitations](../benchmarks/MODEL_COMPARISON.md).

## Installed components

| Component | Version / source |
| --- | --- |
| Runtime | [llama.cpp b11669, Windows x64 Vulkan](https://github.com/ggml-org/llama.cpp/releases/tag/b11669), selected by stable v0.7.0 |
| Decision model | [Mapika/decider-0.8b](https://huggingface.co/Mapika/decider-0.8b), based on Qwen3.5-0.8B-Base, Apache-2.0 |
| Quantized weights | [mindchain/decider-0.8b-GGUF](https://huggingface.co/mindchain/decider-0.8b-GGUF), Q4_K_M, 529,297,440 bytes (505 MiB) |
| Context | 32,768 tokens; one server slot; GPU `Vulkan0` |
| API model name | `lesswise-decider-0.8b` |
| Authentication | None by default on loopback; optional explicit local bearer token |

Exact download revisions, URLs, sizes, and SHA-256 checksums are pinned in [llama-profile.json](llama-profile.json). Binaries, model files, logs, process state, and reports stay in the ignored `.tools/` directory. The default server loads the original downloaded GGUF. The earlier metadata-prepared copy remains available but is unused by this adapter.

## Start, check, stop

Run these commands from the project root in PowerShell:

~~~powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/local-server.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/local-server.ps1 -Action Status
.\.venv\Scripts\python.exe scripts/smoke_local.py
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/local-server.ps1 -Action Stop
~~~

The launcher starts a hidden background process, waits for model readiness, and records its identity. It checks the executable and creation time before stopping a saved PID. Start is repeatable and refuses an occupied port. It does not install a Windows service or start at login. The endpoint is available while the process is running.

Logs are `.tools/local-server/stdout.log` and `stderr.log`. The smoke check writes `.tools/local-server/smoke.json` with real scores, timings, usage, pruning decisions, and output for the bundled synthetic example.

The launcher's `-ExecutionPolicy Bypass` applies to that PowerShell invocation. It does not change the machine's saved policy.

## Use LessWise

~~~python
from lesswise import Pruner
from lesswise.providers import LlamaCppProvider

provider = LlamaCppProvider.from_profile("local/llama-profile.json")
with Pruner(provider) as pruner:
    result = pruner.prune("Hello! My application is broken. Please help.")
print(result.text)
print(result.status)
~~~

The CLI uses the local adapter without environment variables:

~~~powershell
.\.venv\Scripts\python.exe -m lesswise prune examples/message.txt --provider local --strict
.\.venv\Scripts\python.exe -m lesswise plan examples/message.txt --provider local --local-profile local/llama-profile.json
~~~

To reproduce the earlier rule-assisted social-cleanup experiment, add `--policy-profile decider-social-v1`:

~~~powershell
.\.venv\Scripts\python.exe -m lesswise prune input.txt --provider local --policy-profile decider-social-v1 --strict --output cleaned.txt --report report.json
~~~

This profile keeps non-social text, explicit requests, and structurally protected content. It applies two short questions to each eligible social passage. Its thresholds are fixed at 0.50 filler / 0.125 information for the installed Decider model; the original general thresholds remain unchanged. Use `PruningPolicy.social_cleanup()` with the Python API. It is restricted to preserve-facts mode without tone preservation. [Evaluation details](../benchmarks/SOCIAL_EVALUATION.md) include the failed first validation and the fresh confirmation results.

`LlamaCppProvider()` uses this installation's defaults without reading a file. Explicit settings include `model`, `base_url` (a loopback origin, without an endpoint path), `context_size`, `temperature`, `top_logprobs`, `max_questions`, and optional `api_key`. `from_profile(path)` reads only that file and accepts explicit overrides. For async execution, use `AsyncPruner`; `await provider.acheck()` is also available.

The native server returns a top-N vocabulary score list. A very unlikely decision label can fall outside the initial 64 entries even when the response is otherwise valid. In that case the adapter expands to 512 entries and asks the engine to retry that batch within the configured attempt, request, and time limits. Both attempts' reported usage is counted. Subsequent batches on that provider use the wider list. If either exact label is still missing, or a score is invalid, pruning fails safely rather than inventing a probability. The question text, thresholds, and A/no–B/yes temperature calculation are unchanged by this recovery.

Construction and planning do not contact the server. `provider.check()` verifies its alias and available context; inference repeats that check before sending source text. If authentication is enabled, put a local token in the profile's `server.api_key` or pass `api_key` explicitly. No cloud environment variable is read during normal local execution.

Run the existing eight-case synthetic selection evaluation against real local scores with:

~~~powershell
New-Item -ItemType Directory -Path benchmark-results -Force | Out-Null
.\.venv\Scripts\python.exe -m benchmarks.run --provider local --local-profile local/llama-profile.json --output benchmark-results/local.json
~~~

Choose a new output filename for subsequent runs. This evaluates selection and required-span retention, not downstream answer quality.

## Reinstall

With the project's Python 3.14 environment:

~~~powershell
.\.venv\Scripts\python.exe scripts/install_local.py
~~~

The installer verifies existing files, downloads missing artifacts, and checks their pinned hashes. It does not modify model metadata or install a GGUF Python package. Stop the server before replacing its binaries. For a standalone library installation, `pip install 'lesswise[local]'` adds HTTPX; llama.cpp and its weights remain separately managed.

## How the decision readout works

The adapter uses the checkpoint's plain layout:

~~~text
Context:
<context: original document plus selected passage for model-v1>

Question: <predicate question>
Options:
(A) no
(B) yes
Answer: (
~~~

One `/completion` request batches up to 16 separate prompts by default. Each requests one token and its top 64 **pre-sampling** log-probabilities. The generated token is ignored. The adapter requires the exact `A` and `B` entries, discards whitespace variants, and computes `P(yes) = softmax([logprob(A), logprob(B)] / 1.03)[1]`. This normalizes over the two options; the full-vocabulary normalizer cancels. The HTTP request uses greedy generation, with calibration applied in Python to the original log-probabilities.

If either label is absent from the returned top-K, the adapter rejects the result. It never replaces a missing score with zero or infers it from generated text. Reordered batch results are matched by index; duplicates, missing rows, wrong aliases, invalid scores, and truncated input cause fallback to the original text. `--strict` raises these failures instead. Scores are limited to this Decider plain-layout checkpoint family; arbitrary Qwen chat models need their own prompt and evaluation.

The context limit reserves one position for the answer token. The planner's provider-token estimate remains a heuristic and counts the repeated state for every question before splitting batches or estimating cost. Usage sums actual input and generated-token counts across all prompts. This does not implement Decider's multi-slot shared forward pass. Each inference attempt also makes one bounded `/props` metadata request within the same timeout. Attempt budgets count inference attempts, including retries.

This is a local integration of a community quantization, not an upstream-certified Decider deployment. References: [Decider prompt construction](https://github.com/Mapika/decider/blob/main/decider/prompt.py), [llama.cpp completion API](https://github.com/ggml-org/llama.cpp/blob/b11669/tools/server/README.md).

The previous [metadata preparation script](../scripts/prepare_local.py) and [native noul template](decider-noul.jinja) are retained for reproducing the earlier `/v1/systemone` experiment. They are not part of the default installation or launch path.

## Observed result and limits

On this machine, the dedicated adapter's initial four-question smoke check took about 0.12 seconds, assigning 0.985 to the stated name, 0.0023 to a wrong name, 0.984 to the broken application, and 0.0009 to a cooking request. LessWise processed the bundled example in about 0.15 seconds. These are individual smoke-check timings, not throughput measurements.

The default general pruning policy retained the entire example because its scores did not satisfy the deletion thresholds of 0.98 / 0.02. The opt-in social profile is a separate, narrow experiment evaluated on synthetic examples; it can also retain uncertain pleasantries. Useful compression and meaning preservation on representative real data still require a labeled evaluation. Quantization, prompting, and option order can affect scores. Model probabilities are not newly calibrated by this experiment.
