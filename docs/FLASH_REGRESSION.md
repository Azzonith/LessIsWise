# Flash regression and efficiency comparison

Run the suite against the [local Flash v1.3 web UI](../local/README.md#web-ui). The runner calls the same loopback API as the editor. It checks the model, cleanup settings and source map for each response.

```powershell
.\.venv\Scripts\python.exe -m benchmarks.flash_regression --output benchmark-results/flash-baseline.json --qa-output benchmark-results/flash-qa-variants.json
.\.venv\Scripts\python.exe -m benchmarks.flash_regression --baseline benchmark-results/flash-baseline.json --output benchmark-results/flash-candidate.json
```

The [frozen manifest](../benchmarks/datasets/flash-regression-v1.json) selects 128 synthetic passage cases across 13 datasets, with 54 of those cases also run in word mode. The full run makes 438 measured requests for `guarded`, `keep-veto`, `block-first` and `words`, plus one warm-up operation per method. It rotates method order across cases. Use `--method guarded` for a shorter run, or repeat `--method` to select multiple methods. Use `--port` for a different loopback port. Output paths must be new.

## Read the report

- Each case records the missing required and exact fragments, missed required removals, labelled filler-word coverage, character counts, output and source-map hashes, elapsed time and model work. Filler scoring counts a labelled word as retained when any of its original characters remain. Required and exact strings are checked against the output as written.
- `summary` reports statuses, skips, HTTP or response errors, quality counts and the median and p95 across the tested cases. These are mixed-workload percentiles from one pass over the corpus. A sustained-latency experiment needs repeated runs under the same GPU conditions.
- `versus_guarded` pairs each selected variant with guarded on the same input during that run. This compares word mode with its 54 matched passage cases. `--baseline` additionally pairs cases and methods with an earlier report from the same manifest and settings. The paired rows show new and resolved misses alongside changes in filler removed, output length, model input tokens and latency.

Individual omissions are reported alongside compute cost. The command exits successfully after a technically complete run, including runs with quality misses. HTTP failures and invalid responses produce row-level errors and a nonzero exit status. A failed status check or warm-up stops before the measured run. Skip and fallback statuses remain visible outcomes in the report.

The main report omits complete input and output texts. It includes labels from the synthetic corpus, their dataset hashes, policy versions and the runtime metadata returned by the server. A comparison can show where a change spent more compute, saved a required detail or removed less filler. Judge the severity of each change using the labelled case and the intended workflow.

## Compare with OpenAI Decisions

Run the common methods against Flash first. Then start the OpenAI demo and run the same suite with the Flash report as the baseline. The `guarded` and `words` methods use OpenAI Decisions. Both servers may listen on different loopback ports. Set the OpenAI API key in the demo server's environment. [OpenAI demo setup](../README.md#openai)

```powershell
uv run python -m benchmarks.flash_regression --method guarded --method words --output benchmark-results/flash-paired.json
uv run python -m benchmarks.flash_regression --model openai --port 8089 --baseline benchmark-results/flash-paired.json --output benchmark-results/openai-paired.json
```

Run the OpenAI demo with `uv run liw web --port 8089` for the commands above. Both backends use the same candidates, question wording, cutoffs, and guards. Later stages depend on the accepted edits from the earlier stages. The runner verifies the policy version, pairs the source hashes and settings, and records the cloud token usage separately from local model token counts. See the [recorded OpenAI and Flash comparison](../benchmarks/OPENAI_FLASH_COMPARISON.md).

## Downstream QA

`--qa-output` exports the cleaned text for the bundled QA cases. It produces a file that the existing reader benchmark can load, with one row per case and selected passage method. Run the separate [QA reader](../local/README.md#qa-reader-benchmark) and pass the export to `reader_eval`.

```powershell
.\.venv\Scripts\python.exe -m benchmarks.reader_eval --variant flash-guarded:guarded=benchmark-results/flash-qa-variants.json --output benchmark-results/flash-reader.json
```

The reader reports paired answer accuracy, token counts and cleanup-plus-reader latency. The regression and QA corpora are existing synthetic fixtures. A representative real-message evaluation requires a separately reviewed dataset.
