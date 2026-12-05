# Native question-group experiment

Completed 2026-11-09. Keep the default at **eight isolated questions per decode**. Groups of 16 and 32 were slower on both measured inputs and used more GPU memory. The setting is now configurable for future hardware/runtime measurements; no semantic prompt, policy threshold, checkpoint or default strategy changed.

## Implementation

The shared profile accepts `server.parallel_questions`, an integer from 1 to 32, default eight. Actual concurrency is capped by `max_slots`. Invalid types/ranges fail before loading a DLL. The native context reserves one source sequence plus the configured question sequences. Each question still sees only the shared source prefix and its own suffix; questions do not attend to one another.

`/props` and native timing diagnostics report the actual concurrency. The checked-in profile explicitly selects eight. The token budget and per-request slot/readout limits remain unchanged; larger groups do not increase document capacity or implement chunking. Changing the profile requires restarting the owned worker.

Isolation contract tests exercise 35 questions at group sizes 1, 2, 8, 16 and 32, including partial final groups, sequence reset/copy behavior, independent token positions, output readouts and usage counts. Configuration tests reject zero, negative, excessive, Boolean and non-integer values before any DLL load.

## Method

[The benchmark](../benchmarks/native_groups.py) loads one engine at a time, in order 8, 16, 32, using the installed Decider 4B v3 Q4_K_M checkpoint and pinned b11669 Vulkan runtime on the RX 9070 XT. Other local model workers and the test suite were stopped during measurement. There is one excluded full-input warmup per strategy/input, then three measured runs; strategy order alternates between repeats. Group settings run sequentially, so this is not a randomized multi-session performance study.

All settings use the same application wire construction, model temperatures, source, questions, flags and thresholds. HTTP transport is excluded equally; the timings below are in-process pipeline measurements and should not replace the earlier browser/HTTP figures. Worker/model startup and GPU counter collection are outside the measured operations.

Two inputs are used: the supplied 2,761-character Markdown email and the frozen [list workload](../benchmarks/datasets/block-first-list-workload-v1.txt). Boilerplate cleanup is on and contact cleanup off for both. Question/token counts and final output/source-map hashes match across all group settings and all measured repeats.

## Results

Median seconds, three runs:

| Input / strategy | 8 questions | 16 questions | 32 questions |
| --- | ---: | ---: | ---: |
| Email / guarded | 3.936 | 4.104 | 4.364 |
| Email / keep-veto | 3.244 | 3.352 | 3.480 |
| Email / block-first | 3.698 | 3.883 | 4.256 |
| Lists / guarded | 1.960 | 1.992 | 2.005 |
| Lists / keep-veto | 2.331 | 2.347 | 2.403 |
| Lists / block-first | 1.909 | 1.964 | 2.049 |

Guarded email decode calls fall from 15 to 10 to eight, while elapsed time increases. Fewer decode calls therefore do not establish a speed gain. The measurement does not identify a particular GPU kernel or prove that eight is optimal for other inputs/hardware. Sizes below eight and native microbatch tuning were not tested here.

Post-warmup process GPU **dedicated-memory snapshots**, from Windows performance counters:

| Group size | Dedicated GiB |
| --- | ---: |
| 8 | 4.634 |
| 16 | 5.036 |
| 32 | 5.935 |

These are process-level observations, not measured peak VRAM or total desktop memory. The normal UI launcher starts all installed comparison models; these isolated measurements do not establish headroom under that full startup configuration.

## Content and score checks

All three passage strategies were run on the same 128 known synthetic cases at every setting: 1,152 full pipeline results. Every source map validates. The 16/32 settings have **zero output or source-map differences** against eight. Required-fragment misses remain zero. The baseline guarded exact-wording-review failure remains one at every setting; no existing failure is hidden by the parity claim.

Numeric scores are not identical. Across 610 identical native request wires and 5,978 option probabilities:

| Group size | Maximum absolute probability change | Mean absolute change | Distribution winner changes |
| --- | ---: | ---: | ---: |
| 16 | 0.046726 | 0.000508 | 4 |
| 32 | 0.046726 | 0.000468 | 2 |

All baseline request wires were observed in the candidate pipeline executions; no extra replay was needed. The changed distribution winners did not change final pruning decisions in these cases. That does not guarantee parity for unseen inputs, particularly near a threshold. Known synthetic data is regression evidence, not a real-message pilot or general quality proof.

[Full source-free report](../benchmarks/results/native-groups-v1.json) contains 54 timing rows, all 1,152 case results, dataset/source hashes, temperatures, decode counts, memory snapshots and score drift. Source text, output text and question text are not serialized.

## Decision and next step

Retain eight. The implemented configuration and benchmark make future scheduling work reproducible, but this experiment delivered no runtime speedup and does not justify changing the default. Further speed work should measure question-token volume and optional fine-edit work, with the same semantic checks. Input preflight and explicit processing limits are the next product priority in the [improvement plan](IMPROVEMENT_PLAN.md).

The owned shared worker was restored with group size eight after measurement. 426 tests, repository-wide Ruff lint/format, source mypy and distribution build pass. Live loopback verification confirms the worker's setting and pruning behavior. The real-message pilot remains deferred.

## Reproduce

Stop other GPU model workers using their owned launchers first. Use a new report path; the benchmark refuses to overwrite an existing report.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File benchmarks/legacy/native-server.ps1 -Action Stop
try {
    .venv/Scripts/python.exe -m benchmarks.native_groups `
        --input benchmark-results/keep-markdown-input.md `
        --input benchmarks/datasets/block-first-list-workload-v1.txt `
        --output benchmarks/results/native-groups-NEW.json
} finally {
    powershell -NoProfile -ExecutionPolicy Bypass -File benchmarks/legacy/native-server.ps1 -Action Start
}
```

The private email file remains ignored. Omit its `--input` argument to reproduce the public list workload and all synthetic checks. `--skip-quality` is available for timing-only experiments; it does not qualify a setting for promotion. The benchmark itself does not stop unrelated processes or alter the active profile.
