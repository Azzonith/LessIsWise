# Local 4B comparison — 24 October 2026

The stock-Qwen row below records an out-of-scope diagnostic. Stock chat-model support has been removed from the active adapter, UI, and launcher. The supported workflow uses Jev-like decision checkpoints: Decider 4B by default and Decider 0.8B for comparison. Historical measurements below are preserved unchanged.

The Qwen3.5-based Decider 4B improved removal in this small comparison. Stock Qwen3.5 4B remained conservative under the current binary readout. These checkpoints differ in training and prompt format as well as size, so this does not isolate parameter count as the cause.

| Model | Correct filler removals / 14 | Required passages kept / 31 | Median short-document time |
| --- | ---: | ---: | ---: |
| Decider 0.8B Q4_K_M | 0 | 31 | 0.39 s |
| Decider 4B v3 Q4_K_M | 8 | 31 | 0.47 s |
| Stock Qwen3.5 4B Q4_K_M | 1 | 31 | 0.50 s |

The [12-document set](datasets/model-comparison-v1.jsonl) is developer-authored synthetic English. One document is the already-known UI smoke example. The other documents were authored before their first scored run, after the initial single-example model probe. They include mixed requests, negations, approvals, quoted evidence, code, names, identifiers, and constraints. This is a development smoke comparison, not independent held-out evidence, a representative real-data estimate, or a downstream answer-quality evaluation. No prompt, scope gate, or cutoff was selected using these results.

All models used `model-v1`: full original document plus selected passage, two predicates, removal only for removable > 0.5 AND information < 0.5. Every structural block was eligible; no social regexes or inferred protection gates were used. Both exact A/B pre-sampling log-probabilities were required. Scores came from one-token native completion requests; generated text was ignored. Missing scores would raise an error. Retained-source mappings were validated for every output.

The [raw synthetic results](results/model-comparison-v1.json) include per-passage offsets, scores, hashes, and pinned model revisions. Runtime was llama.cpp b11669, one slot, 32,768 context positions, Vulkan on an RX 9070 XT. Models were already loaded. Reported times include planning and local HTTP execution, are single observations, and are not throughput measurements.

## Longer real-input observation

The same run included the existing 2,682-character local support sample without adding its text to the public dataset or report. Decider 4B removed five passages, reducing characters by 6.7%, in 6.85 seconds. The other two models retained the whole input, taking 2.38 seconds (0.8B) and 7.15 seconds (stock 4B).

Review of the five removals found headings, a greeting, a thank-you, and a sign-off. The greeting and sign-off contain recipient/team identities. Their removal can conflict with a strict preserve-all-names policy. This real sample is unlabelled and must not be counted as a factual-retention success. The larger decision model is a useful next experiment, but it can still discard meaningful context. No regex exception was added to conceal this failure.

## Reproduce

Start the two decision-model servers using their profiles, then run:

~~~powershell
.\.venv\Scripts\python.exe -m benchmarks.compare_local --output benchmark-results/comparison-new.json
~~~

This now compares only Decider 0.8B and Decider 4B. Add `--input path/to/input.txt` for an unlabelled real input. The result omits source text and removed snippets; it includes hashes, offsets, scores, and reduction statistics. It refuses to overwrite an existing report. The checked-in historical report contains only the synthetic cases, including the earlier stock-Qwen diagnostic.

In that historical run, stock Qwen used its official non-thinking chat layout and temperature 1; Decider 0.8B used its plain layout and temperature 1.03; Decider 4B used its plain layout and the publisher's fitted yes/no temperature 2.795. These values were fixed before the comparison. Softmax temperature changes confidence but not which binary label wins at our 0.5 cutoff. No pruning-specific probability calibration is claimed. The supported decision-model sources and checksums are in the two profiles under `local/`.
