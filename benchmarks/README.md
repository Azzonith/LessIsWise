# Benchmarks

- [Evidence v0.4.0 versus v0.3.0](EVIDENCE_V04.md) compares the released configuration, four individual changes and the full four-change experiment on 1,000 HotpotQA validation questions at 256, 384, 512 and unlimited tokens.
- [Unlimited RAG versus regular two-stage pruning](UNLIMITED_RAG.md) compares adaptive, selective and evidence modes without an output token target on the same 1,000 HotpotQA questions as the budgeted evidence study.
- [Evidence pruning versus adaptive and selective](EVIDENCE_RAG.md) measures evidence regression and recovery, reader answers, token budgets and model usage on 1,000 fresh HotpotQA validation questions. It includes separate bridge and comparison results.
- [Selective RAG versus v0.1.1 and v0.2.0](SELECTIVE_RAG.md) compares sentence-level evidence precision and recall, complete supporting evidence, answer quality and model usage on 500 additional HotpotQA validation questions at three budgets.
- [Adaptive RAG versus v0.1.1](ADAPTIVE_RAG.md) compares complete supporting evidence, answer quality and model usage at three token targets on 100 fresh HotpotQA validation questions.
- Run the offline fixture smoke checks with `uv run python -m benchmarks.run --output benchmark-results/smoke.json`.
- Run the [Flash regression](../docs/FLASH_REGRESSION.md) and [paired OpenAI comparison](OPENAI_FLASH_COMPARISON.md) on the frozen synthetic corpus.
- Use the [downstream QA evaluation](PASSAGE_QUALITY.md) to compare answers from original and pruned inputs.
- Measure local Flash latency with the [latency runner](../docs/RUNTIME_PERFORMANCE.md#repeat-one-workload-with-batch-timings).

The [historical checkout](https://github.com/Azzonith/LessIsWise/tree/b28d61a0cff503daf5f9083ffa61c49e683ba129/benchmarks) contains retired runners and raw reports. The [archived setup notes](https://github.com/Azzonith/LessIsWise/blob/b28d61a0cff503daf5f9083ffa61c49e683ba129/benchmarks/legacy/README.md) cover Decider 4B, llama.cpp, and Jev. The [earlier Flash experiments](https://github.com/Azzonith/LessIsWise/blob/b28d61a0cff503daf5f9083ffa61c49e683ba129/docs/PPLX_FLASH_EVALUATION.md#reproduce) include Flash v1.2 and the GGUF and FP8 trials.
