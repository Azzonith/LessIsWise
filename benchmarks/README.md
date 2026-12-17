# Benchmarks

- [Selective RAG versus v0.1.1 and v0.2.0](SELECTIVE_RAG.md) compares sentence-level evidence precision and recall, complete supporting evidence, answer quality and model usage on 500 additional HotpotQA validation questions at three budgets.
- [Adaptive RAG versus v0.1.1](ADAPTIVE_RAG.md) compares complete supporting evidence, answer quality and model usage at three token targets on 100 fresh HotpotQA validation questions.
- Run the offline fixture smoke checks with `uv run python -m benchmarks.run --output benchmark-results/smoke.json`.
- Run the [Flash regression](../docs/FLASH_REGRESSION.md) and [paired OpenAI comparison](OPENAI_FLASH_COMPARISON.md) on the frozen synthetic corpus.
- Use the [downstream QA evaluation](PASSAGE_QUALITY.md) to compare answers from original and pruned inputs.
- Measure local Flash latency with the [latency runner](../docs/RUNTIME_PERFORMANCE.md#repeat-one-workload-with-batch-timings).

The [historical checkout](https://github.com/Azzonith/LessIsWise/tree/b28d61a0cff503daf5f9083ffa61c49e683ba129/benchmarks) contains retired runners and raw reports. The [archived setup notes](https://github.com/Azzonith/LessIsWise/blob/b28d61a0cff503daf5f9083ffa61c49e683ba129/benchmarks/legacy/README.md) cover Decider 4B, llama.cpp, and Jev. The [earlier Flash experiments](https://github.com/Azzonith/LessIsWise/blob/b28d61a0cff503daf5f9083ffa61c49e683ba129/docs/PPLX_FLASH_EVALUATION.md#reproduce) include Flash v1.2 and the GGUF and FP8 trials.
