# Changelog

All notable changes to LessIsWise are documented in this file.

## [0.1.1] - 2026-12-17

- Recheck estimated cost, remaining requests and deadlines before sentence refinement and verification. When a limit prevents refinement, return the validated paragraph result with an explanation in coverage and warnings. Provider failures still follow the configured error policy.
- Preserve information, author-intent and review vetoes through refinement and token fitting. Try restoring shorter budget cuts when a long cut leaves unused space. Report the token count of the actual returned text, including skipped and rolled-back results.
- Enable boilerplate removal by default in `PruningPolicy.cleanup()`. Pass `remove_boilerplate=False` to opt out. Combining thorough checks with paragraph or two-stage granularity now selects verified inline scoring.
- Support a target tokenizer without a price. Configure `liw serve` or `liw web` with `--encoding` or `LESSISWISE_ENCODING`. The API and web demo distinguish measured and estimated budget results.
- Index span boundaries when planning windows, reuse the initial layout during execution and share the decision code between single-pass and two-stage inline pruning.

## [0.1.0] - 2026-12-06

### Highlights
- **Goal-conditioned extractive pruning (`PruningPolicy.for_goal()`)** with built-in `GOALS` presets and continuous per-span keep/drop probabilities.
- **Multi-granularity inline-marked (`<sN>`) Decider protocol** supporting `two_stage` (default for `for_goal()` and the Web UI: global 16K-char paragraph pass → conservative `0.98`-floor sentence refinement), `paragraph` (16K-char RAG fast path), and `sentence` (3.5K-char windows with automatic sentence splitting for oversized single-paragraph walls of text and atomic fenced code blocks).
- **Probability-ranked token budget fitting (`max_output_tokens`)** with configurable `min_keep_probability` safety floor (`1.0` strict budget default).
- **Three Decider backends:**
  - **Perplexity Cloud Decisions** (`PerplexityDecisionsProvider`, `pplx-decider-flash-latest`, `pip install "lessiswise[perplexity]"`)
  - **Local Perplexity Flash v1.3** (`FlashV13IsolatedProvider`) on CUDA and ROCm
  - **OpenAI Decisions & Passages** (`OpenAIDecisionsProvider`, `OpenAIPassageProvider`)
- **Verbatim provenance guarantees:** every kept character is copied verbatim from the original input and indexed by a verified Unicode `source_map`, with explicit `protected_ranges` and fail-safe rollback on provider errors.
- **Interfaces:** sync `Pruner` and concurrent `AsyncPruner`, FastAPI HTTP service (`POST /v1/prune`, `GET /healthz`, optional Prometheus `/metrics`), `liw` CLI, redesigned local Web UI (`liw web`), and runnable examples for RAG, support pipelines, LangChain, and LlamaIndex.
- **Python compatibility:** widened from Python 3.14-only to **Python 3.12+** (`3.12`, `3.13`, `3.14`).
- **Removed legacy `word-v1` mode:** excised experimental word-level pruning from active code, CLI, API, and UI while preserving an archived design note in `docs/WORD_PRUNING.md`.
