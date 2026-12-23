# Changelog

All notable changes to LessIsWise are documented in this file.

## [0.6.0] - 2026-12-23

- Stop after first-pass selection when the result fits or the target is unset. Preserve direct sentence scoring for single prose blocks.
- Recover related context within a source. Keep explicit dependencies together and let weaker links split under budget pressure. Report `dependency_kind` for linked units.
- Rank distinct passages by keep probability, break ties using source and goal coverage, and refill space after checking the rendered token count. Request finer scores only for competing prose on overflow.
- Limit clause extraction to confident prose with a clear goal match. Preserve ambiguous passages, report overruns and retain original offsets and score provenance.
- Add an [independent comparison with v0.5.0](benchmarks/HOLDOUT.md) across 1,760 fresh inputs in 11 domains. Goal-directed pruning used 6.0% to 29.5% fewer inference calls. At a 25% token budget it lost all labeled evidence on 134 inputs, up from 120.

## [0.5.0] - 2026-12-20

- Unified is the only public pruning engine. This breaking change removes the policy factories, algorithm selectors and CLI profile flags. Pass a goal per call or omit it for cleanup.
- Rank sources globally, score a single prose block directly, and limit additional sentence checks to mixed prose or budget overflow. Source details move to `coverage.selection`.
- Preserve a nonempty selection when fitting would otherwise erase all useful text. Report genuine overruns for indivisible records.
- Add a paired [11-domain study](benchmarks/UNIFIED.md) against the isolated v0.4.0 package and a standalone interactive comparison.

## [0.4.0] - 2026-12-19

- Keep `two_stage` as the default. The following changes apply only to opt-in Evidence mode.
- Batch risky cuts and skip extra checks on low-risk optional deletions. Keep required checks for overflow and thorough mode. Report `low_risk_cuts` in the audit.
- Replace whole-paragraph fallback with selective preservation. Use a graph of title references and sentence scores to protect evidence chains and both sides of comparisons.
- Keep v0.3.0 title-and-opening recovery. Targeted sentence recovery remains a benchmark experiment.
- Add regression tests and a [paired evaluation of v0.4.0 and individual changes](benchmarks/EVIDENCE_V04.md).

## [0.3.0] - 2026-12-18

- Make the output token target optional for all three RAG modes. Keep the two-source minimum before refinement. Without a target, adaptive stops after paragraph selection, selective checks mixed paragraphs and evidence still verifies cuts and recovers sources. See the [unlimited comparison against two-stage pruning](benchmarks/UNLIMITED_RAG.md).
- Add opt-in `granularity="evidence"` to Python, HTTP, the CLI and the web demo. The default goal policy remains `two_stage`.
- Preserve titles, opening sentences and explicit cross-source links during refinement. Check shorter passages with at least two body sentences and keep degree abbreviations such as `Ph.D.` together in this mode.
- Verify proposed sentence removals for direct evidence, bridge facts and dependencies. Include those scores in budget ranking and preserve vetoes when the cap is tight. Recover relevant missing titles and opening sentences within any supplied token target.
- Report checks, vetoes and source recovery. Add regression tests and a [1,000-question comparison with adaptive and selective pruning](benchmarks/EVIDENCE_RAG.md), including losses and recoveries of individual supporting facts.

## [0.2.1] - 2026-12-17

- Add two opt-in modes for multi-hop RAG in Python, HTTP, the CLI and the web demo. The default goal policy remains `two_stage`.
- Use `granularity="adaptive"` to keep representatives of the top two distinct scored sources by default. It runs sentence refinement only when the selected paragraphs exceed the token target.
- Use experimental `granularity="selective"` to check long or less certain paragraphs even when they fit. This optional pass preserves rescued and protected paragraphs, requires a confident kept sentence in each paragraph it trims and restores the paragraph selection if the token count grows.
- Add `prepare_rag_context`, per-call `source_ids` and configurable `min_sources`. The source minimum applies before refinement and budget fitting. The audit reports the refinement trigger, targeted paragraphs, restored sources and any later source losses.
- Add regression tests, an [adaptive pruning evaluation](benchmarks/ADAPTIVE_RAG.md) and a [500-question benchmark](benchmarks/SELECTIVE_RAG.md) comparing evidence precision, recall, reader quality and model usage against v0.1.1 and the unreleased v0.2.0 snapshot.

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
