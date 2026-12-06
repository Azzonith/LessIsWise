# Archived Idea: Word-Level Pruning (`word-v1`)

> **Status:** Removed from active code, CLI, API, and Web UI prior to release. Kept as a brief design note for potential future exploration.

## What was explored

Earlier prototypes included an experimental two-stage `Passages → words` mode (`profile="word-v1"`, `mode="words"`). After removing whole ancillary passages, it proposed single-word and adjacent-pair deletions across the surviving text, scored each candidate in context with a Decider model, and ran multi-predicate combined-edit reviews (checking overall information, subjects, values, constraints, and relations) before committing accepted edits.

## Why it was removed

1. **Cost vs. marginal gain:** Scoring individual word and pair deletion proposals required 10–30× more model input tokens and latency than passage-level pruning while typically adding only ~5–8% extra character reduction on top of passage/clause cleanup.
2. **Higher semantic fragility:** Even with strict cutoffs (`0.9` / `0.1`) and combined-edit checks, word deletion occasionally dropped load-bearing modifiers, articles, negations, or subtle qualifiers (`delete the backup` → `delete backup`, `only`, `except`).
3. **Superseded by verbatim passage pruning:** Inline-marked `<sN>` Decider scoring with `two_stage` / `paragraph` / `sentence` granularity and probability-ranked `max_output_tokens` budget fitting delivers 75–90%+ compression on noisy inputs and multi-doc RAG contexts in ~70–300 ms while preserving complete, grammatical, verbatim source sentences.

## What would make it viable in the future

Word-level compression would only be worth revisiting if a dedicated token-level tagging pass (scoring all token spans in a single forward pass rather than per-candidate prompt evaluations) became available on a Decider-class model with calibrated span-deletion probabilities and strict grammatical/negation preservation.

Historical implementation and benchmark artifacts remain accessible in git history (prior to removal on `main`, and in [benchmarks/results/](../benchmarks/results/)).
