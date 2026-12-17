# End-to-End HotpotQA Downstream QA Benchmark

Measured on **2026-12-06** across the first **50 validation examples** of the public **HotpotQA distractor** dataset (`hotpotqa/hotpot_qa`, `distractor` config, `validation` split — 315K chars total, 10 Wikipedia articles per multi-hop question: 2 gold + 8 distractors).

## Setup

- **Pruner:** Live **Perplexity Cloud Decisions Flash** (`pplx-decider-flash-latest` via `PerplexityDecisionsProvider`, \$0.01/1M input tokens, \$0 output) with goal `"Keep only facts needed to answer this question: <question>"`.
- **Competitor baseline:** **LLMLingua-2** (`microsoft/llmlingua-2-xlm-roberta-large-meetingbank`, `rate=0.25`, CPU).
- **Downstream QA reader:** Fixed local generative reader **Qwen3.5-4B** (`Qwen3.5-4B-Q4_K_M.gguf` via `llama.cpp b11669` Vulkan0 on RX 9070 XT, `temperature=0`, `seed=42`, `enable_thinking=False`, `cache_prompt=False`, JSON-schema `{"answer": "..."}`).
- **Metrics:** Official SQuAD/HotpotQA normalized **Exact Match (EM)** and **Token F1**, exact reader `prompt_tokens` from `llama-server`, median latency, and actual billed Perplexity Cloud input tokens.

## Results (50 Real Multi-Hop RAG Queries)

| Variant | Reader Prompt Tokens | Token Cut | Downstream EM | Downstream F1 | Reader Median | Pruner Median | Estimated Total | Pruner Cost (50 q) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Unpruned** *(baseline)* | 80,231 (1,605/q) | — | 66.0% (33/50) | 74.27% | 583.3 ms | 0 ms | 583.3 ms | \$0.00 |
| **LessIsWise `paragraph`** *(Perplexity Cloud)* | **18,506** (370/q) | **-76.9%** | **66.0% (33/50)** | **76.34% (+2.07)** | **292.9 ms** | **162.9 ms** | **455.8 ms (-22%)** | **\$0.00097** |
| **LessIsWise `two_stage`** *(Perplexity Cloud)* | **13,628** (273/q) | **-83.0%** | 62.0% (31/50) | **75.00% (+0.73)** | **267.3 ms** | 300.9 ms | **568.2 ms (-3%)** | **\$0.00131** |
| **LLMLingua-2** (`rate=0.25`, CPU) | 25,630 (513/q) | -68.1% | 26.0% (13/50) | 38.34% (-35.93) | 340.7 ms | 1,558 ms | 1,899 ms (+226%) | local CPU |

Total latency estimates sum the separate component medians. The paired per-query timings needed to compute the median of total latency are unavailable in this release report.

### Span Retention & Local Flash Parity (same 50 queries)

| Mode | Provider | Char Cut | Extractive Answer Span Recall | Verbatim Supporting-Fact Recall | Model Input Tokens | Amp |
|---|---|---:|---:|---:|---:|---:|
| `paragraph` (16K) | Perplexity Cloud Flash | 83.34% | **40/41 (97.6%)** | **117/122 (95.9%)** | 96,659 | 1.23× |
| `paragraph` (16K) | Local Flash v1.3 (RX 9070 XT) | 83.50% | **40/41 (97.6%)** | **117/122 (95.9%)** | 96,660 | 1.23× |
| `two_stage` (0.98 S2) | [Local Flash v1.3](../docs/CURRENT_STATE.md) | 90.0% | **40/41 (97.6%)** | 113/122 (92.6%) | — | 1.66× |
| `two_stage` (0.98 S2) | Perplexity Cloud Flash | 90.05% | **40/41 (97.6%)** | 109/122 (89.3%) | 131,295 | 1.67× |

## Key Takeaways

1. **Higher downstream accuracy than unpruned:** Removing 8 distractor Wikipedia articles with `LessIsWise paragraph` matched EM (**66.0%**) and improved F1 by **+2.07 points** (**76.34% vs 74.27%**) while cutting **76.9%** of downstream reader tokens. `two_stage` also beat unpruned F1 (**75.00%**) at **-83.0%** tokens.
2. **Estimated latency:** Even over the public internet, Perplexity Cloud Flash (`163 ms`) + pruned reader (`293 ms`) = **456 ms** vs **583 ms** unpruned (**22% lower estimated latency**).
3. **10–190× cost ROI single-shot:** Pruning all 50 queries cost **\$0.00097** (saving 61,725 downstream prompt tokens — a **\$0.185** saving against a \$3/1M downstream model, or **\$0.031** against a \$0.50/1M model).
4. **Query-conditioned verbatim pruning vs token dropping:** At 68% token reduction, query-agnostic LLMLingua-2 dropped downstream EM from 66% to **26%** (-40 points) and F1 from 74.3% to **38.3%** (-36 points).
