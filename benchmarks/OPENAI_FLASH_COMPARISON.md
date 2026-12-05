# OpenAI Decisions and Flash regression comparison

Run on 2026-12-05 on LessIsWise `0.1.0a1`, with the shared policy changes based on `b28d61a`. Both backends processed the same 128 guarded Passage cases and ran experimental word pruning on the same 54-case subset. All 182 pairs completed, and every source map validated. [Paired results](results/openai-flash-shared-regression-v1.json) · [Run instructions](../docs/FLASH_REGRESSION.md#compare-with-openai-decisions).

| Metric | Passages Flash | Passages OpenAI | Words Flash | Words OpenAI |
| --- | ---: | ---: | ---: | ---: |
| Cases pruned | 77 / 128 | 76 / 128 | 43 / 54 | 21 / 54 |
| Required fragments missing | 1 | 0 | 6 | 0 |
| Cases with a retention miss | 1 | 0 | 4 | 0 |
| Mandatory removal labels missed | 1 | 3 | 0 | 0 |
| Labeled filler words removed | 654 / 722 | 604 / 722 | 175 / 199 | 169 / 199 |
| Total character reduction | 21.1% | 19.1% | 26.4% | 21.2% |
| Median cleanup latency | 0.220 s | 0.597 s | 0.872 s | 1.117 s |
| p95 cleanup latency | 0.353 s | 1.044 s | 1.477 s | 1.748 s |

Both models preserved every fragment marked for exact retention. OpenAI preserved all required labels in both modes. Its word stage changed two of its 54 paired Passage outputs and removed one additional labeled filler word across those cases.

## Effect of aligning the policy

The earlier run used different cleanup recipes. With the Flash recipe, OpenAI went from removing 225 to 604 labeled filler words in Passages, and from 151 to 169 in experimental word mode. Flash produced identical cleaned text and source maps on all 182 cases across the two runs. [Earlier run](results/openai-flash-regression-v1.json).

## Setup and usage

Both runs used the browser demo's `/api/clean` route with `shared-span-actions-v3` and `delimited-source-clauses-v2`, a 0.70 passage threshold, a 0.90 word threshold, boilerplate removal enabled, and contact removal set by each case. They shared the question formatter and the rules for candidate generation, ranking, guards, and deletion. Later stages used the text retained by each model. Flash used Perplexity Flash v1.3 BF16 isolated on the Radeon RX 9070 XT with ROCm 10.2.0. OpenAI used live `gpt-6-luna` through Decisions.

The OpenAI API reported **494 measured requests and 669,147 input tokens**, with zero cache reads and writes. The estimated standard-rate charge is **$0.0669 USD**, excluding warm-ups. [OpenAI Decisions pricing](https://developers.openai.com/api/docs/guides/decisions#pricing-and-availability).

Retention is measured against literal labels on the synthetic corpus. The latency figures are from one warmed, sequential run per backend and include the provider round trips. The comparison records local and remote token counts separately.
