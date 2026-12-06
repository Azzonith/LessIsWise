# Current intent and implementation

Updated 2026-12-06.

LessIsWise removes dispensable text and retains the facts, requests and conditions needed to understand or act on the message. The output is assembled from source slices and carries a Unicode source map. The model judges meaning. Python handles boundaries, candidate ranges, explicit protections, budgets and rendering.

## Web UI

The Windows launcher starts one **Perplexity Flash v1.3 · BF16 isolated** process at `http://127.0.0.1:8088`. The local profile selects the checkpoint, ROCm environment and GPU. The runtime uses the fused depthwise convolution and shares the source within each scoring request. Flash recomputes state for a dependent round with a different question set. See the [local setup and controls](../local/README.md#web-ui) and [Flash evaluation](PPLX_FLASH_EVALUATION.md).

| Control | Default | Behavior |
| --- | --- | --- |
| **Passages** | Selected | Flash scores spans in one pass. OpenAI selects passage IDs in one Responses request. Both keep a mixed sentence whole. |
| **Thorough checks** | Off | Verify proposed cuts, allow checked clause deletions, and check supplied wording after editing. |
| **Passages → words · experimental** | Optional | Apply the passage policy, then score word and pair deletions on the retained text. |
| **Remove routine boilerplate** | On | Remove ancillary material such as generic notices, incidental asides and social filler. Keep actual requests and case details. |
| **Remove contact details** | Off | Remove routine email addresses and phone numbers used for reachability. Keep issue identifiers, required recipients and evidence. |
| **Group paragraphs and lists first** | Off | Route larger and structured blocks through a keep/remove/refine decision. Mixed blocks can be refined by sentence, clause or structured line. |

The UI shows actual removals in **Changes** using the final source map. **Show removals** switches to the cleaned text. The decision inspector reports the model's scores, question slots, evaluation counts and input tokens. See [block-first behavior](BLOCK_FIRST.md) and the [contact policy](CONTACT_DETAILS.md).

## Scoring and limits

- **Inline-marked Decider default (`inline`):** Flash v1.3 and OpenAI Decisions place a compact rubric once in `state`, wrap eligible sentence spans in `<s1>...</s1>`, and evaluate bare-option choice questions (`keep` / `drop` / `contact` in `preserve_facts`, or `keep` / `drop` in `task_focused`) with a `0.55` default cutoff. On the 128-case frozen Flash regression suite, this achieved **0 required/exact misses**, **643/722 filler words removed**, **50,090 total tokens**, and **69 ms median / 79 ms p95** (down from 168,175 tokens and 191 ms median in legacy `guarded`).
- **Automatic long-document windowing:** Inputs exceeding `window_chars` (default `3,500`) split on paragraph boundaries (never splitting fenced code blocks) into disjoint owned windows with 1-paragraph read-only untagged overlap context. Flash evaluates windows sequentially (~2.7 s for 28,000 chars, ~2.9–3.1× token amplification); `AsyncPruner` runs remote OpenAI Decisions windows concurrently up to `max_concurrency=8`. Unassessed windows (if any single unit exceeds context) are retained verbatim and reported in `provenance["coverage"]`.
- **Goal-conditioned & budget-ranked pruning:** Supplying `goal="..."` with `mode="task_focused"` (or `"goal"` on `POST /v1/prune`) retains only spans relevant to the goal (treating fenced code blocks as atomic eligible units). Supplying `max_output_tokens` uses binary search over the Decider's `keep` probabilities to drop the lowest-value spans first until the target token budget is met, while honoring `min_keep_probability` (default `0.85`) as a safety floor.
- **Thorough checks and legacy strategies:** `thorough=True` on `preserve_facts` runs clause-level `guarded` checks plus final supplied-material review; `thorough=True` on `inline` (`verify_removals=True`, used automatically with `task_focused` or `max_output_tokens`) runs compact preservation guards only on proposed deletions against the same marked window state. Regular OpenAI Passages (`OpenAIPassageProvider`) uses one Responses request when no `goal`, `max_output_tokens`, or `thorough` check is requested. Legacy `block-first`, `keep-veto`, and experimental `word-v1` remain available explicitly.

## Library and CLI

The packaged local decision backend is Flash v1.3. The FastAPI service exposes `POST /v1/prune` for Flash and OpenAI. Both share candidate boundaries, caller protections and source rendering. Use `OpenAIPassageProvider` for regular OpenAI cleanup. In Python, use `OpenAIDecisionsProvider` with `PruningPolicy.cleanup(thorough=True)` for the extra checks. Set `"thorough": true` over HTTP. The CLI provides Decisions scoring, offline fixture replay and service startup. The browser demo can display decision details, and HTTP pipeline clients can request decisions with `include_decisions`. [Integration guide](../README.md#integrate-over-http).

The experimental `keep-veto` strategy is available through Python and the experiment endpoint with Flash. The [benchmark index](../benchmarks/README.md) links to the original 4B worker and llama.cpp comparisons. [Keep-veto evaluation](FASTER_PASSAGES.md).

## Evidence

Contract tests guard source mapping, explicit protections, budgets, malformed scores and sync/async execution. Semantic quality and downstream answer preservation are measured separately. The reported timings and retention results describe the named checkpoint, runtime, workload and settings. See [Flash measurements](PPLX_FLASH_EVALUATION.md), [passage quality and downstream QA](../benchmarks/PASSAGE_QUALITY.md), and the [engineering task history](TASKS.md).

The [Flash regression suite](FLASH_REGRESSION.md) replays the active web API and compares required details, filler removal, output size and model work per case. It can export variants for the separate downstream reader.
