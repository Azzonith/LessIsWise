# Current intent and implementation

Updated 2026-12-01.

LessIsWise removes dispensable text and retains the facts, requests and conditions needed to understand or act on the message. The output is assembled from source slices and carries a Unicode source map. The model judges meaning. Python handles boundaries, candidate ranges, explicit protections, budgets and rendering.

## Web UI

The Windows launcher starts one **Perplexity Flash v1.3 · BF16 isolated** process at `http://127.0.0.1:8088`. The local profile selects the checkpoint, ROCm environment and GPU. The runtime uses the fused depthwise convolution and shares the source within each scoring request. Flash recomputes state for a dependent round with a different question set. See the [local setup and controls](../local/README.md#web-ui) and [Flash evaluation](PPLX_FLASH_EVALUATION.md).

| Control | Default | Behavior |
| --- | --- | --- |
| **Passages** | Selected | Score sentences and separable clauses, then check proposed removals. |
| **Passages → words · experimental** | Optional | Apply the passage policy, then score word and pair deletions on the retained text. |
| **Remove routine boilerplate** | On | Remove ancillary material such as generic notices, incidental asides and social filler. Keep actual requests and case details. |
| **Remove contact details** | Off | Remove routine email addresses and phone numbers used for reachability. Keep issue identifiers, required recipients and evidence. |
| **Group paragraphs and lists first** | Off | Route larger and structured blocks through a keep/remove/refine decision. Mixed blocks can be refined by sentence, clause or structured line. |

The UI shows actual removals in **Changes** using the final source map. **Show removals** switches to the cleaned text. The decision inspector reports the model's scores, question slots, evaluation counts and input tokens. See [block-first behavior](BLOCK_FIRST.md) and the [contact policy](CONTACT_DETAILS.md).

## Scoring and limits

- Guarded passage scoring classifies each candidate as substantive, ancillary or contact material. It runs conditional useful-information and author-request checks on proposed deletions. At the default 70% passage cutoff, a deletion also needs useful information below 70% and author intent below 50%.
- The Flash web profile prefers batches of up to 8,192 input tokens for guarded preservation checks. Classification and final review use their standard limits. See the [batch-size comparison](RUNTIME_PERFORMANCE.md#compare-preservation-batch-sizes).
- The document-level question detects wording submitted for review. Changed, nonempty output receives another check for preserved review material. Clause-level checks see the enclosing sentence before and after deletion. Syntax supplies candidate boundaries, including paired quotation and inline markup. Keyword lists do not decide which prose reaches the model.
- Word mode starts with the retained passage output. Flash can rank candidate groups of up to 12 when there are at least 64 proposals and the ranking plan fits the budget. Up to two per group receive exact before/after scoring. The default 90% word cutoff and combined loss checks apply to deletion. Fine-stage limits can return the passage result with a skip reason. See [word scoring](WORD_PRUNING.md).
- The editor shows the 100,000-character submission limit and retains the full paste. Planning checks context, candidate and request budgets before inference. When a limit is reached, the UI identifies the affected stage and shows the original or the available passage result. Flash keeps the input on the machine. Selecting OpenAI Decisions sends the full input to OpenAI on submission. See [input limits](INPUT_LIMITS.md) and [runtime profiling](RUNTIME_PERFORMANCE.md).

## Library and CLI

The packaged local decision backend is Flash v1.3. The FastAPI service exposes `POST /v1/prune` for Flash and OpenAI Decisions. Both share the guarded cleanup policy, candidate builder, question formatter and deletion rules. The CLI provides remote pruning, offline fixture replay and service startup. The browser demo can display full decision details, and HTTP pipeline clients can request decisions with `include_decisions`. [Integration guide](../README.md#integrate-over-http).

The experimental `keep-veto` strategy is available through Python and the experiment endpoint with Flash. The [benchmark index](../benchmarks/README.md) links to the original 4B worker and llama.cpp comparisons. [Keep-veto evaluation](FASTER_PASSAGES.md).

## Evidence

Contract tests guard source mapping, explicit protections, budgets, malformed scores and sync/async execution. Semantic quality and downstream answer preservation are measured separately. The reported timings and retention results describe the named checkpoint, runtime, workload and settings. See [Flash measurements](PPLX_FLASH_EVALUATION.md), [passage quality and downstream QA](../benchmarks/PASSAGE_QUALITY.md), and the [engineering task history](TASKS.md).

The [Flash regression suite](FLASH_REGRESSION.md) replays the active web API and compares required details, filler removal, output size and model work per case. It can export variants for the separate downstream reader.
