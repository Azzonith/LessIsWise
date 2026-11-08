# Shared native decision scoring

The optional **Passages · faster** strategy uses the same native runtime with `shared-keep-loss-veto-v1` questions and reference-aware clauses. It is selectable in the UI or with `--passage-strategy keep-veto`. The default guarded schedule described below remains available. See [faster passage scoring](FASTER_PASSAGES.md) for the algorithm, validation and limitations.

Updated 2026-10-25. Current staged recipe: `shared-span-actions-v3`; span boundaries: `english-source-clauses-v1`. V3 refines only the contextual information question; readout shapes, thresholds, and role/request/review questions retain v2 definitions. Execution now uses `role-then-candidate-guards-v1`: role scoring first, preservation checks only for possible removals. See [passage quality and downstream QA](../benchmarks/PASSAGE_QUALITY.md), [span actions](SPAN_ACTIONS.md), and [longer-input planning](INCIDENTAL_CONTENT.md). Four-role aggregation and parent-wide clause guards in older reports are historical.

## What changed

The earlier adapter submitted separate `/completion` prompts and read the next-token logits at each prompt's end. HTTP batching did not share the document evaluation. Its independent boilerplate and contact phases fixed a category regression at additional inference cost.

The native adapter prefills a readable document prefix once per scoring request. It forks sequence 0's memory into isolated question sequences, then evaluates groups of up to eight questions. Every branch has the same unnumbered `Question` / `Options` / `Answer: (` format. A branch attends to the document and its own question, never earlier unanswered questions. The previous single causal sequence contaminated later scores and has been replaced; the protocol marker is now `native-slots-isolated-b11669`.

The worker uses `llama_memory_seq_cp` / `llama_memory_seq_rm`, unified KV memory, and separate sequence IDs. It marks requested positions in `llama_batch.logits`, calls `llama_decode`, and reads exact A–Z option logits through `llama_get_logits_ith`. It never generates or inserts answer letters. Category readouts from one distribution share an answer slot. Temperatures remain 2.098 for Choice and 2.795 for binary readouts on 4B; these are not pruning-specific calibration.

Eight is the current default concurrency, configurable through `server.parallel_questions` (1–32, capped by request slots). The [8/16/32 comparison](NATIVE_GROUPS.md) found larger groups slower and more memory-intensive on both tested inputs. Keep eight unless a new paired measurement supports a change. Worker `/props` and native timing diagnostics identify the actual setting; it does not increase context capacity.

Sources: [Decider GGUF model card](https://huggingface.co/Mapika/decider-4b-GGUF), [upstream GGUF readout](https://github.com/Mapika/decider/blob/main/decider/engine_gguf.py), [pinned llama.cpp header](https://github.com/ggml-org/llama.cpp/blob/b11669/include/llama.h).

## Policy and execution

1. Syntactically split sentences/lines and separable English clauses. Caller-protected passages cannot be deleted. Structured fields, dependent constructions, quotes, and some coordinated clauses stay together.
2. Classify each selected span into substantive content, ancillary material, or redundant requester contacts. These three readouts share one slot. Sum probabilities of categories enabled for removal; disabled categories cannot authorize deletion. Only when the enabled removal probability exceeds the cutoff, ask the unchanged useful-information question and request-function classification for that same span in a subsequent request. A role-kept span needs neither check; missing checks cannot authorize deletion. The latter distinguishes actual substantive requests from routine reachability/footer instructions and non-requests. No useful neighbouring clause protects an entire parent sentence. Questions place instructions before the explicit selected span consistently.
3. A document-level review-intent question shares the first request. At a yes score of at least 0.5, preserve the complete document, including supplied notices and contacts. This intentionally under-compresses review tasks.
4. Otherwise require removal above the passage cutoff (default 0.7), useful information below `passage_information_threshold` (default 0.7), and actual request below 0.5. Keep substantive secondary requests and potentially useful context. Render accepted clauses from original slices with appropriate original separators and terminal punctuation. With a cleanup flag disabled, its material is instructed to remain.
5. In optional word mode, rebuild word/pair candidates on the retained text. One categorical distribution per edit distinguishes dispensable wording, substantive content, and review material. Default candidate cutoffs are deletion >0.9, other roles <0.1. Questions include exact containing-line before/after excerpts and the full shared source. Combined proposed changes receive a general preservation check at the same cutoffs, plus separate subject/value/constraint/relation checks requiring loss <0.5. There is no review request when no word edit is proposed. [Word pruning](WORD_PRUNING.md) describes the policy and evaluation.
6. Changed nonempty output gets a separate final supplied-material check. Failures restore the original. Compose source maps and enforce exact caller protections.

The fast path first scores passage roles and document review intent. If deletion is possible, a second round scores information/request checks only for those candidates. Changed nonempty output then gets the final check. An unchanged or document-review-protected message can finish after the role round. Each round may split into multiple requests to fit budgets. Each request uses one prefix decode plus one decode per group of up to eight isolated questions. The UI reports these native decode batches separately from HTTP attempts and question slots. GPU internal microbatches are not counted as separate calls. The document guard adds a question, not a separate PII phase. Additional questions and prompt tokens still cost work.

Passage state contains the original message once. Word proposals are represented internally by exact replacement hunks. The native adapter derives exact containing-line excerpts from those hunks, including multi-line edits, and puts the before/after pair beside each decision question. This avoids requiring character-offset reconstruction. It repeats local excerpts while sharing the full original. A single combined review includes the complete actual edited message. Readable text and explicit questions are important: initial probes that moved preservation instructions into JSON metadata produced wrong decisions and were rejected.

## Runtime and API

The optional `local` dependency remains HTTPX. No Torch, compiler, new weights, or llama-cpp-python installation is required. The worker calls the already installed Windows x64 b11669 DLL through a deliberately pinned ctypes ABI. Its model/context structs match that header. This binding refuses other runtime versions. A dedicated process owns the native model, keeping DLL failures separate from the UI process.

```python
from lesswise import Pruner, PruningPolicy
from lesswise.providers import NativeSlotsProvider

provider = NativeSlotsProvider.from_profile("local/decider-4b-shared-profile.json")
policy = PruningPolicy.model_driven(
    shared_scoring=True,
    remove_boilerplate=True,
    remove_contact_details=True,
)
with Pruner(provider, policy=policy) as cleaner:
    result = cleaner.prune(text)
```

Use `PruningPolicy.word_pruning(shared_scoring=True, ...)` for optional fine compression. Construction and planning are offline; native model loading occurs only in the separately started worker.

The web UI accepts `passage_threshold` and `word_threshold` in `POST /api/clean`, each a finite number from 0.5 to 1, defaulting to 0.7 and 0.9. Invalid types/values are rejected before model access. Word loss is the complement of the selected word threshold; the additional dimension-review limit remains separate at 0.5. Responses include effective thresholds and the decision audit. Sliders change the next run; they do not rescore already displayed output. Library callers can independently set `delete_threshold`, `word_delete_threshold`, `word_retain_threshold`, and `word_review_loss_threshold`.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/native-server.ps1
.\.venv\Scripts\python.exe -m lesswise prune input.txt --provider local --local-profile local/decider-4b-shared-profile.json --policy-profile model-v1 --shared-scoring --remove-boilerplate --remove-contact-details --max-requests 128 --deadline 180
```

`scripts/web-ui.ps1` starts the registered shared worker automatically. Stop it with `scripts/native-server.ps1 -Action Stop`; the launcher verifies the saved PID, executable, profile, and process creation time before controlling it.

The worker binds only 127.0.0.1:8090, rejects browser origins, validates model identity, question/slot limits and probability schemas, and never truncates an overlong prompt silently. It permits one evaluation at a time and reports busy requests. GPU execution cannot be interrupted mid-kernel; client deadlines still bound waiting and failures retain the input. Native text/HTTP request bodies are not logged.

The current context budget is 32,768 tokens with at most 256 question slots per request. Provider planning also enforces a 256 scalar-readout limit and a conservative context estimate. The worker checks the actual prefix-plus-all-suffix token count before inference and rejects overflow. Questions can be split into requests before that exact check. Prefix reuse is within a request; there is no cross-request KV cache.

[Input limits](INPUT_LIMITS.md) records all editor, planning, runtime, and candidate limits. Batching splits questions while retaining the full document; automatic long-document chunking is not implemented. [Runtime profiling](RUNTIME_PERFORMANCE.md) records the current bottleneck and measurements. Worker responses now include source-free `timings` diagnostics for native calls and token counts; the library's usage contract is unchanged.

## Accounting and evidence

Usage records include actual model input tokens (prefix once plus all question suffixes), zero generated output tokens, native decode batches in `model_evaluations`, and isolated question slots. The final check and word requests are included. Price/target-token savings remain unconfigured unless the caller supplies a target scenario. See [current evidence](SPAN_ACTIONS.md); timings below describe the superseded causal-sequence implementation.

The paired warm comparison is recorded in [runtime results](../benchmarks/results/shared-runtime-v2.json). It compares the same local checkpoint and text, both passage and word modes, alternating backend order over three repeats. The private input is not stored; this variant includes its terminal newline (360 characters). Output hashes and source maps are checked. This is one previously known example, not a general throughput or semantic-quality estimate.

These paired timings describe the earlier v2 word recipe. The v3 word classifier, excerpts, and review gates change its output and workload; the table is retained as historical evidence, not a new v3 performance claim.

| Mode | Legacy median | Shared median | Legacy / shared input tokens |
| --- | ---: | ---: | ---: |
| Passages | 2.74 s | 0.72 s | 7,563 / 2,956 |
| Passages → words | 10.69 s | 4.29 s | 27,017 / 17,932 |

All twelve runs produced the same 129-character output. Shared passage mode used two evaluations: nine initial slots (eight passages plus the document review guard) and one final-check slot. Shared word mode used four evaluations on this example, including two fine batches. These comparisons hold mode fixed; the larger change from old word mode to the new fast default also disables optional word scoring and must not be attributed entirely to the backend.

Earlier [v1 runtime results](../benchmarks/results/shared-runtime-v1.json) preceded the document review guard. A fresh eight-case smoke run exposed one supplied-footer review loss in [v1 results](../benchmarks/results/shared-fresh-smoke-v1.json). The guard was then added; those cases became regression evidence. Earlier raw reports remain intact. The previous four-role and instruction-lifting experiments are also historical; the current span-action recipe is described above.

Historical reports: [contact scope](../benchmarks/results/shared-contact-v2.json), [footer scope](../benchmarks/results/shared-footer-v2.json), [mixed content](../benchmarks/results/shared-mixed-v2.json), [priority/negation regressions](../benchmarks/results/shared-regression-v2.json), [review-guard regression](../benchmarks/results/shared-fresh-smoke-v2.json), and [checkbox independence](../benchmarks/results/shared-policy-grid-v2.json). The 38 examples across the first five sets were run in both modes: no labelled required fragments were missing in those 76 runs. These are developer-authored development/regression sets, not held-out proof of safety. Some ancillary passages remained, and detected review tasks retained unrelated boilerplate too. Current evidence and misses are in [span actions](SPAN_ACTIONS.md).
