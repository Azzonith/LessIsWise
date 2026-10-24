# Shared native decision scoring

Current recipe: `shared-retention-v2`. See [current state and intent](CURRENT_STATE.md) for the application defaults; [contact history](CONTACT_DETAILS.md) and [legacy staged pruning](STAGED_PRUNING.md) preserve the earlier designs and failures.

## What changed

The earlier adapter submitted separate `/completion` prompts and read the next-token logits at each prompt's end. HTTP batching did not share the document evaluation. Its independent boilerplate and contact phases fixed a category regression at additional inference cost.

The native adapter uses Decider's multi-question format: one shared source context, question/option blocks with answer positions, and exact A–Z option logits at those positions. It never inserts answer letters or generates text. The worker marks requested positions in `llama_batch.logits`, calls `llama_decode`, and reads `llama_get_logits_ith` at each position. Category readouts from one distribution share an answer slot. Temperatures remain the existing publisher-derived settings: 2.098 for Choice and 2.795 for binary readouts on 4B. No pruning-specific calibration is claimed.

Sources: [Decider GGUF model card](https://huggingface.co/Mapika/decider-4b-GGUF), [upstream GGUF readout](https://github.com/Mapika/decider/blob/main/decider/engine_gguf.py), [pinned llama.cpp header](https://github.com/ggml-org/llama.cpp/blob/b11669/include/llama.h).

## Policy and execution

1. Syntactically split sentences/lines. Caller-protected passages cannot be deleted.
2. Jointly score case information, redundant communication preambles, ancillary material, and supplied wording requested for review. The role set stays at four with contact cleanup on or off. Contact-only information belongs to the ancillary role when its removal is enabled. Mixed issue/contact statements remain case information. Ordinary operational requests and priority remain case information.
3. A document-level review-intent question shares that scoring batch. At a yes score of at least 0.5, preserve the complete document, including supplied notices and contacts. This intentionally under-compresses documents containing review tasks rather than risking their source material.
4. Otherwise remove only a winning enabled removable role above 0.7. No sum of weak deletion reasons is used. With boilerplate disabled, preambles/notices remain; with contact cleanup disabled, requester contact values remain.
5. In optional word mode, rebuild word/pair candidates on the retained text, using unchanged fine cutoffs of preservation >0.9 and each loss vote <0.1. Source plus compact exact edit metadata is shared across a batch; actual policy instructions remain in each question. Combined-edit checks remain conditional on proposed word edits.
6. Changed nonempty output gets a separate final supplied-material check. Failures restore the original. Compose source maps and enforce exact caller protections.

The fast path normally has one passage evaluation plus one final check. The review-intent guard adds one answer slot to the first phase, not a PII phase or another normal short-document evaluation. Longer inputs and word mode may require several batches. A logical evaluation is one native sequence scoring request; the GPU may process that sequence in several internal microbatches. Additional questions and their prompt tokens still cost work.

Passage state contains the original message once. Word proposals use exact replacement hunks with Unicode offsets, the replaced source substring, and replacement text; they are not approximate summaries. A single combined review includes the actual edited message. Readable original text and explicit questions are important: initial probes that moved preservation instructions into JSON source metadata produced wrong decisions and were rejected. We retain trusted instructions in their questions.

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

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/native-server.ps1
.\.venv\Scripts\python.exe -m lesswise prune input.txt --provider local --local-profile local/decider-4b-shared-profile.json --policy-profile model-v1 --shared-scoring --remove-boilerplate --remove-contact-details --max-requests 128 --deadline 180
```

`scripts/web-ui.ps1` starts the registered shared worker automatically. Stop it with `scripts/native-server.ps1 -Action Stop`; the launcher verifies the saved PID, executable, profile, and process creation time before controlling it.

The worker binds only 127.0.0.1:8090, rejects browser origins, validates model identity, question/slot limits and probability schemas, and never truncates an overlong prompt silently. It permits one evaluation at a time and reports busy requests. GPU execution cannot be interrupted mid-kernel; client deadlines still bound waiting and failures retain the input. Native text/HTTP request bodies are not logged.

The current context is 32,768 tokens with at most 256 requested output slots. Provider planning also enforces a 256 scalar-readout limit and a conservative context estimate. Questions can be split into batches before the exact worker token check. There is no cross-request KV reuse in this implementation.

## Accounting and evidence

Usage records include actual model input tokens, zero generated output tokens, logical model evaluations, and decision slots. The UI distinguishes these from legacy completion-prompt counts. The final check and word batches are included, not hidden behind one HTTP request. Price/target-token savings remain unconfigured unless the caller supplies a target scenario.

The paired warm comparison is recorded in [runtime results](../benchmarks/results/shared-runtime-v2.json). It compares the same local checkpoint and text, both passage and word modes, alternating backend order over three repeats. The private input is not stored; this variant includes its terminal newline (360 characters). Output hashes and source maps are checked. This is one previously known example, not a general throughput or semantic-quality estimate.

| Mode | Legacy median | Shared median | Legacy / shared input tokens |
| --- | ---: | ---: | ---: |
| Passages | 2.74 s | 0.72 s | 7,563 / 2,956 |
| Passages → words | 10.69 s | 4.29 s | 27,017 / 17,932 |

All twelve runs produced the same 129-character output. Shared passage mode used two evaluations: nine initial slots (eight passages plus the document review guard) and one final-check slot. Shared word mode used four evaluations on this example, including two fine batches. These comparisons hold mode fixed; the larger change from old word mode to the new fast default also disables optional word scoring and must not be attributed entirely to the backend.

Earlier [v1 runtime results](../benchmarks/results/shared-runtime-v1.json) preceded the document review guard. A fresh eight-case smoke run exposed one supplied-footer review loss in [v1 results](../benchmarks/results/shared-fresh-smoke-v1.json). The guard was then added; those cases became regression evidence. Earlier raw reports remain intact. The original three-action prompt and instruction-lifting probes were also rejected for poor retention; the active joint recipe retains the established four-role distinctions and merges only redundant contact information into ancillary material.

Current reports: [contact scope](../benchmarks/results/shared-contact-v2.json), [footer scope](../benchmarks/results/shared-footer-v2.json), [mixed content](../benchmarks/results/shared-mixed-v2.json), [priority/negation regressions](../benchmarks/results/shared-regression-v2.json), [review-guard regression](../benchmarks/results/shared-fresh-smoke-v2.json), and [checkbox independence](../benchmarks/results/shared-policy-grid-v2.json). The 38 examples across the first five sets were run in both modes: no labelled required fragments were missing in the final 76 runs. These are developer-authored development/regression sets, not held-out proof of safety. Some ancillary passages remain, and detected review tasks retain unrelated boilerplate too. Representative real-data and downstream-answer evaluation are still required.
