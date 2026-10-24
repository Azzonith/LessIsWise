# Current intent and implementation

Updated 2026-10-24. This page describes the active application. Earlier design scopes and raw experiment reports are retained as history.

## Intent

LessWise extracts expendable text while retaining the facts needed to understand or act on a message. Output is copied from the source and remains traceable by Unicode source ranges. It is not a paraphraser. The decision model supplies semantic judgments; Python handles boundaries, budgets, protected ranges, validation, and rendering. The active path has no semantic regex or keyword gates.

Optional contact cleanup removes redundant requester email/phone information assumed to be held in ticket metadata. It must retain addresses, numbers, names, and relationships that carry issue information or required actions. This is a compression policy, not exhaustive PII anonymization. Metadata integration itself is not implemented.

## Active default

- Python 3.14; Decider 4B v3 Q4_K_M, the same pinned decision checkpoint already installed.
- **Decider 4B · shared scoring**, served on loopback port 8090 by a native worker using the existing llama.cpp b11669 DLL and Vulkan GPU.
- **Passages · fast** is the UI default. All enabled cleanup policies share one passage scoring phase. There is no separate contact phase.
- Multiple answer positions are read from a single native sequence evaluation per batch. This is not merely a batch of independent completion prompts.
- Four stable roles are used across policy toggles. Redundant contacts join the ancillary category when enabled; they do not add a fifth competing class.
- A document review-intent question shares the passage evaluation. Detected wording-review tasks retain the entire source conservatively.
- Changed nonempty output also receives the existing final supplied-material check. Thus the normal short-message fast path uses two evaluations, not one end-to-end evaluation.
- Optional word/pair compression retains the existing conservative checks and uses the shared readout backend. It costs additional evaluations and can still make semantic mistakes.

The legacy 4B and 0.8B adapters remain in the model selector for comparison. The Python/CLI default policy remains explicit and conservative; opt into the native policy with `shared_scoring=True` or `--shared-scoring` and the shared model profile.

## Verification and limits

[Shared scoring](SHARED_SCORING.md) describes the protocol, current measurements, and validation. Source mapping, sync/async execution, malformed scores, execution budgets, exact protections, and package installation have contract tests. Synthetic semantic regressions are separate from those tests; passing a mocked contract test does not establish model accuracy.

Quality and timing reports are small development observations. Prompt calibration, representative ticket evaluation, downstream answer-quality tests, hosted endpoint validation, and production deployment remain unfinished. Prefix-cache reuse, a trained dense token classifier, and metadata-system integration are future work.

The native worker is currently Windows x64 with the pinned b11669 ABI. It does not download or replace model weights. Changing the runtime version requires updating the binding and validating it. The portable legacy HTTP adapters remain available.
