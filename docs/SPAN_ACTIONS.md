# Sentence and clause decisions

Updated 2026-10-25. Active native recipe: `shared-span-actions-v3`, with `english-source-clauses-v1` boundaries. The checkpoint remains Decider 4B v3 Q4_K_M. V3 refines the contextual information question; see [current passage quality and downstream QA](../benchmarks/PASSAGE_QUALITY.md). The measurements below describe v2. No new pruning model or contact detector was installed.

## What was wrong

The earlier clause checks could only veto deletion of an entire sentence. One useful observation therefore protected adjacent small talk. Some generic framing was also mistaken for required context. Fast mode had no way to retain a useful clause while deleting its neighbours.

There was also an inference bug: later questions could attend to earlier unanswered questions in one causal sequence. Scores depended on unrelated preceding questions. The worker now shares only the document prefix, through isolated question branches. A source-range expansion bug that could consume a preceding kept sentence was fixed as well.

## Current decisions

Python groups source text into sentences and separable English clauses. It does not determine whether a topic is useful. Commas and semicolons outside nested brackets can supply boundaries; numeric separators do not. Short fragments attach to neighbours. Relative, contrastive and conditional continuations stay with their claims, avoiding orphan qualifications. Structured fields, quotes, caller-protected passages and unsupported constructions remain grouped. This conservative syntax handling can still retain some mixed padding.

For every selected span, the model sees the full message and, for a clause, its enclosing sentence. Three mutually exclusive descriptions share one answer slot:

- Substantive information, useful context, conditions or uncertainty, actual requests, or supplied review material.
- Ancillary framing, transitions, incidental biography/small talk, and routine boilerplate.
- Redundant requester contacts with no affected account or required action recipient.

The cleanup flags map the last two categories to permitted removal actions. Their enabled probabilities are summed before the passage cutoff. Contact cleanup does not add a separate phase or change the category count. A broad two-action trial retained too many contact fields; the explicit contact category and consistent instructions-before-selected-span layout repaired that regression.

Two additional span-local readouts protect useful information and actual author requests. The request readout distinguishes substantive requests from routine reachability/footer instructions and non-requests. At defaults, deletion requires removal >0.7, useful information <0.7, and actual request <0.5. The library exposes `passage_information_threshold` independently. These are operating cutoffs, not calibrated safety probabilities.

Keep every substantive topic, including real secondary requests. A specific detail mentioned as unrelated small talk is not automatically a topic. Potential causes, environment changes, uncertainty, negation, constraints and action recipients remain useful context. No semantic regex, phrase list or benchmark sentence determines removal.

Accepted ranges own the appropriate separators. A surviving clause keeps original sentence punctuation. All retained words are source slices; Python does not invent replacement wording or capitalization. Document-review protection, final supplied-material review, caller protections and exact source maps remain. Optional words are scored only on the retained baseline, with the existing conditional candidate/request/cost limits.

## Isolated inference and accounting

Each native request evaluates the source prefix once in sequence 0, copies its memory into up to eight question sequences, and reads their option logits. Question sequences are reset between groups. Every question uses the same unnumbered format; another question's text or answer position is outside its sequence. There is no generated answer token and no cross-request cache.

`model_evaluations` now counts actual native decode calls: one prefix call plus one per question group. The UI labels these **native decode batches**, separately from HTTP attempts and isolated questions. Input-token usage counts the prefix once plus all suffixes.

The [runtime isolation probe](../benchmarks/results/isolated-question-consistency-v1.json) compares three questions alone, before/after unrelated questions, and in reversed batches. Maximum probability variation was 0.01328; one question exceeded the probe's 0.01 tolerance. GPU batch arithmetic is not bitwise invariant. The test demonstrates much smaller variation than the old causal contamination, not perfect numerical invariance or semantic reliability.

## Checked results and remaining limits

The reported long-message opening now becomes:

> We recently moved our office to a new building.

The writing announcement, tenure story, coffee/parking commentary and transition are removed. All 15 checked context markers survive, including the network hypothesis and uncertainty, failure details and secondary keyboard request. The checked chair/personal aside, footer and contact-only fields are also absent. The browser was checked directly at the default 70% passage setting with both cleanup policies enabled.

| Single local observation, same 2,670-character input | Fast passages | Passages then words |
| --- | ---: | ---: |
| Output characters | 1,235 | 1,212 |
| Elapsed seconds | 6.18 | 28.29 |
| HTTP inference attempts | 3 | 19 |
| Native decode batches | 22 | 91 |
| Isolated questions | 134 | 504 |
| Model input tokens | 21,741 | 127,679 |

These are individual loaded-model observations, not a controlled timing benchmark. The word stage processed 330 candidates without the former original-input limit error, buying only 23 further characters of reduction. Fast mode remains the default. Source-free reports: [fast browser check](../benchmarks/results/long-ticket-span-actions-fast-v2.json) and [word runtime](../benchmarks/results/long-ticket-span-actions-words-v2.json). Private source/output are omitted from those reports. Target-model tokens and monetary savings are unconfigured.

The [v2 regression summary](../benchmarks/results/span-actions-quality-summary-v2.json) covers nine synthetic datasets, 70 cases in each mode. Fast mode lost no labelled required fragments and removed 264 of 319 labelled filler words. Two required-removal targets remained: a generic issue announcement and narrator-tenure framing in another example. Word mode removed 272 filler words but missed nine literal required fragments in seven runs. Several flags are article/preposition deletions rather than distinct factual errors; a supplied disclaimer requested verbatim was altered, which does violate its review requirement. Word mode remains experimental.

The eight [span-contribution cases](../benchmarks/datasets/span-contribution-v1.jsonl) were authored before the first run. Subsequent prompts were revised after examining failures, so final reports are development/regression evidence, not held-out validation. Required-removal metrics check retained source words through the source map: deleting one word cannot falsely count an entire unwanted passage as removed. Earlier unsuccessful reports remain alongside final reports.

307 automated tests cover mechanics and provider contracts, including isolated branch orchestration, policy toggles, qualifications, protected ranges, safe source slicing and removal metrics. Ruff, formatting, mypy and package builds pass. Mocked tests do not establish semantic quality. Representative real tickets and probability calibration remain unfinished. The initial synthetic downstream answer evaluation is recorded in the passage-quality report linked above.
