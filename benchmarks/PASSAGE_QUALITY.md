# Passage quality and downstream QA

Recorded 2026-10-25. The active recipe is **`shared-span-actions-v3`**. A narrower
useful-information question improves filler removal in the known regression
corpus. On a separate frozen synthetic set, token reduction improves from
**17.9% to 18.9%**, with all 80 required wording checks retained and no additional
downstream exact-answer errors. These are initial synthetic observations.

## Production change

Only the shared passage **information question** changes. It asks what useful
detail a recipient would lose, preserves substantive components of mixed spans,
and distinguishes unrelated personal facts from incident context. The role,
actual-request, document-review and final supplied-material questions remain as
in v2. Binary readout, thresholds, model, clause boundaries and rendering retain
their prior definitions. There is no semantic keyword list or extra inference
phase. The recipe version changes so reports identify the revised prompt.

Broader prompt changes were tried on development/regression data and rejected:

- [A review instruction was removed](results/passage-rejected-review-loss.json).
- [A mixed phone/fault sentence was removed](results/passage-rejected-mixed-loss.json).
- [Useful environment context was removed](results/passage-rejected-context-loss.json).

A categorical information readout also passed retention checks but removed less
filler overall than the final binary question. These trials did not use v3
predictions or reader answers from the separate evaluation set. The selected
prompt and scorer were [frozen](results/passage-v3-freeze.json) before v3 was run
on that set. No prompts, thresholds, accepted answers or scoring rules were
adjusted after examining the evaluation results.

## Development and regression evidence

| Corpus | Previous v2 | Selected v3 |
| --- | ---: | ---: |
| Known 20-message competitor set, reference output tokens | 786 | 772 |
| Same set, token reduction | 17.5% | 19.0% |
| Same set, required wording checks | 78 / 78 | 78 / 78 |
| Nine existing datasets, labelled filler words removed | 264 / 319 | 286 / 319 |
| Same 70 regression cases, required-fragment misses | 0 | 0 |
| Same 70 cases, missed required-removal targets | 2 | 1 |

The 20-message run uses the UI defaults: boilerplate cleanup on, contact cleanup
off. The 70-case sweep enables **both** cleanup policies to exercise the existing
contact regressions, matching the historical v2 comparison. The original
unrelated-notebook aside is now removed; the generic help opening and one
wrong-recipient notice remain in that development set.

Filler removal in the 70-case sweep measures retained source-word coverage through
the source map. Breaking one substring is not counted as deleting all its words.
The v2 figures are the existing [historical regression summary](results/span-actions-quality-summary-v2.json),
not a newly repeated timing baseline. V3 raw evidence:
[20-message development run](results/passage-development-v3.json),
[70-case regression sweep](results/passage-regressions-v3.json).

## Separate downstream evaluation

The [evaluation corpus](datasets/passage-qa-evaluation-v1.jsonl) contains 20 new
synthetic messages and **three questions per message**, including four questions
whose answer is not stated. It covers conditions, negation, numbers, corrections,
contacts, useful background, unrelated asides, secondary requests, supplied
notices, code, pronouns, and action recipients. Sources, required wording and gold
answers were authored before the first pruning run. V2 predictions were recorded
before implementation; candidate selection used only the older development and
regression sets. This is an untouched synthetic evaluation for this development
cycle, not representative user-labelled production data.

Subsequent implementation note: the [sentence-spacing fix](../docs/SENTENCE_SPACING.md)
updates whitespace at deletion boundaries without changing the frozen model
questions. The saved prediction texts and timings in this report predate that
renderer change and remain unmodified.

The fixed reader is the separately installed **stock Qwen3.5 4B Q4_K_M** chat
checkpoint, rather than the Decider pruning checkpoint. Both share the Qwen3.5
model family, so this does not establish generalization across reader families.
Its profile pins revision and weight SHA-256. Temperature is zero, seed is 42,
thinking is disabled, JSON answers are constrained, and prompt caching is off.

Each reader call sees exactly one context and the questions. It never sees gold
answers, original and compressed texts together, method labels, pruning scores,
or the other methods' answers. Method order rotates between documents. The run
made 100 scored reader calls and evaluated 300 answers across five methods; all
requests completed normally and reported zero cached input tokens.

| Context | Reference document tokens | Token reduction | Exact answers correct | Newly incorrect vs original |
| --- | ---: | ---: | ---: | ---: |
| Unpruned | 987 | 0% | 58 / 60 | 0 |
| LessIsWise v2 | 810 | 17.9% | 58 / 60 | 0 |
| LessIsWise v3 | 800 | **18.9%** | **58 / 60** | **0** |
| LLMLingua-2, matched to v3 budget | 810 | 17.9% | 57 / 60 | 1 |
| LLMLingua-2, keep 50% target | 466 | 52.8% | 43 / 60 | 15 |

Document-token counts use the same `cl100k_base` reference encoding. Reader
prompt/output usage is also recorded separately using the reader's own tokenizer.
LLMLingua's target is approximate, not an exact output length. The 75% setting was
generated and retained in its compression report but was not reader-scored.

V2 and v3 both retain all **80 / 80** required wording checks on this evaluation
set. LLMLingua matched passes 47 / 80, and keep-50 passes 12 / 80. The much closer
reader scores demonstrate why retained wording is not equivalent to answer
accuracy.

The scorer matches fixed accepted answer strings, ignoring case, surrounding
quotes, whitespace and a final period. It retains internal punctuation, numbers,
units, negation and qualifiers. Malformed, missing or truncated answers count as
errors; no failed request is removed from the denominator. Gold aliases were not
expanded after seeing answers.

### Interpret the exact-answer errors carefully

The two unpruned failures are also present for both LessIsWise versions. For the
portal question, the reader answers `not stated` even though the context says
`after login`. For the pronoun question it returns `the latter`, while the fixed
accepted answer is `validator` or `the validator`. The latter is a reference
resolution/answer-form mismatch, not missing source content.

The one additional LLMLingua-matched mismatch is **not evidence of a lost fact**.
Asked when crashes began, it answers `not identified first affected day` where
the accepted abstention is `not stated`. Manual inspection finds equivalent
meaning. The primary frozen exact score remains 57 / 60; this note prevents
describing that difference as demonstrated semantic superiority for LessIsWise.
There is no independently adjudicated semantic-accuracy score in this run.

Paired 95% document-bootstrap intervals for the exact-score difference from
unpruned are [0, 0] for both LessIsWise versions, [-5.0, 0.0] percentage points for
LLMLingua matched, and [-38.3, -13.3] points for keep-50. Resampling uses whole
documents and 2,000 draws with seed 42. The zero-width intervals reflect identical
paired outcomes in this tiny sample; they do not bound the production error rate
or establish equivalence.

## Runtime and economic limits

| Configuration | Median reader seconds | Median compression + reader seconds |
| --- | ---: | ---: |
| Unpruned | 0.847 | 0.847 |
| LessIsWise v2 | 0.807 | 2.613 |
| LessIsWise v3 | 0.802 | 2.672 |
| LLMLingua-2 matched | 0.840 | 1.450 |
| LLMLingua-2 keep-50 | 0.842 | 1.468 |

These short messages do **not** demonstrate a latency benefit from compression.
V3 saves about 9.4 reference document tokens per message, but its compression work
costs much more time than the observed reader-time difference. No target-token
price or monetary saving is assumed.

The combined observations add each document's saved compression time to its
subsequently measured reader time. They are single warm local observations, not
simultaneous pipeline or throughput tests. Models were resident together: the
Decider and Qwen reader use Vulkan on the RX 9070 XT, while LLMLingua uses eight
CPU threads on the Ryzen 7 9800X3D. These timings should not be compared directly
with the earlier 0.728-second LessIsWise observation, which had different resident
workloads. Downloads, model loading and one separate warm-up are excluded.

## Reproduce

Run the compression stage in the [Flash environment](../local/README.md).
Select the PyTorch device for your GPU and start the benchmark-only reader separately.

```powershell
powershell -File scripts/local-server.ps1 -ProfilePath local/qa-reader-profile.json
uv pip install --python (Get-Command python).Source ".[tokens]"
python -m benchmarks.compare_llmlingua liw --device cuda --dataset benchmarks/datasets/passage-qa-evaluation-v1.jsonl --output benchmark-results/qa-compression-new.json
.venv/Scripts/python.exe -m benchmarks.reader_eval --variant candidate:liw-fast=benchmark-results/qa-compression-new.json --output benchmark-results/qa-reader-new.json
```

The reader verifies the local model weight hash and endpoint model alias, accepts
only loopback profiles, uses an 8,192-token context and a 384-token answer budget,
and refuses existing output paths. Keep inputs within that context budget.

To replay the fixed-reader comparison on all saved contexts:

```powershell
.venv/Scripts/python.exe -m benchmarks.reader_eval --variant liw-v2:liw-fast=benchmarks/results/passage-qa-before-v2.json --variant liw-v3:liw-fast=benchmarks/results/passage-qa-v3.json --variant llmlingua-matched:llmlingua2-matched=benchmarks/results/passage-qa-llmlingua-v1.json --variant llmlingua-keep50:llmlingua2-keep50=benchmarks/results/passage-qa-llmlingua-v1.json --output benchmark-results/qa-replay-new.json
.venv/Scripts/python.exe -m benchmarks.passage_regressions --output benchmark-results/passage-regressions-new.json
```

`--variant LABEL:METHOD=PATH` selects any named method from a compression report
with the identical dataset hash and matching source hashes. To generate new
LLMLingua contexts, use the separate environment and setup documented in the
[initial comparison](COMPETITOR_COMPARISON.md), adding
`--dataset benchmarks/datasets/passage-qa-evaluation-v1.jsonl` to its LLMLingua stage
and supplying the new LessIsWise compression report. Stop the reader afterward with
`powershell -File scripts/local-server.ps1 -ProfilePath local/qa-reader-profile.json -Action Stop`.

Raw artifacts:
[v2 contexts](results/passage-qa-before-v2.json),
[v3 contexts and decision scores](results/passage-qa-v3.json),
[all LLMLingua settings](results/passage-qa-llmlingua-v1.json),
[reader answers, usage and paired summaries](results/reader-qa-v1.json).
These files include synthetic source/output text. Reports generated on private
datasets should remain private.

The offline suite includes gold-answer separation, invalid reader responses,
source/dataset binding, negation and numeric scoring, paired baseline accounting,
and existing pruning contracts. All 319 tests, Ruff, formatting and mypy pass.
The next independent evaluation needs representative user-labelled documents,
more than one reader family, semantic answer adjudication, and realistic target
latency/cost measurements. This corpus should now be treated as regression data
if its results inform further changes.
