# Boilerplate removal as an explicit content policy

The word-mode algorithm below is historical (`word-message-v1`). The UI now uses [categorical passage roles followed by fresh word scoring](STAGED_PRUNING.md), recipe `staged-roles-v1`. Sentence mode retains the independent-predicate recipe described here. Historical reports are preserved unchanged.

The reported confidentiality footer was retained because it expresses a statement, a condition, and an instruction. A policy that preserves every fact and instruction has to treat those as information. This was a mismatch with the desired message-cleanup objective, not simply a missing word-deletion rule.

`remove_boilerplate=True` on the `model-v1` or `word-v1` policy permits removal of routine reusable ancillary material while preserving case-specific message content. It is enabled by the web UI's **Remove routine boilerplate** checkbox; the Python and CLI defaults remain strict. Use `--remove-boilerplate` with either model-driven CLI profile to opt in.

## Model decisions and edit mechanics

Every sentence/block is considered as a whole-passage candidate. Word mode also considers words and adjacent pairs. No regex, keyword list, or match for the reported footer decides which passage is boilerplate. The model independently scores:

- Whether the passage is entirely reusable ancillary boilerplate.
- Whether it carries case-specific facts, incidents, tasks, or requests.
- Whether the document asks for assessment or revision of text.

A passage can be removed when the boilerplate vote is above the existing deletion cutoff and both retention votes are below the existing retention cutoff. Defaults remain 0.5, with ties retained; these are uncalibrated settings. A positive text-review vote retains the passage and protects it from fine word edits, since its wording may itself be the requested material.

In word mode, role-approved boilerplate deletions establish the substantive baseline. The combined checks for subsequent fine edits compare against that baseline, rather than requiring discarded generic instructions to be reconstructed. Pure-boilerplate input can therefore produce an empty string without a literal-meaning veto restoring it. Caller-protected ranges override role classification. Source maps still cover all retained content exactly. The scope decision and all role scores are included in provenance and exposed in the UI.

The question recipe is `word-message-v1` or `sentence-message-v1`. Current word candidate generation is `word-pair-and-passage-candidates-v3`. Version 2 exposed sentence ranges inside quoted/structured blocks; a quote no longer hides an adjacent sentence from passage scoring. Version 3 also proposes every nonempty line, so adjacent contact fields and an unpunctuated notice need not be judged together. Line boundaries nominate candidates without classifying their meaning. If nested passages receive positive text-review votes, fine-edit protection uses the smallest positive ranges rather than protecting their entire parent paragraph too. Ties use the configured retention cutoff. These are candidate/protection mechanics; the model still makes every role decision. Sentence mode retains its conservative block segmentation.

Strict word-mode questions retain `word-edits-v2`. Review responses are now restricted to their current request when handed to the staged algorithm, which also fixes an audit display bug where earlier candidate scores could appear among a later review's loss dimensions.

## Observed result

The exact reported input, including its spelling, now produces an empty output in both cleanup modes on the installed Decider 4B. Its whole-passage role scores were about 0.91 boilerplate, 0.16 case content, and 0.04 text-review context. Putting the footer after a restore-failure report removes the footer and keeps the report.

A [ten-case development smoke set](../benchmarks/datasets/boilerplate-scope-v1.jsonl) includes the reported example, development counterexamples, alternative misdirection/printing/opinion footers, real erasure and confidentiality requests, and two messages discussing footer wording. In both modes the boilerplate stage removed all five footer examples and did not delete required case content through a role decision. The two text-review examples were retained. Sentence cleanup retained all labelled required fragments. Fine word edits still removed required wording in two cases; that is the pre-existing word-level semantic-quality limitation, not a successful fidelity result. The [raw report](../benchmarks/results/boilerplate-scope-v1.json) preserves those outputs and scores.

The ten-case report used candidate generation v1. These are developer-authored development cases, not an independent held-out accuracy estimate. Model role judgments can still be wrong. A generic notice may be the actual subject of a message, and instructions containing the same words may be case-specific. The full document is provided to the model for that distinction. Thresholds were not changed to fit this footer. Word mode remains experimental, with its warning and workload counts visible.

The [expanded thirteen-case development run](../benchmarks/results/boilerplate-scope-v2-candidates.json) retains the same question recipe with candidate generation v2. Both modes still remove the reported footer. Word mode additionally removes a footer beside a quoted error message in the same paragraph, which the block-only candidate set could not do. Both modes still retain an unrelated footer beside a draft-review request: the model's text-review protection remains too broad in that case. Sentence mode removes all targeted filler in six of eight inputs containing labelled filler; word mode does so in seven. Those counts do not measure meaning preservation. Fine edits still lose the labelled fragments `was sent` and `test export`; manual inspection also finds the unlabelled loss of `contract` from `draft contract`. Fragment checks therefore undercount semantic damage. A more passage-specific review question was tried and rejected because it introduced new footer-retention and text-review failures; it is not used by the running UI. Timing in this expanded run overlaps other diagnostic inference and should not be used as a throughput comparison.

Reproduce with an already running local model:

~~~powershell
.\.venv\Scripts\python.exe -m benchmarks.word_eval --dataset benchmarks/datasets/boilerplate-scope-v2.jsonl --remove-boilerplate --encoding o200k_base --output benchmark-results/boilerplate-new.json
~~~
