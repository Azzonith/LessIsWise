# Redundant requester contact passages

**Current default:** the shared backend uses `shared-retention-v2`, with boilerplate and redundant contact details in one joint scoring phase. See [current shared policy](SHARED_SCORING.md) and [current state](CURRENT_STATE.md). The separate contact-pass recipe below is retained for the legacy comparison adapter and as evaluation history.

The optional `remove_contact_details=True` policy uses the existing local decision model. The UI checkbox **Remove redundant contact details** is off by default and independent of **Remove routine boilerplate**. It is available on `word-v1` and `model-v1` with a categorical provider, currently the local Decider adapter.

Enabling the policy asserts that routine requester email and phone fields are already available in ticket metadata. This version does not fetch metadata or compare values with a ticket system. The model judges each passage's role using the full input and proposed deletion. No contact-value detector, regex gate, or replacement generator is added.

## Legacy implementation and evaluation history

Recipe `staged-contact-roles-v3` (or `sentence-contact-roles-v3`) keeps the normal four-role boilerplate decision unchanged. When both options are enabled, it first runs that original classifier, then runs a contact-only decision on surviving eligible passages. Already removed passages and exact review protections are never reconsidered. The contact decision uses the five-role recipe with `redundant_contact` appended, but can remove only a confident contact-role winner. It does not combine weaker ancillary, preamble, and contact scores. Each policy retains its existing default 0.7 cutoff.

The substantive option explicitly excludes routine requester contact fields duplicated in metadata. Its instruction retains affected account identifiers, fault evidence, required recipients, destination changes, and wording requested for review. Mixed contact-and-issue passages remain available for ordinary word scoring; this option does not relax the fine-edit checks or promise to remove every inline contact value.

All five contact readouts use one categorical distribution from one native prompt per eligible retained passage, including option E. With both policies enabled, this is additional work after the boilerplate decisions. Contact-only mode uses just the contact role pass. Five readouts must fit atomically in the provider's question batch. Planning reserves the worst-case additional requests and token work before inference; actual work and retries count against the existing execution limits. These operating scores are uncalibrated model judgments.

In word mode, retained text receives the existing word/pair stage with its unchanged preservation checks. In sentence mode with this option enabled, the same role stages run without word compression. Both paths use caller protections, exact review-material protection, the final supplied-material check for changed nonempty output, source-map validation, budgets, and fail-safe rollback. Boilerplate roles cause whole-passage deletion only when the separate boilerplate option is enabled. Contact scoring uses the original message and original source coordinates, preserving the established contact question context.

```python
from lesswise import Pruner, PruningPolicy
from lesswise.providers import LlamaCppProvider

policy = PruningPolicy.word_pruning(
    remove_boilerplate=True,
    remove_contact_details=True,
)
with Pruner(
    LlamaCppProvider.from_profile("local/decider-4b-profile.json"),
    policy=policy,
) as pruner:
    result = pruner.prune(text)
```

For passages without word compression, use `PruningPolicy.model_driven(remove_contact_details=True)`. A matching CLI run is:

```powershell
.\.venv\Scripts\python.exe -m lesswise prune input.txt --provider local --local-profile local/decider-4b-profile.json --policy-profile word-v1 --remove-boilerplate --remove-contact-details --max-requests 128 --deadline 180
```

The output provenance records the enabled policy, prompt version, actual role names/options/instructions, distributions, source ranges, and applied removals. `role_stages` records each policy's recipe, scored count, and questions. Rows identify their `role_stage`, individual policy `removal_probability`, and earlier `boilerplate_evaluation` when contact scoring followed it. `removal_rule` is `independent_policy_passes` when both run. `redundant_contact_passage_removed` identifies contact removals. The web inspector shows the deciding policy and earlier boilerplate retention. This is contextual compression of redundant contact information, not comprehensive PII anonymization.

## Verification

The [eight-case smoke dataset](../benchmarks/datasets/contact-policy-v1.jsonl) was authored before its first model run. It covers contact rows, unlabelled reachability wording, wrong delivery destinations, required recipients, affected accounts, mixed factual sentences, contact wording under review, and technical numbers. These synthetic examples are development evidence, not a held-out estimate of PII detection quality.

The [first implementation report](../benchmarks/results/contact-policy-v1.json) exposed a review-material loss in the older independent-predicate sentence path. That path was rejected for this feature. The [revised report](../benchmarks/results/contact-policy-v2.json) uses the shared categorical role stage in both modes: both remove all 13 labelled redundant-contact words, with zero labelled required-fragment losses across eight cases each. The prompts and cutoffs were not tuned after that first run; the sentence execution path was changed to reuse the already implemented role and final-review machinery. The [option-off comparison](../benchmarks/results/contact-policy-off-v1.json) retains all labelled contact passages and required fragments.

The [existing ten-case regression set with contact removal enabled](../benchmarks/results/contact-regression-v1.json) retains the labelled priority, negation, exception, incident and review information in both modes. Both remove 79/79 labelled filler words on this run. The fine-word path still has the previously observed literal-fragment mismatch from article removal (`delete the backup` → `delete backup`); the contact policy does not change the word-edit objective. Sentence mode preserves that wording. These reused regression cases are not independent validation.

## Combined-policy footer regression

The initial fifth-role implementation regressed on the user's original template: the footer's ancillary score fell from 72.0% without contact removal to 62.7% with it. The new contact category took 16.6%, and preamble took 7.6%. Each individual class was below 70%, despite the enabled removal action holding 86.9% of the same normalized distribution. Requiring one class to cross the cutoff confused uncertainty about the type of removable text with uncertainty about whether to remove it. Earlier small contact and regression sets missed this interaction.

An intermediate version 2 combined all enabled removal scores. Although it removed the footer, the [contact comparison](../benchmarks/results/contact-policy-v3.json) exposed a factual loss: a sentence combining an email address and a VPN fault was deleted because several weak removable-role scores added up. That implementation was rejected. Its [footer scope](../benchmarks/results/contact-footer-scope-v1.json) and [reused regression](../benchmarks/results/contact-regression-v2.json) reports remain intact as development evidence.

Version 3 separates the two policy passes. Model instructions, role options, temperatures, and default cutoffs are unchanged; no string matching or footer-specific deletion rule is added. Contract tests prove the initial boilerplate requests are identical with contact removal on or off, already accepted removals cannot be reconsidered, weak contact scores do not remove mixed content, review protections block later contact edits, and a contact-stage failure restores the entire original. Additional work is reserved offline and reflected in usage. The private original template remains outside committed datasets. The [synthetic footer scope cases](../benchmarks/datasets/contact-footer-scope-v1.jsonl) contrast routine notices with case-specific deletion orders and quoted wording requested for review.

The deployed independent-pass [contact report](../benchmarks/results/contact-policy-v4.json) removes all 13 labelled redundant-contact words while retaining all required fragments in both modes. Its [footer scope report](../benchmarks/results/contact-footer-scope-v2.json) removes 54/56 labelled filler words with no required-fragment failures; one contact row remains uncertain in a deletion-order case. The [reused ten-case regression report](../benchmarks/results/contact-regression-v3.json) removes 71/79 filler words, retains labelled priorities, negations, exceptions and review material, and retains the existing fine-word article mismatch (`delete the backup` → `delete backup`). One printing notice remains. The [six additional mixed-content cases](../benchmarks/datasets/contact-mixed-smoke-v1.jsonl), authored after the implementation change and before their first model run, cover phone-and-fault wording, conditions, required phone actions, contact followed by a task, changed addresses, and an excluded account. Their [smoke report](../benchmarks/results/contact-mixed-smoke-v1.json) retains every required fragment in both modes and removes the one separately labelled contact passage. These remain small developer-authored smoke cases, not a general safety or PII-accuracy estimate.

The exact original UI template was also rerun locally with both options enabled: 359 characters become 129, with the footer, greeting, preamble and redundant contact rows removed. The fault, midnight timing, help request and urgency remain. The footer again receives the original four-role 72.0% ancillary decision. The UI was restarted and its live inspector checked; the private input was not added to committed datasets.

Reproduce into a new output file:

```powershell
.\.venv\Scripts\python.exe -m benchmarks.word_eval --dataset benchmarks/datasets/contact-policy-v1.jsonl --remove-boilerplate --remove-contact-details --encoding o200k_base --output benchmark-results/contact-new.json
```

Contract tests separately cover opt-in behavior, boilerplate independence, atomic five-way readouts, unchanged word objectives, Unicode/CRLF mappings, explicit caller protections, review protection and rollback, sync/async execution, CLI planning, HTTP validation, and an empty successful result. Mock scores exercise pipeline behavior and do not establish semantic accuracy.
