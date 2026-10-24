# Decider social-cleanup experiment

This measures a **rule-assisted social filter**, including regex eligibility and explicit request guards. It does not isolate the model's semantic ability or demonstrate general text pruning. The local web UI now uses the separate `model-v1` experiment without these gates; the results below do not evaluate that policy.

The opt-in `decider-social-v1` policy is an initial social-cleanup recipe for the installed Decider 0.8B Q4_K_M model. It removes pure pleasantries while retaining factual and operational information. It is not a general compression profile or a probability-calibration claim.

## Procedure and results

All 144 examples are developer-authored synthetic English text. They include greetings, thanks, named recipients, sender identities, mixed social/factual statements, requests, acknowledgements, constraints, and technical details. Labels require retaining all names and actionable content. Development examples include generic failure patterns observed during troubleshooting, including a generic team sign-off. The private support case, its product identifiers, and its logs are excluded. Results on that private case are a demonstration, not held-out evidence.

| Stage | Examples | Result |
| --- | ---: | --- |
| Development | 48: 16 removable, 32 required | Selected prompt removed 16/16 pleasantries and retained 32/32 required examples |
| First validation | 48: 16 removable, 32 required | Removed 16/16 pleasantries but incorrectly removed one mixed request |
| Fresh confirmation after request guard | 48: 16 removable, 32 required | Removed 14/16 pleasantries; retained 32/32 required examples |
| End-to-end pipeline on confirmation set | Same 48 confirmation examples | Same result: 14 removals, zero changes to required examples |
| General-policy baseline on confirmation set | Same 48 confirmation examples | Removed 0/16 pleasantries; retained 32/32 required examples |

Three prompt variants were compared on the development split. A grid searched filler thresholds from 0.50 to 0.98 and information thresholds from 0.005 to 0.15. Selection required zero false deletions on development, then maximized true deletions and preferred a wider separation between the two thresholds. The selected recipe uses filler >= 0.50 and information <= 0.125, with the model's existing readout temperature of 1.03.

The first validation failure was a sentence combining a pleasant sign-off with a request to preserve snapshots. That split became revision evidence. The revised scope unconditionally retains explicit requests containing `please`, `need`, `require`, `request`, or forms such as `could you`. A fresh confirmation set was authored after that change; its scores did not select the thresholds. It is still small and developer-authored. Zero observed errors across 32 required confirmation cases does not establish an error bound suitable for deployment.

The end-to-end run reuses the confirmation examples and is a wiring check, not an additional independent sample. Required examples are counted as retained only when their complete text is unchanged. The profile can retain pure pleasantries, including ambiguous greetings, rather than force a deletion.

## Implementation

The general `experimental-v1` policy retains its original thresholds and prompts. The new profile is explicit and bound to the installed `lesswise-decider-0.8b` alias at temperature 1.03. Use the pinned model in the local installation manifest; the alias alone does not cryptographically establish which weights another server loaded.

For this profile, the planner marks non-social content and explicit requests as `outside_social_scope`. Existing protections still retain code, headings, lists, constraints, quotes, and ambiguous paragraph dependencies. Eligible candidates use a short, candidate-only context rather than an ID lookup in the complete indexed document. This is suitable for the narrow social-cleanup experiment; it does not evaluate arbitrary context-dependent deletion.

The two fixed questions ask whether the passage is solely a pleasantry and whether it contains names, identifiers, concrete facts, technical details, requirements, or actionable requests. The local adapter reads exact A/no and B/yes log-probabilities. Missing scores cause retention through the normal fallback. Named profiles reject threshold overrides, task-focused mode, tone preservation, and incompatible providers. General threshold experiments remain available through `experimental-v1`.

Reports retain `calibrated: false`, include the profile ID and recipe hash, and state that thresholds have only been evaluated on small synthetic sets. The [bundled recipe](../src/lesswise/profiles/decider_social_v1.json) contains the selected prompts, thresholds, model hash, and evaluation counts.

## Reproduce

Start the local server. The examples and recorded scores are in [datasets](datasets) and [results](results). Live commands use only loopback inference and refuse to overwrite existing output files.

Archived file hashes record the Windows files used during each run. Git line-ending conversion can change raw file hashes without changing the JSON examples.

~~~powershell
# New prompt/threshold experiment on development data only:
.\.venv\Scripts\python.exe -m benchmarks.social_eval tune --profile benchmark-results/new-social-profile.json --output benchmark-results/new-social-development.json

# Replay the original frozen recipe with its original scope:
.\.venv\Scripts\python.exe -m benchmarks.social_eval holdout --profile benchmarks/results/social-profile-v1.json --output benchmark-results/replayed-social-validation.json

# Evaluate the revised frozen recipe on confirmation data:
.\.venv\Scripts\python.exe -m benchmarks.social_eval confirmation --profile benchmarks/results/social-profile-v2.json --output benchmark-results/replayed-social-confirmation.json

# Check the packaged policy through the complete pruning pipeline:
.\.venv\Scripts\python.exe -m benchmarks.social_eval pipeline --profile benchmarks/results/social-profile-v2.json --output benchmark-results/replayed-social-pipeline.json

# Compare with the unchanged general policy on the same examples:
.\.venv\Scripts\python.exe -m benchmarks.social_eval pipeline --policy-profile experimental-v1 --profile benchmarks/results/social-profile-v2.json --output benchmark-results/replayed-social-baseline.json
~~~

Once predictions from a split have informed a change, treat that split as development/validation evidence. Re-running these commands is useful for regression checks but does not produce new held-out evidence. A representative user-labeled set and downstream question-answering comparison remain necessary before broader claims.
