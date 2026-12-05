# Decider social-cleanup experiment

The current `decider-social-v1` profile scores eligible passages without keyword gates. It uses a 0.70 deletion threshold and a 0.125 information threshold. The current recipe retained all 96 required examples and removed 43 of 48 optional pleasantries across the 144 existing synthetic cases. These cases were used for development and validation of this change.

The original evaluation below measured a **rule-assisted social filter**, including regex eligibility and explicit request guards.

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

## Historical runtime

These results used the retired 0.8B checkpoint and its model-specific policy. The reports above remain available for comparison with the current Flash evaluation.
