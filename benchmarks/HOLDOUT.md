# Revised Unified v0.6.0 on fresh inputs

[Reproduction instructions](cross_domain/README.md#revised-v060-holdout) · [Aggregate results](results/unified-v0.6.0-holdout.json) · [Source hashes](cross_domain/holdout.json) · [Earlier development study](TRANSFER.md)

**The clearest benefit is fewer inference calls for goal-directed pruning.** The revised engine saved 29.5% of calls without a cap and 17.1%, 8.6% and 6.0% at 75%, 50% and 25% of input tokens. At each of the three caps, one fewer extract exceeded the budget across 1,760 inputs. Mean recall rose slightly in every condition. The 95% intervals include zero for recall differences at 50% and 25%.

**I’d keep the inference changes and address complete misses before claiming better reliability at tight budgets.** At 25%, the revised planner preserved all evidence within budget on 17 more inputs, yet lost all evidence on 14 more. Reader F1 rose by 0.82 points on the 480 QA questions. The difference shrank to 0.26 points on the 382 questions where both versions fit. Reader F1 covers three of the eleven workloads.

## Goal-directed pruning

Arrows show v0.5.0 → revised v0.6.0 on paired inputs. Recall is the mean fraction of labeled non-whitespace characters retained at their original offsets. Density is their share of retained text, a proxy for precision. A miss loses every labeled character. Complete + fit requires retaining all labeled characters and meeting the budget. Over counts extracts above the cap. No extract was empty.

| Cap | Recall % | Density % | Tokens cut % | Complete + fit | Misses | Over | Calls | Answer F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unlimited | 93.91 → 94.04 | 38.34 → 38.27 | 48.13 → 47.92 | 1,446 → 1,465 | 27 → 27 | 0 → 0 | 2,516 → 1,774 | 80.63 → 80.51 |
| 75% | 90.09 → 90.75 | 38.95 → 39.25 | 54.43 → 54.79 | 1,251 → 1,309 | 35 → 35 | 8 → 7 | 2,649 → 2,196 | 80.17 → 80.04 |
| 50% | 83.01 → 83.31 | 40.27 → 40.38 | 63.96 → 64.39 | 1,075 → 1,127 | 48 → 53 | 21 → 20 | 2,713 → 2,481 | 78.90 → 79.33 |
| 25% | 67.04 → 67.25 | 43.72 → 44.02 | 78.09 → 78.28 | 709 → 726 | 120 → 134 | 99 → 98 | 2,919 → 2,744 | 74.35 → 75.17 |

The strongest capped result came at 75%. The revised engine produced 58 more complete, in-budget extracts, made 453 fewer calls and had the same total number of complete misses. At 50%, 75 inputs gained complete coverage within budget and 23 lost it. Complete misses rose from 48 to 53.

At 25%, **23 inputs became complete misses and nine recovered**. In 14 of those 23 new misses, both engines invoked sentence refinement. For eight cases only v0.5.0 refined the text. For one case neither engine did. The revised engine made no clause cuts at 25%. Disabling clipping alone would leave these misses unchanged. The two higher caps each produced one clause extract, both with full evidence retention.

## Answer quality and uncertainty

The local [Qwen3.5-4B reader](../local/qa-reader-profile.json) scored 79.56 F1 and 320 exact answers on the original 480 contexts. One shared 75% extract reached the reader’s 96-token answer limit. Both versions received zero credit for that response, consistent with the earlier protocol.

At 25%, F1 improved on four questions and declined on one. The net increase came from single-passage QA, where F1 rose from 80.80 to 83.26. Multi-hop and multilingual F1 were unchanged. At 50%, three questions improved and one declined. At 75% and unlimited, one question declined and none improved. These sparse changes warrant caution, particularly across multiple budgets.

Each difference uses the unrounded paired observations. Brackets give approximate 95% intervals from 2,000 resamples stratified by workload. The last columns use only inputs where both engines met the cap. This removes the direct benefit of overrunning a budget and favors easier inputs.

| Cap | Recall Δ pp | Density Δ pp | F1 Δ | Exact answers | Both fit | Recall on both fits % | QA questions on both fits | F1 on both fits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unlimited | +0.13 [+0.06, +0.23] | -0.07 [-0.12, -0.03] | -0.12 [-0.37, +0.00] | 322 → 321 | 1,760 | 93.91 → 94.04 | 480 | 80.63 → 80.51 |
| 75% | +0.65 [+0.22, +1.08] | +0.30 [+0.13, +0.47] | -0.12 [-0.37, +0.00] | 319 → 318 | 1,752 | 90.05 → 90.70 | 472 | 80.57 → 80.44 |
| 50% | +0.30 [-0.30, +0.89] | +0.10 [-0.22, +0.42] | +0.43 [-0.12, +1.19] | 315 → 316 | 1,739 | 82.86 → 83.17 | 459 | 79.26 → 79.71 |
| 25% | +0.21 [-0.44, +0.84] | +0.30 [-0.24, +0.84] | +0.82 [+0.19, +1.64] | 295 → 298 | 1,660 | 65.36 → 65.46 | 382 | 73.02 → 73.28 |

At 25%, 1,660 inputs met the cap with both engines. Recall on this subset rose by about 0.10 percentage points. The labeled spans alone exceeded the budget on 519 inputs when joined with blank lines and tokenized separately. At 75% and 50%, the corresponding counts were 74 and 268. This is a feasibility estimate because joins in the actual extract can change token counts.

## Recall by workload

Each workload contributes 160 paired inputs and has equal weight. The first four columns show recall percentages.

| Workload | Unlimited | 75% | 50% | 25% | Misses at 25% | Over at 25% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Multi-hop QA | 95.66 → 95.66 | 95.66 → 95.66 | 95.66 → 95.52 | 94.49 → 94.33 | 0 → 0 | 0 → 0 |
| Single-passage QA | 99.14 → 99.14 | 98.51 → 99.14 | 94.76 → 96.64 | 85.39 → 87.89 | 23 → 19 | 52 → 50 |
| Multilingual QA | 98.75 → 98.75 | 96.88 → 96.88 | 96.88 → 96.88 | 86.88 → 86.88 | 21 → 21 | 46 → 46 |
| Support forums | 91.18 → 91.39 | 76.38 → 76.43 | 56.59 → 55.37 | 31.27 → 31.57 | 17 → 19 | 0 → 0 |
| Email threads | 86.61 → 86.62 | 86.61 → 85.54 | 84.54 → 84.04 | 76.55 → 75.47 | 12 → 15 | 1 → 2 |
| Meetings | 78.18 → 78.77 | 75.75 → 76.76 | 62.41 → 60.73 | 36.57 → 34.38 | 1 → 5 | 0 → 0 |
| Technical documents | 95.78 → 95.78 | 91.48 → 91.93 | 79.15 → 78.56 | 55.32 → 55.04 | 27 → 33 | 0 → 0 |
| System logs | 100.00 → 100.00 | 99.60 → 99.60 | 97.78 → 97.77 | 70.72 → 70.04 | 1 → 1 | 0 → 0 |
| Agent history | 98.40 → 98.40 | 81.71 → 86.31 | 64.01 → 65.95 | 44.40 → 48.14 | 1 → 1 | 0 → 0 |
| Web retrieval | 97.78 → 98.42 | 96.92 → 98.42 | 90.26 → 93.91 | 65.06 → 65.89 | 15 → 17 | 0 → 0 |
| Financial tables | 91.55 → 91.55 | 91.55 → 91.55 | 91.07 → 91.07 | 90.84 → 90.18 | 2 → 3 | 0 → 0 |

Agent history and web retrieval account for 37 of the 52 additional complete, in-budget extracts at 50%. At 25%, technical documents had nine new misses and three recoveries. Meetings had four new misses. Single-passage QA had four recoveries. Of 98 revised overruns at 25%, 96 occurred in single-passage or multilingual QA. All 98 were reported as having no safe nonempty fit.

## Inference cost and downstream size

| Cap | Flash input tokens | Median Flash ms | P95 Flash ms | Refined inputs | Extract tokens | Excess tokens | Max overrun |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unlimited | 3,294,810 → 2,346,254 | 163.01 → 129.81 | 583.33 → 302.22 | 585 → 0 | 583,319 → 586,830 | 0 → 0 | 0 → 0 |
| 75% | 3,520,418 → 2,804,291 | 171.76 → 152.11 | 630.82 → 457.57 | 668 → 332 | 522,266 → 519,814 | 271 → 254 | 76 → 76 |
| 50% | 3,625,097 → 3,159,613 | 174.48 → 163.59 | 660.23 → 545.00 | 714 → 590 | 414,137 → 410,030 | 737 → 704 | 151 → 151 |
| 25% | 3,800,171 → 3,420,408 | 185.83 → 177.45 | 678.86 → 582.29 | 918 → 840 | 246,664 → 244,965 | 2,797 → 2,739 | 226 → 226 |

The inputs contained 1,195,519 document tokens. Without a cap, skipping refinement saved 948,556 Flash input tokens and sent 3,511 more document tokens downstream. These counts use different tokenizers. Flash times sum recorded per-request durations, including reuse of identical requests. They are diagnostic and exclude downstream generation time.

## Cleanup without a goal

Both engines used 2,502 calls and 4,080,773 Flash input tokens at each budget. Uncapped extracts were identical. The two versions had the same number of overruns and the same total excess tokens at every cap. The reference labels measure incidental retention of task information during cleanup. They do not measure boilerplate removal.

| Cap | Recall % | Density % | Tokens cut % | Complete + fit | Misses | Over | Calls | Answer F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unlimited | 97.97 → 97.97 | 21.04 → 21.04 | 3.06 → 3.06 | 1,331 → 1,331 | 6 → 6 | 0 → 0 | 2,502 → 2,502 | 79.56 → 79.56 |
| 75% | 78.28 → 78.47 | 21.68 → 21.66 | 26.91 → 26.93 | 844 → 842 | 140 → 133 | 33 → 33 | 2,502 → 2,502 | 58.14 → 58.79 |
| 50% | 58.71 → 58.76 | 23.04 → 23.06 | 50.78 → 50.78 | 507 → 511 | 295 → 294 | 34 → 34 | 2,502 → 2,502 | 45.75 → 45.85 |
| 25% | 35.37 → 35.44 | 24.76 → 24.70 | 74.47 → 74.47 | 242 → 241 | 556 → 550 | 65 → 65 | 2,502 → 2,502 | 30.68 → 30.96 |

## Protocol and limitations

- The frozen sample contains 1,760 new tasks, up 25% from the previous 1,408. It excludes normalized input text, task IDs, QA IDs and normalized question strings from all 2,464 earlier cross-domain inputs. The 480 QA questions cover HotpotQA, SQuAD and XQuAD, including 80 German and 80 Spanish questions.
- Some source families, entities and conversations recur. The meeting sample covers 89 meetings, including 69 represented in prior studies. No normalized turn of 30 or more characters recurs. Queries from the same meeting can be correlated, so interpret case-level intervals cautiously.
- To obtain the larger sample, 139 meeting intervals exceeded the previous 2,400-character threshold and 32 technical documents exceeded 5,200 characters. Logs use Hadoop and ZooKeeper, and financial tables use unused FinQA training pages. Compare versions within this sample. Differences between this study and the earlier one also reflect the changed inputs.
- The released v0.5.0 and prebuilt revised v0.6.0 wheels ran separately on the same local [Flash v1.3 BF16 isolated model](../local/flash-v13-profile.json). The revised wheel matched the working tree's 30 Python modules. Neither planner changed during this study. Each configuration is charged independently for calls and Flash tokens. Reuse required an identical input, model and serialized request.
- All 28,160 outputs passed assessment, source map, token and pairing checks. A deadline interrupted candidate input 394. The incomplete case was discarded and repeated with identical settings. The completed runs evaluated 7,338 distinct per-input Flash requests and 2,503 distinct reader question/context pairs. No reference labels were supplied as evaluation metadata.
