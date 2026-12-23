# Unified v0.6.0 compared with v0.5.0

For the independent evaluation of the revised engine, see the [1,760-input holdout comparison](HOLDOUT.md). The results below come from the earlier development sample.

[Protocol and reproduction](cross_domain/README.md#unified-v060) · [Initial aggregate data](results/unified-v0.6.0.json) · [Initial selection replay](results/unified-v0.6.0-diagnostics.json) · [Source hashes](cross_domain/transfer.json)

## Revised planner

The revised engine keeps the early exit, ranks distinct passages by keep probability and lets weak links split under budget pressure. Clause extraction requires one clear match in confident prose. It skips cuts that would discard numbers and preserves the strongest eligible prose passage when the match is ambiguous.

This development check reuses the 1,408 inputs and 384 questions that informed the changes. Two additional safeguards came from inspecting failures on these inputs. Treat the results as a regression check. An independent sample is still needed to estimate generalization. The original study and its aggregate files are preserved below.

Arrows compare **initial → revised v0.6.0** for goal-directed pruning. Recall and density use the labeled characters at their original offsets. A miss means losing all labeled text. Complete + fit requires retaining every label within budget.

| Cap | Recall % | Density % | Complete + fit | Misses | Over | Calls | Answer F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unlimited | 95.10 → 95.10 | 36.90 → 36.90 | 1,204 → 1,204 | 18 → 18 | 0 → 0 | 1,418 → 1,418 | 83.83 → 83.83 |
| 75% | 89.86 → 92.25 | 37.20 → 38.07 | 1,061 → 1,069 | 40 → 21 | 8 → 13 | 1,783 → 1,764 | 82.87 → 83.69 |
| 50% | 82.42 → 84.85 | 38.19 → 39.45 | 901 → 888 | 72 → 39 | 20 → 35 | 1,982 → 1,967 | 81.53 → 83.56 |
| 25% | 64.69 → 69.70 | 40.15 → 42.93 | 601 → 607 | 156 → 93 | 56 → 101 | 2,155 → 2,154 | 76.06 → 81.71 |

At 25%, clause extractions fell from 59 to one. The revised planner exceeded the cap more often, though total excess fell from 2,606 to 2,129 tokens. On the 1,294 inputs where both builds fit, recall rose from 63.60% to 67.74%. Answer F1 on the 280 questions in that subset was nearly unchanged at 79.03 → 79.00. The overall F1 recovery includes the benefit of keeping more text when a safe cut was unavailable.

Relative to v0.5.0, the revised planner saved 544, 319, 164 and 140 calls at unlimited, 75%, 50% and 25% respectively. At 25% it still had 93 complete misses against 77, with recall of 69.70% against 70.31%. Both exceeded the cap on 101 inputs. At 75% and 50%, revised recall exceeded v0.5.0 by 0.81 and 0.65 percentage points.

Without a goal, all uncapped extracts were unchanged. Revised cleanup recall was 80.29%, 60.33% and 36.51% at 75%, 50% and 25%, with 38, 43 and 92 overruns. Cleanup used 1,932 calls per target and skipped clause extraction. These labels measure incidental retention of task evidence.

The check reran all eight combinations per input, including refinement decisions. It reused only identical Flash requests and reader question/context pairs. All 11,264 revised outputs passed source map, assessment and token checks. No extract was empty.

## Initial planner

All comparisons below use the original v0.6.0 candidate. Uncapped, it recovered 16 fully preserved inputs and saved 544 requests. At half budget it produced 63 additional complete, in-budget extracts, but missed every label on 72 inputs, up from 32. At a 25% cap the number of complete misses more than doubled. Technical documents were hit hardest.

## Goal-directed pruning

Arrows show v0.5.0 → v0.6.0 on the same 1,408 inputs. Recall is the mean fraction of labeled non-space source characters retained at their original offsets. Density is their share of retained text, a precision proxy. A miss means losing all labeled text. Complete + fit requires every labeled character and a met budget. Neither version returned an empty extract.

| Cap | Recall % | Density % | Tokens cut % | Complete + fit | Misses | Over | Calls | Answer F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unlimited | 94.94 → 95.10 | 36.94 → 36.90 | 47.97 → 47.74 | 1,188 → 1,204 | 18 → 18 | 0 → 0 | 1,962 → 1,418 | 83.83 → 83.83 |
| 75% | 91.44 → 89.86 | 37.54 → 37.20 | 54.07 → 55.68 | 1,012 → 1,061 | 20 → 40 | 14 → 8 | 2,083 → 1,783 | 83.69 → 82.87 |
| 50% | 84.20 → 82.42 | 38.81 → 38.19 | 63.68 → 64.93 | 838 → 901 | 32 → 72 | 35 → 20 | 2,131 → 1,982 | 83.56 → 81.53 |
| 25% | 70.31 → 64.69 | 43.03 → 40.15 | 77.34 → 78.60 | 587 → 601 | 77 → 156 | 101 → 56 | 2,294 → 2,155 | 81.45 → 76.06 |

At 50%, 107 inputs became complete and within budget while 44 lost that status. At the same time, 48 new complete misses appeared and eight were resolved. An extract can be nonempty and still miss every label. At 25%, fewer outputs went over budget but total excess rose from 2,122 to 2,606 tokens. The worst overrun grew from 111 to 251 tokens.

### Inference cost and downstream size

| Cap | Flash input tokens | Median Flash ms | P95 Flash ms | Refined inputs | Extract tokens | Excess tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unlimited | 2,488,542 → 1,784,474 | 153.45 → 126.65 | 545.85 → 301.28 | 452 → 0 | 426,071 → 428,820 | 0 → 0 |
| 75% | 2,691,472 → 2,161,979 | 164.78 → 139.47 | 583.96 → 420.79 | 536 → 313 | 380,262 → 366,995 | 195 → 127 |
| 50% | 2,769,666 → 2,423,615 | 173.09 → 159.07 | 620.30 → 498.99 | 584 → 500 | 300,369 → 292,539 | 546 → 372 |
| 25% | 2,896,149 → 2,575,904 | 191.33 → 177.84 | 631.72 → 520.30 | 747 → 674 | 182,091 → 178,559 | 2,122 → 2,606 |

The source texts contained 878,601 document tokens. Uncapped, the candidate sent 2,749 additional tokens downstream while saving 704,068 Flash input tokens. These counts use different tokenizers. The cost of the downstream task depends on its model and reuse. Times sum recorded request durations and include cache reuse across treatments. They do not measure end-to-end wall time.

### Uncertainty and reader results

Changes in recall and answer F1 are paired differences with 95% bootstrap intervals. The last columns restrict both versions to inputs they both fit. F1 uses only the three QA workloads. The reader on the original 384 contexts scored 84.21 F1 with 259 exact answers.

| Cap | Recall Δ pp | Answer F1 Δ | Exact answers | Both fit | Recall on both fits % | QA count on both fits | F1 on both fits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unlimited | +0.16 [+0.09, +0.24] | +0.00 [+0.00, +0.00] | 258 → 258 | 1,408 | 94.94 → 95.10 | 384 | 83.83 → 83.83 |
| 75% | -1.57 [-2.46, -0.72] | -0.82 [-1.82, -0.03] | 258 → 255 | 1,394 | 91.35 → 89.98 | 370 | 83.49 → 83.13 |
| 50% | -1.78 [-2.97, -0.63] | -2.03 [-3.54, -0.87] | 258 → 251 | 1,370 | 83.77 → 82.38 | 349 | 82.49 → 81.82 |
| 25% | -5.62 [-7.13, -4.20] | -5.38 [-7.81, -3.18] | 250 → 234 | 1,293 | 68.17 → 63.57 | 279 | 78.57 → 78.96 |

The biggest answer-quality regression came from shortening oversized passages. On the 59 questions where the candidate used its clause fallback at 25%, F1 fell from 92.48 to 53.88. These are selected difficult cases, and the baseline had more text to work with. Among the 279 questions where both versions fit, F1 was similar at 78.57 and 78.96. In the independent clause-only control, F1 fell from 81.45 to 75.52 on all 384 questions.

## Recall by workload

| Workload | Unlimited % | 75% cap | 50% cap | 25% cap | Misses at 25% |
| --- | ---: | ---: | ---: | ---: | ---: |
| Multi-hop QA | 96.37 → 96.37 | 96.37 → 96.37 | 96.37 → 96.37 | 95.86 → 94.67 | 0 → 0 |
| English QA | 100.00 → 100.00 | 99.22 → 96.88 | 98.44 → 92.97 | 92.97 → 85.16 | 9 → 19 |
| German and Spanish QA | 100.00 → 100.00 | 100.00 → 100.00 | 99.22 → 98.44 | 94.53 → 85.16 | 7 → 19 |
| Support threads | 92.32 → 92.55 | 78.41 → 74.22 | 56.23 → 57.03 | 31.19 → 31.61 | 12 → 12 |
| Email | 89.78 → 89.93 | 89.64 → 89.29 | 87.57 → 85.72 | 77.26 → 71.83 | 9 → 17 |
| Meetings | 83.08 → 83.70 | 81.75 → 81.08 | 73.69 → 70.98 | 49.07 → 42.36 | 2 → 20 |
| Technical documents | 96.70 → 96.70 | 93.91 → 82.92 | 76.93 → 65.44 | 54.87 → 33.22 | 21 → 45 |
| Spark logs | 100.00 → 100.00 | 100.00 → 100.00 | 98.10 → 98.04 | 78.26 → 78.26 | 0 → 0 |
| Agent history | 98.02 → 98.06 | 81.11 → 80.41 | 65.59 → 66.06 | 46.13 → 46.49 | 0 → 1 |
| Web retrieval | 95.97 → 96.68 | 93.29 → 95.24 | 81.99 → 83.53 | 62.83 → 53.52 | 15 → 22 |
| Financial tables | 92.08 → 92.08 | 92.08 → 92.08 | 92.08 → 92.08 | 90.46 → 89.27 | 2 → 1 |

Even on the 1,293 inputs that both versions fit at 25%, recall fell 4.60 points. Technical documents alone lost 21.65 points on the full sample at that target. The two versions used identical inputs, so the change in log source affects comparisons with the earlier study only.

## Individual interventions

Each individual row adds one change to the v0.5.0 control. Joint selection includes the choice of blocks to refine on overflow. The context control restores missing context with the original budget ranker. Interactions such as keeping linked pairs together appear in the full v0.6.0 rows.

| Cap | Configuration | Recall % | Density % | Complete + fit | Misses | Over | Calls | Flash input | QA F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unlimited | v0.5.0 | 94.94 | 36.94 | 1,188 | 18 | 0 | 1,962 | 2,488,542 | 83.83 |
| Unlimited | Early exit | 95.05 | 36.93 | 1,204 | 18 | 0 | 1,418 | 1,784,474 | 83.83 |
| Unlimited | Context recovery | 94.99 | 36.91 | 1,188 | 18 | 0 | 1,962 | 2,489,220 | 83.83 |
| Unlimited | Joint selection | 94.94 | 36.94 | 1,188 | 18 | 0 | 1,962 | 2,488,542 | 83.83 |
| Unlimited | Clause cuts | 94.94 | 36.94 | 1,188 | 18 | 0 | 1,962 | 2,488,542 | 83.83 |
| Unlimited | **v0.6.0** | 95.10 | 36.90 | 1,204 | 18 | 0 | 1,418 | 1,784,474 | 83.83 |
| 75% | v0.5.0 | 91.44 | 37.54 | 1,012 | 20 | 14 | 2,083 | 2,691,472 | 83.69 |
| 75% | Early exit | 91.46 | 37.54 | 1,016 | 20 | 14 | 1,959 | 2,570,749 | 83.69 |
| 75% | Context recovery | 91.50 | 37.52 | 1,012 | 20 | 14 | 2,083 | 2,692,512 | 83.69 |
| 75% | Joint selection | 90.77 | 37.43 | 1,050 | 28 | 14 | 1,908 | 2,313,880 | 83.60 |
| 75% | Clause cuts | 91.22 | 37.54 | 1,015 | 23 | 8 | 2,083 | 2,691,472 | 83.22 |
| 75% | **v0.6.0** | 89.86 | 37.20 | 1,061 | 40 | 8 | 1,783 | 2,161,979 | 82.87 |
| 50% | v0.5.0 | 84.20 | 38.81 | 838 | 32 | 35 | 2,131 | 2,769,666 | 83.56 |
| 50% | Early exit | 84.20 | 38.81 | 838 | 32 | 35 | 2,127 | 2,767,255 | 83.56 |
| 50% | Context recovery | 84.19 | 38.78 | 837 | 32 | 35 | 2,131 | 2,770,775 | 83.56 |
| 50% | Joint selection | 83.38 | 38.55 | 878 | 54 | 35 | 2,013 | 2,513,444 | 83.21 |
| 50% | Clause cuts | 83.77 | 38.82 | 850 | 38 | 17 | 2,131 | 2,769,666 | 82.14 |
| 50% | **v0.6.0** | 82.42 | 38.19 | 901 | 72 | 20 | 1,982 | 2,423,615 | 81.53 |
| 25% | v0.5.0 | 70.31 | 43.03 | 587 | 77 | 101 | 2,294 | 2,896,149 | 81.45 |
| 25% | Early exit | 70.31 | 43.03 | 587 | 77 | 101 | 2,294 | 2,896,149 | 81.45 |
| 25% | Context recovery | 70.27 | 42.89 | 586 | 77 | 101 | 2,296 | 2,898,410 | 81.71 |
| 25% | Joint selection | 67.69 | 41.19 | 578 | 94 | 101 | 2,197 | 2,693,097 | 81.88 |
| 25% | Clause cuts | 68.54 | 43.05 | 621 | 102 | 42 | 2,294 | 2,896,149 | 75.52 |
| 25% | **v0.6.0** | 64.69 | 40.15 | 601 | 156 | 56 | 2,155 | 2,575,904 | 76.06 |

## Why constrained recall fell

The [post-hoc replay](cross_domain/transfer_diagnostics.py) reproduces the candidate outputs and reuses the same final model scores. Only the final selection changes. The rows below do not require new inference and have no fresh reader evaluation.

| Cap | Final selection | Recall % | Complete + fit | Misses | Over | Excess tokens | Kept units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 75% | v0.6.0 | 89.86 | 1,061 | 40 | 8 | 127 | 12,159 |
| 75% | Score order on same groups | 92.08 | 1,079 | 24 | 8 | 127 | 11,170 |
| 75% | Allow pairs to split | 90.62 | 1,059 | 31 | 8 | 127 | 12,189 |
| 75% | Skip clause fallback | 90.08 | 1,058 | 37 | 14 | 195 | 12,159 |
| 50% | v0.6.0 | 82.42 | 901 | 72 | 20 | 372 | 12,544 |
| 50% | Score order on same groups | 84.37 | 909 | 53 | 20 | 372 | 10,578 |
| 50% | Allow pairs to split | 82.27 | 892 | 68 | 17 | 342 | 12,562 |
| 50% | Skip clause fallback | 82.85 | 889 | 66 | 38 | 576 | 12,544 |
| 25% | v0.6.0 | 64.69 | 601 | 156 | 56 | 2,606 | 9,562 |
| 25% | Score order on same groups | 67.70 | 634 | 136 | 56 | 2,606 | 7,349 |
| 25% | Allow pairs to split | 65.00 | 612 | 137 | 43 | 1,048 | 9,614 |
| 25% | Skip clause fallback | 66.46 | 567 | 131 | 115 | 3,693 | 9,562 |

- **The joint objective favors many short units.** At 25%, v0.6.0 kept 1,566 units in technical documents. Ordering the same groups by score kept 864 and lifted recall from 33.22% to 52.62%. That change also raised overall recall at all three caps. I would test score ordering as the starting selection and admit swaps only when they preserve high-confidence context.

- **Binding links can consume the budget.** At 25%, allowing linked units to compete independently cut total excess from 2,606 to 1,048 tokens. In meetings alone, excess fell from 1,415 to 13. The same change lowered meeting recall from 42.36% to 40.66%. A useful next test would reserve hard grouping for explicit dependencies and use a preference for weaker cues.

- **A fitting clause can lose the answer.** At 25%, the final fallback prevented 59 overruns but introduced 25 additional complete misses. The next test should require a stronger relevance signal for clipping, particularly in quoted prose. Continue reporting an overrun when the algorithm cannot find a reliable boundary.

## Cleanup without a goal

| Cap | Recall % | Density % | Tokens cut % | Complete + fit | Misses | Over | Calls | Answer F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unlimited | 98.04 → 98.04 | 18.40 → 18.40 | 3.11 → 3.11 | 1,094 → 1,094 | 4 → 4 | 0 → 0 | 1,932 → 1,932 | 83.95 → 83.95 |
| 75% | 80.14 → 77.83 | 19.00 → 18.65 | 26.52 → 27.54 | 684 → 683 | 79 → 115 | 38 → 33 | 1,932 → 1,932 | 67.18 → 63.94 |
| 50% | 60.16 → 56.95 | 20.47 → 18.83 | 50.26 → 50.75 | 430 → 429 | 219 → 238 | 43 → 38 | 1,932 → 1,932 | 50.84 → 49.56 |
| 25% | 36.56 → 35.08 | 21.63 → 19.85 | 73.17 → 73.87 | 205 → 222 | 437 → 413 | 92 → 63 | 1,932 → 1,932 | 36.61 → 36.68 |

These labels measure incidental retention of task evidence during cleanup. They do not measure boilerplate removal. No inference calls were saved in cleanup. The uncapped results were identical.

## Sample and limitations

Each workload supplies 128 fresh inputs. There are 384 questions, including 64 German and 64 Spanish questions. Normalized input texts and task IDs are disjoint from both previous cross-domain samples. Some source families and meeting identities recur. The logs come from Spark because the earlier HDFS sample had too few unused records. The meetings include multiple excerpts from some conversations, so the within-workload case bootstrap gives approximate intervals.

At the 75%, 50% and 25% targets, the labeled spans alone exceeded the target on 30, 114 and 375 inputs respectively when tokenized in isolation and joined with blank lines. This is a feasibility proxy. Tokenization at original boundaries can change the cost. Reference granularity ranges from short answer strings to complete replies and meeting intervals.

All 45,056 outputs passed checks for source offsets, token counts, assessment and pairing. A deadline interrupted the first baseline attempt at case 557. That partial case was discarded and the same input was repeated before continuing. Flash v1.3 BF16 isolated scored 6,095 distinct per-case requests. The local Qwen3.5-4B reader evaluated 2,611 unique question/context pairs including originals, cleanup and controls. The reported counts charge each configuration independently. No label was supplied to either model as evaluation metadata.
