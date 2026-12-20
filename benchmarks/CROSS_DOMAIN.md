# Cross-domain pruning baseline for v0.5.0

**Use Adaptive's paragraph selection and stopping rule as the starting point for goal-directed pruning.** Add selective sentence refinement where whole blocks waste space or prevent a useful result from fitting. The follow-up [Unified study](UNIFIED.md) evaluates this recommendation on fresh inputs.

[Protocol, sources and reproduction](cross_domain/README.md) · [Aggregate data](results/cross-domain-v0.4.0.json) · [Source hashes](cross_domain/sources.json)

The study ran the v0.4.0 checkout at `20bbdb2` on 352 distinct inputs, 32 per workload. Nine configurations ran at two budgets. A matched 22-input panel adds six strategies without inline budget fitting. All 6,468 final outputs passed source map validation. The main matrix had full assessment coverage. One meeting case hit a deadline during a machine interruption. The first attempt was archived locally and the full paired block was repeated. Timings in the JSON are diagnostic because machine load varied.

The local Flash v1.3 runner executed 2,744 unique pruning requests for the final matrix. Policy totals below include reused calls as if each policy ran independently. The Qwen3.5-4B reader completed 528 distinct question/context combinations, including unpruned controls. All processing was local.

## Which algorithms transfer?

1. **Start with global block scoring and a conservative stopping rule.** Without a cap, Adaptive retained all references on 307 inputs versus 233 for Two-stage, gaining 76 and losing two. Its coverage advantage was 8.47 percentage points (paired 95% interval 6.56–10.49). It needed 123 fewer calls but removed 15.38 percentage points less text by mean token reduction. Even after excluding HotpotQA, coverage was 95.73% versus 87.05%, with 326 versus 417 calls. With the half budget and HotpotQA excluded, coverage was 81.79% versus 77.65%, with 556 versus 417 calls.
2. **Use sentence refinement when it earns its cost.** Adaptive made no cuts at all in the 64 single-passage questions. Selective saved reader tokens there. Across the whole uncapped suite, Selective spent 225 extra calls to save another 4,020 output tokens and lost five complete cases on net. Use the existing sentence scorer when a block cannot fit or a mixed block offers meaningful savings. Test the decision against expected downstream savings and loss of necessary context.
3. **Keep structure and source identity in the planner.** A request for specific log records worked well with even the simplest goal policies. Budgeted agent traces and support replies favored keeping intact blocks. Try reserving a complete action and response, a table row with its header, or a reply as a group before trimming within them. Distinguish multiple source documents from multiple paragraphs. The experiment used the released source minimum and did not isolate its causal contribution.
4. **Preserve uncertainty checks selectively.** Evidence's uncapped coverage was lower than Adaptive's, despite 347 more calls. At half budget Evidence exceeded the target on 93 inputs. Keep its explicit caller protections and investigate lightweight dependency checks separately. The study gives little support for mandatory title matching, source recovery or extra verification across all text.
5. **Keep conservative no-goal cleanup.** The cleanup control preserved most marked text but saved little on these factual tasks. Half-size no-goal pruning lost much more reference text. The next evaluation should label dispensable filler and protected facts independently, including mixed passages. These tasks measure accidental loss of task information under cleanup and cannot tell us the optimal cleanup threshold.

The hybrid recommendations are hypotheses. Freeze a candidate before testing it on new document families, especially full meeting transcripts, long email threads, source code and native structured records. Compare it with both Adaptive and Two-stage, recording per-domain failures as well as mean savings. The present samples have already informed this recommendation.

## Reading the results

Coverage and density are percentages of non-space characters. Coverage measures how much marked text survives. Density measures the share of retained text covered by the labels, a precision proxy. References range from short answer strings to full accepted replies. Unmarked material may still be useful. Complete counts inputs retaining every labeled character at its original offset. Empty counts outputs with no substantive text. Over counts budget overruns. Complete + fit requires both full retention and compliance. Tokens cut is the mean percentage saved per input with `o200k_base`. Flash input is a total in the pruner's own tokenizer. Answer F1 applies only to 96 QA questions.

## No token cap

| Policy | Coverage | Density | Complete | Empty | Tokens cut | Calls | Flash input | Answer F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 100.00 | 18.42 | 352 | 0 | 0.00 | 0 | 0 | 80.20 |
| Sentence | 84.94 | 38.11 | 223 | 2 | 56.34 | 475 | 734,083 | 81.73 |
| Paragraph | 94.64 | 36.03 | 301 | 5 | 39.62 | 358 | 487,128 | 83.60 |
| Two-stage | 87.65 | 38.77 | 233 | 4 | 54.29 | 481 | 725,640 | 81.03 |
| Adaptive | 96.12 | 36.48 | 307 | 0 | 38.91 | 358 | 487,128 | 84.65 |
| Selective | 95.93 | 37.40 | 302 | 0 | 41.84 | 583 | 702,838 | 84.65 |
| Evidence | 95.39 | 37.87 | 295 | 0 | 43.53 | 705 | 824,119 | 83.69 |
| Inline cleanup | 97.68 | 18.65 | 269 | 0 | 3.59 | 475 | 815,143 | 80.20 |
| Paragraph cleanup | 97.81 | 18.65 | 312 | 0 | 3.28 | 358 | 532,458 | 80.20 |
| Two-stage cleanup | 97.93 | 18.65 | 278 | 0 | 3.20 | 575 | 1,025,994 | 80.20 |

Across all 228,726 document tokens, Adaptive kept 106,773, versus 88,728 for Two-stage. That is a 53.32% reduction for Adaptive when longer inputs receive more weight. The 38.91% in the table gives each input equal weight. The difference matters for cost planning. Adaptive saved 238,512 Flash input tokens but passed on 18,045 extra document tokens. Under a linear input-only price model it costs less when one Flash input token costs more than about 7.6% of one downstream document token. This illustration ignores output prices, caching, batching and latency.

### Coverage / tokens cut by workload

| Workload | Sentence | Paragraph | Two-stage | Adaptive | Selective | Evidence |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Multi-hop QA | 86.9 / 88.7 | 96.5 / 82.2 | 93.6 / 89.0 | 100.0 / 81.6 | 100.0 / 85.6 | 100.0 / 86.4 |
| English QA | 100.0 / 58.9 | 100.0 / 0.0 | 100.0 / 58.9 | 100.0 / 0.0 | 100.0 / 22.1 | 100.0 / 29.6 |
| German and Spanish QA | 96.9 / 41.6 | 100.0 / 0.0 | 96.9 / 41.6 | 100.0 / 0.0 | 100.0 / 4.9 | 100.0 / 12.3 |
| Support replies | 81.7 / 20.0 | 95.1 / 9.1 | 82.3 / 19.4 | 95.1 / 7.3 | 94.5 / 7.9 | 94.1 / 8.3 |
| Email threads | 81.4 / 78.6 | 88.7 / 64.6 | 81.4 / 76.5 | 95.0 / 62.3 | 94.8 / 62.6 | 95.0 / 63.7 |
| Meetings | 66.5 / 56.0 | 72.6 / 51.6 | 72.2 / 52.0 | 73.0 / 51.5 | 73.0 / 51.5 | 73.0 / 51.6 |
| Technical notes | 92.5 / 27.8 | 99.6 / 19.3 | 92.5 / 26.3 | 99.6 / 19.3 | 99.6 / 19.3 | 99.6 / 19.6 |
| HDFS logs | 100.0 / 72.0 | 100.0 / 72.0 | 100.0 / 72.0 | 100.0 / 72.0 | 100.0 / 72.0 | 100.0 / 72.0 |
| Agent histories | 57.5 / 43.2 | 96.9 / 10.7 | 74.5 / 28.8 | 99.9 / 8.4 | 99.9 / 8.4 | 99.0 / 8.7 |
| Web passages | 72.9 / 52.3 | 93.8 / 46.4 | 72.9 / 52.1 | 96.9 / 45.7 | 95.5 / 46.0 | 90.8 / 46.8 |
| Report tables | 97.9 / 80.7 | 97.9 / 79.9 | 97.9 / 80.6 | 97.9 / 79.9 | 97.9 / 79.9 | 97.9 / 79.9 |

Agent traces show why complete retention matters. Adaptive's 99.90% character coverage corresponds to 31 complete cases out of 32. On meetings it kept every annotated turn in just two inputs. The meeting references can cover lengthy discussion including incidental exchanges. These numbers justify examining lost turns on a fresh set.

## Half of each input's token count

| Policy | Coverage | Density | Complete | Over | Complete + fit | Empty | Tokens cut | Calls | Flash input | Answer F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sentence | 77.59 | 40.14 | 192 | 0 | 192 | 7 | 68.68 | 475 | 734,083 | 74.78 |
| Paragraph | 66.03 | 36.84 | 189 | 0 | 189 | 73 | 73.77 | 358 | 487,128 | 37.57 |
| Two-stage | 79.10 | 40.60 | 197 | 0 | 197 | 9 | 67.85 | 481 | 725,640 | 74.09 |
| Adaptive | 83.45 | 38.96 | 224 | 0 | 224 | 4 | 64.22 | 588 | 748,343 | 77.39 |
| Selective | 83.32 | 39.76 | 223 | 0 | 223 | 4 | 64.62 | 646 | 788,464 | 77.39 |
| Evidence | 87.46 | 38.64 | 230 | 93 | 185 | 0 | 57.77 | 906 | 1,341,912 | 81.93 |
| Inline cleanup | 58.48 | 20.46 | 103 | 4 | 99 | 3 | 51.46 | 475 | 815,143 | 43.30 |
| Paragraph cleanup | 46.48 | 18.60 | 100 | 2 | 98 | 64 | 61.98 | 358 | 532,458 | 25.24 |
| Two-stage cleanup | 58.52 | 20.51 | 101 | 5 | 98 | 3 | 51.47 | 575 | 1,025,994 | 43.30 |

Evidence leads in raw coverage but 45 of its complete outputs exceeded the budget. On the 259 cases where all six goal policies fit, Adaptive retained 89.17% of reference text and achieved 83.37 answer F1 on the 77 QA inputs. Evidence retained 88.27% and scored 81.85. It cut slightly more text on that subset (68.05% versus 67.58%) with 623 versus 395 calls. The subset is conditional on successful fitting and excludes the hardest overruns.

**Add a regression test for indivisible blocks before changing the planner.** Paragraph mode returned empty output on all 64 single-passage QA cases at half budget. A single block larger than the cap needs a finer-grained candidate or an explicit indication that the budget cannot safely be met. Empty output should remain possible when no content is relevant.

### Complete and within budget, out of 32 per workload

| Workload | Sentence | Paragraph | Two-stage | Adaptive | Selective | Evidence | Evidence over |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Multi-hop QA | 22 | 29 | 27 | 32 | 32 | 32 | 0 |
| English QA | 29 | 0 | 29 | 29 | 29 | 25 | 7 |
| German and Spanish QA | 27 | 0 | 27 | 27 | 27 | 20 | 12 |
| Support replies | 1 | 8 | 1 | 2 | 2 | 0 | 26 |
| Email threads | 23 | 23 | 23 | 26 | 26 | 27 | 0 |
| Meetings | 0 | 0 | 0 | 0 | 0 | 0 | 4 |
| Technical notes | 17 | 23 | 17 | 19 | 19 | 5 | 21 |
| HDFS logs | 32 | 32 | 32 | 32 | 32 | 32 | 0 |
| Agent histories | 1 | 17 | 1 | 4 | 4 | 1 | 13 |
| Web passages | 9 | 26 | 9 | 22 | 21 | 15 | 7 |
| Report tables | 31 | 31 | 31 | 31 | 31 | 28 | 3 |

Only Evidence exceeded the target among goal policies. No goal policy kept every marked turn in any of the 32 meeting excerpts under this budget. Full coverage can be infeasible when the marked passages themselves consume too many tokens.

## Downstream QA without a cap

| Policy | Multi-hop | English | DE + ES | All F1 | Exact / 96 | Reader prompt |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 70.52 | 91.04 | 79.04 | 80.20 | 63 | 68,285 |
| Sentence | 82.29 | 87.92 | 74.98 | 81.73 | 65 | 19,279 |
| Paragraph | 80.73 | 91.04 | 79.04 | 83.60 | 66 | 28,340 |
| Two-stage | 80.21 | 87.92 | 74.98 | 81.03 | 65 | 19,021 |
| Adaptive | 83.85 | 91.04 | 79.04 | 84.65 | 67 | 28,655 |
| Selective | 83.85 | 94.17 | 75.91 | 84.65 | 67 | 24,702 |
| Evidence | 83.33 | 94.17 | 73.57 | 83.69 | 67 | 23,689 |

Adaptive and Selective tied on the pooled F1 score. The latter saved 3,953 reader prompt tokens and changed outcomes in opposite directions for English and translated single passages. Adaptive beat Two-stage on five questions and lost on one by F1. The paired mean change was +3.61 points (95% interval +0.49 to +7.64). With only 32 questions per workload and a single reader, small differences require replication. The reader can also answer some questions from prior knowledge even when the context is empty.

## Matched short-input panel

| Policy | Coverage | Density | Complete | Empty | Tokens cut | Calls | Fallback / skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 100.00 | 21.11 | 22 | 0 | 0.00 | 0 | 0 |
| Sentence | 84.59 | 42.97 | 13 | 0 | 49.23 | 25 | 0 |
| Paragraph | 99.18 | 39.52 | 20 | 0 | 39.52 | 22 | 0 |
| Two-stage | 84.41 | 43.10 | 13 | 0 | 49.44 | 25 | 0 |
| Adaptive | 99.18 | 39.52 | 20 | 0 | 39.52 | 22 | 0 |
| Selective | 99.15 | 39.52 | 19 | 0 | 39.53 | 30 | 0 |
| Evidence | 95.96 | 39.57 | 17 | 0 | 40.79 | 38 | 0 |
| Inline cleanup | 98.56 | 21.34 | 15 | 0 | 2.98 | 25 | 0 |
| Paragraph cleanup | 95.08 | 20.91 | 19 | 0 | 2.73 | 22 | 0 |
| Two-stage cleanup | 98.68 | 21.28 | 15 | 0 | 2.66 | 28 | 0 |
| Guarded | 92.25 | 22.04 | 14 | 0 | 11.95 | 56 | 0 |
| Single-pass | 91.93 | 21.92 | 14 | 0 | 11.97 | 23 | 0 |
| Keep-veto | 92.22 | 21.53 | 14 | 0 | 10.01 | 54 | 0 |
| Block-first | 94.62 | 22.04 | 15 | 0 | 10.51 | 61 | 0 |
| Experimental preserve facts | 100.00 | 21.11 | 22 | 0 | 0.03 | 22 | 0 |
| Experimental task focused | 99.97 | 21.30 | 21 | 0 | 2.14 | 22 | 0 |

All rows use the same two shortest inputs per workload. The last six strategies ran only on this panel. The experimental preservation policy achieved full coverage with almost no compression. Among the four additional cleanup strategies, single-pass removed the most tokens with the fewest requests, while block-first preserved more marked text. These are exploratory observations from short inputs.

## Limits

The sources include real documents, questions and logs, plus model-generated SWE-agent actions on real repositories. The suite uses deterministic, eligible slices. It is not a random sample of all user traffic. Annotations vary in completeness, multilingual coverage is limited to two translated languages and the web task uses retrieved passages. The published results are for one local model pair. No production code, provider choice, public mode or version changed in this study.
