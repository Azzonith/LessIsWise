# Unified v0.5.0 across 11 domains

[Protocol and reproduction](cross_domain/README.md#unified-v050) · [Aggregate data](results/unified-v0.5.0.json) · [Source hashes](cross_domain/fresh.json) · [Previous study](CROSS_DOMAIN.md)

**Unified is the only public planner in v0.5.0.** It starts from Adaptive's source-aware selection. For a single prose block it directly scores sentences. For larger inputs it can stop after block selection, check long or uncertain prose, or refine to fit a target. Cleanup uses the same public interface with no goal.

## What changed

**Unified preserved more reference text than the former Two-stage default in both settings.** Uncapped, it retained every labeled character on 579 of 704 inputs, up from 471. That gain came from 112 newly complete cases and four regressions. It also kept more unmarked text. Coverage rose 4.39 percentage points, density fell 2.95 points and the percentage of tokens removed fell 5.38 points. The advantage persisted outside HotpotQA, with 93.61% coverage versus 89.69% across the other 640 inputs.

**Adaptive remains the stronger uncapped baseline for retention and inference cost.** Unified removed 49.48% of tokens per input versus 37.67% for Adaptive, at the cost of 281 additional requests, 0.33 points of coverage and 11 fewer completely preserved inputs. It sent 17,523 fewer document tokens downstream in total. The uncapped reader F1 difference of −1.86 points has an interval that includes zero. Against Selective, Unified saved 194 calls while achieving similar average coverage and density.

**At half budget, overrun handling explains much of the apparent QA advantage.** Unified had no empty outputs and 11 overruns. Adaptive had eight empty outputs and no overruns. On the 693 inputs both fit, coverage was 83.06% versus 83.01%. Unified used 126 fewer requests, cut 1.85 percentage points more tokens and had the same number of exact answers. The comparison below separates full-sample results from matched fits.

**Recommendation.** Keep one public planner. The most useful next experiment is to reduce discretionary second passes on long prose while measuring lost context and total inference work. The next budget experiment should test safe boundaries inside long sentences and quoted passages. Keep the current overrun warning until those cuts can be validated. Evaluate both changes on a new sample. An English reference cue alone cannot reliably recover dependencies across languages.

## Study design

The follow-up doubles the original sample to **704 fresh inputs**, 64 per workload. The main comparison uses the same inputs for nine historical configurations and Unified with and without a goal. Each runs uncapped and at half the original token count, rounded down. Six additional historical strategies run uncapped on the four shortest inputs per workload. Their 44-input results are useful for screening only. All 15,752 outputs passed source-map validation and exact token recounting.

The baseline used the pinned v0.4.0 wheel. Both versions ran locally with Flash v1.3 BF16 isolated. Identical request reuse saved work across policies and versions. Tables charge each configuration for the requests it would make independently. The final matrix used 5,661 uncached Flash requests, including 99 additional requests to score Unified. An interrupted meeting input was archived and its paired block repeated. The final main matrix had no skipped, fallback or partially assessed outputs. The historical short panel includes two no-candidate skips. Provider times in the aggregate are diagnostic because caching and machine load varied.

The local Qwen3.5-4B reader evaluated 1,063 distinct question/context combinations, including original contexts for all 192 QA questions. Answer F1 applies to those questions alone. QA prompt counts use the reader tokenizer. Document token counts use `o200k_base`.

**Coverage** measures the percentage of labeled non-space characters preserved at their original offsets. **Density** measures their percentage of the retained text, a precision proxy. Some labels are short answer strings and others are full passages. Unmarked material may be useful. **Complete** counts inputs with every labeled character intact. **Complete + fit** also requires staying within the target. **Tokens cut** is the mean percentage saved per input. The balanced sample gives equal weight to all domains. Cleanup has no task information, so its score measures incidental retention. These labels do not measure boilerplate removal.

Inputs exclude earlier normalized texts and task IDs. Some workloads use different splits or source windows. They share source families with the original study. Meeting excerpts, generated agent histories, flattened tables and mechanically labeled email questions each test a limited aspect of their domain. The study evaluates a fixed planner and cannot attribute a result to an individual heuristic.

## Unlimited

| Policy | Coverage | Density | Tokens cut | Complete | Empty | Calls | Flash input | Answer F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 100.00 | 19.10 | 0.00 | 704 | 0 | 0 | 0 | 82.90 |
| **Unified** | 93.92 | 36.75 | 49.48 | 579 | 0 | 992 | 1,342,263 | 82.80 |
| Sentence | 86.33 | 39.51 | 57.87 | 437 | 4 | 971 | 1,491,690 | 81.40 |
| Paragraph | 92.91 | 35.12 | 38.10 | 579 | 9 | 711 | 948,494 | 84.66 |
| Two-stage | 89.53 | 39.69 | 54.87 | 471 | 6 | 1,013 | 1,537,131 | 82.37 |
| Adaptive | 94.25 | 35.61 | 37.67 | 590 | 0 | 711 | 948,494 | 84.66 |
| Selective | 93.86 | 36.71 | 42.84 | 574 | 0 | 1,186 | 1,463,224 | 84.40 |
| Evidence | 94.07 | 37.46 | 44.80 | 572 | 0 | 1,439 | 1,710,361 | 84.25 |
| **Unified cleanup** | 97.47 | 19.31 | 3.86 | 538 | 0 | 971 | 1,658,429 | 82.90 |
| Inline cleanup | 97.47 | 19.31 | 3.86 | 538 | 0 | 971 | 1,658,429 | 82.90 |
| Paragraph cleanup | 97.90 | 19.25 | 2.87 | 621 | 0 | 711 | 1,036,298 | 82.90 |
| Two-stage cleanup | 97.88 | 19.31 | 3.41 | 559 | 0 | 1,180 | 2,079,631 | 82.90 |

### By workload

| Workload | Unified coverage | Adaptive | Two-stage | Unified density | Tokens cut | Calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Multi-hop QA | 97.04 | 97.04 | 87.97 | 38.07 | 78.74 | 65 |
| English QA | 100.00 | 100.00 | 100.00 | 8.56 | 63.45 | 64 |
| German and Spanish QA | 98.44 | 100.00 | 95.31 | 8.13 | 64.23 | 65 |
| Support forum | 94.69 | 94.69 | 90.06 | 46.80 | 5.73 | 114 |
| Email threads | 94.75 | 95.11 | 86.22 | 31.01 | 63.78 | 83 |
| Meetings | 74.32 | 74.48 | 73.05 | 51.85 | 48.17 | 102 |
| Technical documents | 96.96 | 96.96 | 98.18 | 24.58 | 20.35 | 113 |
| System logs | 100.00 | 100.00 | 100.00 | 99.17 | 65.74 | 64 |
| Agent history | 98.83 | 99.23 | 85.89 | 42.77 | 11.65 | 157 |
| Web retrieval | 84.74 | 85.85 | 75.27 | 20.38 | 41.56 | 101 |
| Financial tables | 93.40 | 93.40 | 92.90 | 32.93 | 80.92 | 64 |

Unified retained all labeled text in English single-passage QA and system logs. Meetings had the lowest coverage even without a cap. The reference there is an annotated span of conversation, which can include surrounding context omitted by a focused extract.

### Reader and total work

| Policy | Exact / 192 | Answer F1 | Reader prompt tokens | Extract tokens, all domains | Refined inputs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 136 | 82.90 | 127,553 | 459,579 | 0 |
| **Unified** | 137 | 82.80 | 42,564 | 220,925 | 234 |
| Sentence | 133 | 81.40 | 34,434 | 174,037 | 0 |
| Paragraph | 139 | 84.66 | 58,841 | 236,726 | 0 |
| Two-stage | 135 | 82.37 | 36,137 | 198,104 | 212 |
| Adaptive | 139 | 84.66 | 59,836 | 238,448 | 0 |
| Selective | 138 | 84.40 | 49,207 | 226,963 | 425 |
| Evidence | 138 | 84.25 | 46,598 | 223,777 | 561 |
| **Unified cleanup** | 136 | 82.90 | 127,528 | 436,476 | 0 |

All 704 inputs contained 459,579 document tokens. Unified kept 220,925, a 51.93% reduction when weighted by input length. The 49.48% in the main table weights each input equally. The reader sees only the QA subset.

## Half the input tokens

| Policy | Coverage | Density | Tokens cut | Complete | Complete + fit | Over | Empty | Calls | Flash input | Answer F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Unified** | 83.18 | 38.09 | 64.21 | 433 | 423 | 11 | 0 | 1,067 | 1,461,806 | 82.25 |
| Sentence | 77.78 | 40.81 | 68.90 | 357 | 357 | 0 | 14 | 971 | 1,491,690 | 77.53 |
| Paragraph | 62.71 | 35.68 | 73.23 | 353 | 353 | 0 | 143 | 711 | 948,494 | 34.98 |
| Two-stage | 79.13 | 40.80 | 67.74 | 374 | 374 | 0 | 16 | 1,013 | 1,537,131 | 78.50 |
| Adaptive | 81.85 | 37.69 | 63.52 | 419 | 419 | 0 | 8 | 1,204 | 1,561,422 | 78.78 |
| Selective | 81.65 | 38.51 | 63.91 | 413 | 413 | 0 | 8 | 1,320 | 1,644,332 | 79.04 |
| Evidence | 86.49 | 38.06 | 58.08 | 447 | 378 | 176 | 0 | 1,849 | 2,942,889 | 83.71 |
| **Unified cleanup** | 60.38 | 21.15 | 50.31 | 224 | 206 | 18 | 0 | 971 | 1,658,429 | 55.86 |
| Inline cleanup | 59.53 | 21.13 | 51.16 | 218 | 206 | 12 | 6 | 971 | 1,658,429 | 53.25 |
| Paragraph cleanup | 46.79 | 19.23 | 62.11 | 208 | 199 | 9 | 128 | 711 | 1,036,298 | 25.24 |
| Two-stage cleanup | 59.26 | 21.06 | 51.20 | 215 | 206 | 12 | 6 | 1,180 | 2,079,631 | 53.25 |

Unified achieved the most complete in-budget outputs of the main goal-directed configurations, 423. Evidence had higher raw coverage and answered more accurately on average. Its 176 overruns and 1,849 pruning requests make that result expensive under a tight token limit. No-goal cleanup retained 60.38% of task references at this budget, compared with 97.47% uncapped. Providing a goal matters when removing this much text.

### By workload

| Workload | Unified coverage | Adaptive | Two-stage | Unified density | Tokens cut | Calls | Over |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Multi-hop QA | 97.04 | 97.04 | 87.97 | 38.57 | 79.28 | 65 | 0 |
| English QA | 98.44 | 90.62 | 90.62 | 9.32 | 68.33 | 64 | 7 |
| German and Spanish QA | 92.19 | 87.50 | 82.81 | 8.67 | 70.71 | 65 | 4 |
| Support forum | 50.53 | 51.96 | 52.01 | 46.61 | 51.48 | 128 | 0 |
| Email threads | 93.86 | 93.86 | 85.82 | 32.18 | 68.06 | 83 | 0 |
| Meetings | 67.08 | 68.77 | 67.59 | 53.78 | 57.14 | 120 | 0 |
| Technical documents | 83.19 | 81.04 | 80.91 | 31.87 | 53.19 | 131 | 0 |
| System logs | 97.90 | 97.95 | 97.90 | 99.17 | 67.08 | 64 | 0 |
| Agent history | 66.95 | 64.66 | 64.35 | 43.41 | 52.07 | 177 | 0 |
| Web retrieval | 74.45 | 73.60 | 67.56 | 22.14 | 56.89 | 106 | 0 |
| Financial tables | 93.40 | 93.40 | 92.90 | 33.25 | 82.06 | 64 | 0 |

Every Unified overrun occurred on single-passage QA. Seven were English and four were German or Spanish. The overruns ranged from 7 to 137 tokens. Six inputs formed a single indivisible scoring unit. Each overrun kept a nonempty passage. Ten preserved the entire labeled reference. Check the exact budget report before forwarding an extract to a reader with a strict context limit.

The weakest result was support. The reference is the whole accepted answer, which occupied more than half of the source characters in 31 of 64 cases. Character share does not by itself establish whether the token budget could fit the answer. Agent histories and meeting excerpts also lost substantial reference text.

### Reader and total work

| Policy | Exact / 192 | Answer F1 | Reader prompt tokens | Extract tokens, all domains | Refined inputs |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Unified** | 136 | 82.25 | 41,161 | 159,467 | 279 |
| Sentence | 127 | 77.53 | 31,736 | 137,039 | 0 |
| Paragraph | 55 | 34.98 | 32,523 | 135,707 | 0 |
| Two-stage | 129 | 78.50 | 33,439 | 146,541 | 212 |
| Adaptive | 130 | 78.78 | 42,520 | 161,313 | 409 |
| Selective | 130 | 79.04 | 39,512 | 158,064 | 525 |
| Evidence | 139 | 83.71 | 40,788 | 173,864 | 562 |
| **Unified cleanup** | 93 | 55.86 | 71,931 | 231,694 | 0 |

One multilingual reader response reached the 96-token generation limit and scored as an empty prediction. The same context occurred in Paragraph and Paragraph cleanup. All Unified predictions finished normally.

### Comparing only cases that fit

These three arms fit the same 693 inputs, including 181 QA questions. Each comparison uses identical cases. This excludes every Unified overrun.

| Policy | Coverage | Density | Tokens cut | Complete | Calls | Exact / 181 | Answer F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Unified** | 83.06 | 38.65 | 64.92 | 423 | 1,056 | 129 | 82.54 |
| Adaptive | 83.01 | 38.28 | 63.07 | 418 | 1,182 | 129 | 82.93 |
| Two-stage | 80.24 | 41.45 | 67.28 | 373 | 1,002 | 127 | 82.08 |

Requiring all seven main goal policies to fit leaves 528 inputs, including 173 QA questions. This subset favors easier inputs and changes the domain mix.

| Policy | Inputs | Coverage | Density | Tokens cut | Complete | Answer F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Unified** | 528 | 87.54 | 38.89 | 68.96 | 379 | 82.96 |
| Sentence | 528 | 81.87 | 42.24 | 73.52 | 314 | 81.40 |
| Paragraph | 528 | 63.26 | 35.17 | 77.54 | 278 | 37.00 |
| Two-stage | 528 | 84.07 | 42.29 | 71.97 | 334 | 82.48 |
| Adaptive | 528 | 87.66 | 38.23 | 66.61 | 379 | 83.36 |
| Selective | 528 | 87.39 | 39.34 | 67.13 | 373 | 83.65 |
| Evidence | 528 | 87.79 | 39.82 | 67.28 | 378 | 84.26 |

## Paired differences

Values are Unified minus each baseline, in percentage points, calculated before rounding the underlying means. Parentheses show exploratory 95% percentile intervals from 2,000 paired resamples within domains. They describe the full sample, including over-budget outputs. Answer F1 uses the three QA domains.

| Budget | Baseline | Coverage | Density | Tokens cut | Answer F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| Unlimited | Two-stage | +4.39 (+3.31 to +5.50) | -2.95 (-3.76 to -2.04) | -5.38 (-6.14 to -4.64) | +0.43 (-1.39 to +2.26) |
| Unlimited | Adaptive | -0.33 (-0.67 to -0.09) | +1.14 (+0.92 to +1.37) | +11.81 (+11.00 to +12.59) | -1.86 (-4.37 to +0.37) |
| Unlimited | Selective | +0.06 (-0.32 to +0.37) | +0.04 (-0.34 to +0.39) | +6.65 (+5.78 to +7.59) | -1.60 (-4.33 to +0.84) |
| Unlimited | Evidence | -0.15 (-0.60 to +0.24) | -0.71 (-1.15 to -0.25) | +4.68 (+3.91 to +5.51) | -1.44 (-3.67 to +0.52) |
| Half | Two-stage | +4.05 (+2.58 to +5.49) | -2.72 (-3.61 to -1.81) | -3.53 (-4.35 to -2.68) | +3.76 (+0.46 to +7.37) |
| Half | Adaptive | +1.33 (+0.19 to +2.43) | +0.40 (0.00 to +0.78) | +0.69 (-0.25 to +1.49) | +3.48 (+0.01 to +7.17) |
| Half | Selective | +1.53 (+0.35 to +2.68) | -0.43 (-0.94 to +0.06) | +0.30 (-0.61 to +1.14) | +3.22 (-0.62 to +7.02) |
| Half | Evidence | -3.31 (-4.54 to -2.11) | +0.03 (-0.63 to +0.75) | +6.13 (+5.38 to +6.94) | -1.46 (-3.91 to +0.80) |

## Matched short panel

These are the four shortest inputs per domain, including 12 reader questions. The panel covers all 15 historical configurations alongside Unified and its no-goal use. It overrepresents short texts and cannot establish how the additional strategies behave on long inputs.

| Policy | Coverage | Density | Tokens cut | Complete | Empty | Calls | Flash input | Answer F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 100.00 | 24.77 | 0.00 | 44 | 0 | 0 | 0 | 90.00 |
| **Unified** | 96.54 | 43.33 | 43.64 | 40 | 0 | 57 | 45,545 | 90.00 |
| Sentence | 92.37 | 48.48 | 50.75 | 32 | 0 | 45 | 49,079 | 81.67 |
| Paragraph | 94.26 | 39.94 | 33.69 | 39 | 1 | 44 | 36,076 | 90.00 |
| Two-stage | 92.41 | 47.96 | 49.87 | 33 | 0 | 46 | 50,260 | 81.67 |
| Adaptive | 96.54 | 41.97 | 33.31 | 40 | 0 | 44 | 36,076 | 90.00 |
| Selective | 96.54 | 43.94 | 34.28 | 40 | 0 | 65 | 49,757 | 90.00 |
| Evidence | 96.54 | 44.94 | 38.86 | 40 | 0 | 81 | 58,309 | 90.00 |
| Experimental task focused | 99.57 | 24.88 | 1.03 | 42 | 0 | 43 | 185,385 | 90.00 |
| **Unified cleanup** | 98.17 | 25.17 | 3.75 | 37 | 0 | 45 | 55,569 | 90.00 |
| Inline cleanup | 98.17 | 25.17 | 3.75 | 37 | 0 | 45 | 55,569 | 90.00 |
| Paragraph cleanup | 98.23 | 24.87 | 2.98 | 41 | 0 | 44 | 40,840 | 90.00 |
| Two-stage cleanup | 98.17 | 25.15 | 3.68 | 37 | 0 | 46 | 56,848 | 90.00 |
| Guarded | 86.81 | 24.88 | 15.30 | 34 | 1 | 106 | 325,657 | 65.00 |
| Single-pass | 88.59 | 24.68 | 15.40 | 36 | 1 | 44 | 205,874 | 73.33 |
| Keep-veto | 92.64 | 25.09 | 9.89 | 33 | 0 | 105 | 368,868 | 90.00 |
| Block-first | 91.41 | 24.88 | 9.11 | 36 | 0 | 116 | 331,152 | 81.67 |
| Experimental preserve facts | 100.00 | 24.88 | 0.23 | 44 | 0 | 43 | 129,952 | 90.00 |
