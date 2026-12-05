# Small encoder feasibility and quality reference

Researched 2026-11-08. This records a possible next architecture, not an implemented model or a new speed result.

Follow-up: [PPLX Decider Flash was tested through llama.cpp](PPLX_FLASH_EVALUATION.md). It is another 4B decision model, rather than the compact encoder proposed here. Its tested Q8 configuration did not improve the email's speed/quality tradeoff.

## User calibration

Explicit clarification (2026-11-08): there is no target deletion percentage. If a message consists almost entirely of important details, retaining most of it is correct; routine greetings and sign-offs should still be removable. Evaluate the value of what is removed and preserved, not progress toward a fixed length.

The user considers the earlier result removing roughly 45% of the supplied support email solid. Use its cleanup behavior as the quality reference when testing faster alternatives. For the exact Markdown source, the guarded artifact in ignored `benchmark-results/keep-markdown-current.md` removes 44.3% of characters (2,761 to 1,538); the newer keep-veto result removes 35.6% (to 1,779). Earlier plain-text measurements have different lengths and must not be mixed with this comparison.

This is a preference for the earlier output's balance of removal and retention, not a request to delete 45% of every document. The amount of removable material varies. Preserve actionable meaning, constraints, quoted evidence and coherent readable passages; evaluate incidental background in line with the approved output. The older artifact omits office relocation, which our current diagnostic labels call required. That label needs review against the user's calibration before it is treated as a release blocker. The two earlier Markdown variants also have similar sizes but different retained content; a reduction percentage alone does not approve every variant or deletion.

## Why a different ML model could help

Decider is already a machine-learning model. The architectural alternative is a smaller bidirectional encoder fine-tuned to label text for extraction. It would read a document chunk and score all sentence/clause positions together, instead of running many separately instructed decision branches. Shared document context matters: a secondary request, a negation, or a pronoun cannot reliably be judged from isolated keywords.

Start with coherent passage selection. Keep the existing exact source extraction, whitespace handling, source maps and HTML diff. Token-level shortening can be evaluated separately after passage quality is established. A retained source substring can still lose meaning through deletion, so an extractive model does not guarantee semantic preservation.

Two relevant starting points:

- [LLMLingua-2 paper](https://arxiv.org/abs/2403.12968): learns token-preservation labels using a smaller Transformer encoder and full bidirectional context. It establishes a relevant approach; its published speed ratios are not measurements of LessIsWise or this hardware. Microsoft's [training code](https://github.com/microsoft/LLMLingua/tree/main/experiments/llmlingua2) supports constructing and training a custom compressor. Its [mBERT checkpoint](https://huggingface.co/microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank) is already fine-tuned for compression.
- [ModernBERT-base model card](https://huggingface.co/answerdotai/ModernBERT-base): a 149-million-parameter encoder with an 8,192-token native context. It is a backbone, not a ready-made compressor; passage/token selection requires fine-tuning a classification head. Its size is substantially below our 4B model, but latency does not scale directly with parameter count.

Faster inference is a credible hypothesis because this removes repeated question instructions and scores many positions in one encoder evaluation per chunk. Better quality would come from training on the desired cleanup policy, including reviewed counterexamples, rather than from encoder size alone. Both gains still need measurement on this machine.

## Existing local evidence

We already evaluated the larger LLMLingua-2 XLM-RoBERTa checkpoint with eight CPU threads. On 20 short synthetic evaluation messages, warm compression medians were about 0.60 seconds versus 1.87 seconds for the then-current guarded LessIsWise configuration. These are historical observations of different runtimes on short inputs, not a speed estimate for the full support email.

Quality was mixed. At roughly matched output sizes, the separate reader achieved 57/60 exact answers versus 58/60 on unpruned and LessIsWise contexts; inspection found that the extra mismatch was an equivalent abstention, not demonstrated lost meaning. At its aggressive keep-50 setting, LLMLingua-2 achieved 43/60, including 15 newly incorrect answers relative to the original. Earlier inspected outputs also dropped an upper-bound qualifier and a negation in quoted evidence. Therefore off-the-shelf replacement has not demonstrated both better speed and the desired quality.

See the [local downstream evaluation](../benchmarks/PASSAGE_QUALITY.md), [compression evidence](../benchmarks/results/passage-qa-llmlingua-v1.json), and [initial inspected examples](../benchmarks/COMPETITOR_COMPARISON.md). Wording-check failures must not be equated with lost facts.

## Next experiment

1. Use the user-approved earlier cleanup as a development reference. Review the relevance labels, and collect additional human-reviewed source/deletion pairs across document types. Model-generated edits can seed labels but must be reviewed; reproducing every teacher mistake is not the goal.
2. Benchmark a pretrained compressor as a baseline, then fine-tune a compact encoder for coherent passage selection. Score passages jointly within document chunks. Preserve the existing cleanup-option distinctions in the training examples and evaluation.
3. Freeze separate documents for evaluation. Compare useful removal at matched retention and matched output sizes, with manual semantic review and downstream questions covering negation, numbers, secondary requests and references. Do not tune thresholds on the held-out documents or treat a fixed deletion percentage as success.
4. Measure warm end-to-end p50/p95 latency on the support email and longer inputs, plus cold loading and memory separately. Subsecond processing of this email is an experiment target, not a guarantee. Measure complete extraction/rendering time, not just the neural forward pass.

The Windows/AMD runtime must be checked independently; the existing quantized Qwen/Vulkan worker is not automatically an encoder backend. Start in an isolated environment without changing the running app. Inputs beyond an encoder's context need an explicit chunking/overlap policy and boundary-quality checks; they cannot be silently truncated.

No training, model download, runtime replacement or application-default change was performed for this research.
