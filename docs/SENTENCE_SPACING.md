# Spacing after sentence deletion

Updated 2026-10-25. Passage audit reports now identify renderer
`source-passage-whitespace-v1`. This changes deletion-boundary whitespace;
the `shared-span-actions-v3` model questions and thresholds are unchanged.

## Fixed cases

Several complete sentences on one physical line could all be removed while their
line and paragraph separators survived. Each deletion previously inspected the
original line independently, so none recognized that the combined deletions
emptied it. A last-sentence deletion could also leave its preceding space at the
end of a retained paragraph. Deleted final paragraphs stranded blank lines.

Whole-sentence deletions separated only by unprotected horizontal whitespace are
now grouped before their line padding is assigned. Separate paragraphs keep
their existing boundary when each retains text. An emptied line owns its
following blank separators; an entirely deleted opening owns its leading
padding. A deleted tail retains at most one original line break at that boundary.
Existing trailing spaces on the preceding retained line remain, since those can
be significant Markdown or code.

The implementation expands source deletion ranges and copies retained slices.
It preserves indentation, internal spacing, code/list layout, Unicode and original
line-ending sequences. Exact caller-protected whitespace takes priority over
tidying. Inputs with no accepted deletions are returned unchanged. Optional word
mode starts from this corrected passage output.

## Verification

The reported long support-message example reproduced two oversized newline runs
and one trailing horizontal-space run, both with and without contact cleanup.
Replaying exactly the same model decisions removed five redundant whitespace
characters in each result and left every retained non-whitespace character
unchanged. Source maps remained valid. The source and full outputs are kept in
the ignored local `benchmark-results/` directory; the
[source-free verification summary](../benchmarks/results/sentence-spacing-v1.json)
records hashes and formatting checks.

Regression tests cover multi-sentence paragraph deletion, trailing sentences,
several deleted tail paragraphs, leading padding before indented code, separate
retained paragraphs, Markdown hard breaks, protected whitespace, untouched
formatting and mixed newline layouts. A property test checks that varied sentence
selections cannot change retained non-whitespace content. Both fast passage mode
and the optional word stage retain their original mapping/validation contracts.
All 343 automated tests, Ruff, formatting and mypy pass. A live word-mode run on
the same input also has no oversized newline runs or trailing horizontal spaces.
Replaying the frozen 20-message QA contexts preserves all 80 required fragments
and every retained non-whitespace character, with valid source maps.

The [earlier passage-quality and QA report](../benchmarks/PASSAGE_QUALITY.md)
predates this renderer fix; its saved texts and measured token counts remain
historical observations. This fix does not establish new semantic-quality or
timing claims.
