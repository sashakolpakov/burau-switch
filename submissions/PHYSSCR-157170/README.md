# Physica Scripta submission PHYSSCR-157170

Submission package for *Burau representation, Squier's form, and non-Abelian
anyons*. The documents are the November 17, 2026 revision, checked again on
November 28 and integrated into this repository on November 30.

## Journal upload files

The `upload/` directory contains the same files as
`~/Downloads/PHYSSCR-157170-submission/` at integration. Their contents and the
complete bundle were verified by SHA-256.

| Purpose | File |
| --- | --- |
| Revised manuscript, 16 pages | [main_burau_1.pdf](upload/main_burau_1.pdf) |
| Response to the two JPCO reports, 5 pages | [response_to_referees.pdf](upload/response_to_referees.pdf) |
| Accompanying editorial letter, 1 page | [editorial_letter.pdf](upload/editorial_letter.pdf) |
| Manuscript LaTeX source, bibliography, and figure | [manuscript_source.zip](upload/manuscript_source.zip) |
| Accompanying reproducibility code and results | [supplementary_code.zip](upload/supplementary_code.zip) |
| File descriptions | [UPLOAD_README.txt](upload/UPLOAD_README.txt) |

The [complete submission bundle](PHYSSCR-157170-submission.zip) contains these
six files. The upload set excludes the original manuscript and internal review
drafts and build logs.

## Editable sources and rebuilding

The `source/` directory contains the manuscript, bibliography, figure, and both
letters as editable LaTeX. Build all three PDFs from the repository root with:

```sh
make -C submissions/PHYSSCR-157170/source
```

This requires `latexmk`, `pdflatex`, and `biber`, with the LaTeX packages used
by the sources. The manuscript builds first because the letters import its
equation, theorem, and section labels. Rebuilt PDFs appear in `source/`;
`upload/` preserves the checked submission snapshot.

The manuscript's `source/pics_burau/` contains the single stored figure.
The repository's root `pics_burau` link points to that directory, so running
the reproducer updates the figure used by the manuscript.

The supplementary archive contains the code, pinned requirements, and
results. Running it generates `pics_burau/witness_gap_summary.png`; the
generated image is omitted from that archive because the manuscript source
archive already includes it. The packaged README omits the separate
follow-on research programs. Run the code as described in the
[repository README](../../README.md).

Verify the stored package files with:

```sh
cd submissions/PHYSSCR-157170
shasum -a 256 -c SHA256SUMS
```

When revising this package, update the sources, PDFs, ZIP files, and checksum
record together.
