# Provenance

The two folders of this repository are a byte copy from
[freemocap/skellytracker](https://github.com/freemocap/skellytracker), branch `development`, commit
`d683dda4` (2026-12-01).

| Folder here | Path in skellytracker |
|---|---|
| `dlc_training/` | `tools/dlc_training/` |
| `dlc_inference/` | `tools/dlc_inference/` |

`LICENSE` is the license file of skellytracker at that commit (AGPL-3.0-or-later).

Changes after the copy: absolute paths in a user folder are replaced with `<user-folder>`, and
`dlc_training/finalize_recording.py` takes the skellyforge tools folder as `--forge-tools`. No other
copied file is changed. The work that is still open:

- The DLC model goes through the model addition workflow of the exporter guide. The plan is
  "Later item C" of `specs/sidecar-implementation-plan.md` in skellytracker.
- These related files stayed in skellytracker at that commit. This repository has no copy:
  `skellytracker/core/detectors/keypoint_detectors/dlc/`, `skellytracker/core/config/dlc_import.py`,
  `skellytracker/core/config/dlc_conversion.py`, the tests `skellytracker/tests/test_dlc_*.py`, and
  `rearchitecture-docs/skellytracker-architecture/dlc-independent-inference.md` and
  `dlc-tracker-research.md`.

## Citations

`CITATIONS.md`, `tools/check_references.py` and `tools/test_references.py` are byte copies of the
same files of skellytracker at that commit. `references.bib` holds the 32 entries of the upstream
`references.bib` that only the DLC files cite (64 entries there). No entry is changed. skellytracker
keeps the other 32 entries (skellytracker ADR-S3VQ).

`python -B tools/check_references.py` prints "32 references; 0 errors", and the 8 tests of
`tools/test_references.py` pass.

## Research notes

`research/dlc-tracker-research.md` and `research/dlc-independent-inference.md` are copies of
the two files of that name in `rearchitecture-docs/skellytracker-architecture/` of skellytracker at
that commit.
