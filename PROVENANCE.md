# Provenance

The training code of this repository is a copy from
[freemocap/skellytracker](https://github.com/freemocap/skellytracker), branch `development`, commit
`d683dda4` (2026-12-01).

| Folder here | Path in skellytracker |
|---|---|
| `training/projects/benchy/`, `training/projects/openfield-mouse/` | `tools/dlc_training/` |

The commit `36eb0c7` of this repository also has a copy of `tools/dlc_inference/`. This branch does not use it.

`LICENSE` is the license file of skellytracker at that commit (AGPL-3.0-or-later).

Changes after the copy:

- Absolute paths in a user folder are replaced with `<user-folder>`.
- `training/projects/benchy/finalize_recording.py` takes the skellyforge tools folder as `--forge-tools`.
- `training/pyproject.toml` runs Python 3.13.18.
- The YOLO comparison, the direct pose network and the screening dashboard of Benchy are deleted.
  [`research/benchy-other-models.md`](research/benchy-other-models.md) keeps their conclusions.

Not copied:

- These related files stayed in skellytracker at that commit. This repository has no copy:
  `skellytracker/core/detectors/keypoint_detectors/dlc/`, `skellytracker/core/config/dlc_import.py`,
  `skellytracker/core/config/dlc_conversion.py`, the tests `skellytracker/tests/test_dlc_*.py`, and
  `rearchitecture-docs/skellytracker-architecture/dlc-independent-inference.md` and
  `dlc-tracker-research.md`.

## Citations

`references.bib` holds the 32 entries of the upstream `references.bib` that only the DLC files cite.
No entry is changed. `CITATIONS.md` and the check tools come from the bootstrap kit.

## Research notes

`research/dlc-tracker-research.md` and `research/dlc-independent-inference.md` are copies of
the two files of that name in `rearchitecture-docs/skellytracker-architecture/` of skellytracker at
that commit.
