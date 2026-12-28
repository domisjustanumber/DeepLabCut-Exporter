# Provenance

`main` holds a copy of `tools/dlc_training/` and `tools/dlc_inference/` of
[freemocap/skellytracker](https://github.com/freemocap/skellytracker), branch `development`, commit `d683dda4`
(2026-12-01). This branch uses neither of them
([ADR-RG8Q](decisions/entries/RG8Q-the-users-example-project-and-the-pins-of-the-import.md)).

These files are copies from that commit:

- `LICENSE` (AGPL-3.0-or-later).
- `research/dlc-tracker-research.md` and `research/dlc-independent-inference.md`, from
  `rearchitecture-docs/skellytracker-architecture/`. Absolute paths in a user folder are replaced with `<user-folder>`.
- The 32 entries of `references.bib` that only the DLC files cite. No entry is changed. `CITATIONS.md` and the check
  tools come from the bootstrap kit.
