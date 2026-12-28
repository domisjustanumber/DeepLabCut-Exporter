# 071F — Dependencies, environments and folders

**Status:** superseded by [KCS2](KCS2-convert-the-project-of-a-user-and-train-nothing.md), 2026-12-27.

## Decision

1. **skellytracker** comes from GitHub at commit `54c3891f7a9e5d68b45d9a1d595d5124aaedbe51`. The commit
   of the spec text is skellyspecs `1afdfa1ec4c22b30463aa90953e4821aa6da359e`. Both are on the branch
   `dom/more-models`. The pin moves when the heatmap decode is in skellytracker.
2. **Two environments.** The root `pyproject.toml` is the exporter environment. `training/pyproject.toml`
   is the DLC environment: training, the raw export and the reference values use it. Both run Python
   3.13.18.
3. **Folders.** `deeplabcut_exporter/` is the package, and it never imports DLC. `training/` holds each
   program that needs DLC: the training command and the raw export. `training/projects/<name>/` holds the
   scripts of one project. A DLC project with no scripts of its own needs no folder here. A project folder
   holds only work on a DLC model (user). The other experiments of Benchy are deleted, and
   [a note](../../research/benchy-other-models.md) keeps their conclusions.
4. **Data.** Images, videos, checkpoints and DLC projects stay outside git.

## Reason

- DLC and skellytracker need different versions of shared packages, for example numpy.
- The scripts of the Benchy experiment import each other by file name, so they stay in one folder.
