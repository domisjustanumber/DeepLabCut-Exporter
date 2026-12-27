# 80CM — Kit version, skipped units and kit answers

**Status:** accepted, 2026-12-27 (the answers of the user for the other exporters; a session applied them here).

## Decision

1. The repository takes the kit version 1.0.0-alpha.0 at commit
   `c80a930d81ac889cecc205420ace5f9d39b7f956`.
2. It skips four groups of units: the other systems, the tree rule of certify, the UI style, and the
   versions and releases. `skip` of `kit.toml` lists each unit ID.
3. The answers to the kit questions are the proposed answers of
   [kit values](https://github.com/domisjustanumber/skellyspecs/blob/1afdfa1ec4c22b30463aa90953e4821aa6da359e/exporter-guide/scaffold/kit-values.md#questions-of-the-kit).
   The only module is `research/`. A push needs the approval of the user each time.
4. The allowlist of email addresses is empty.
5. `target_branch` of `kit.toml` is `v2` until the branch lands. Then it is `main`.
6. The version of the exporter starts at `0.1.0`. The repository has no earlier release.
7. The exporter lands as commits on `main`, with no PR (user, 2026-12-27, for each exporter).

## Reason

- The exporters use one form of the kit.
- The dashboards of `training/projects/benchy/` are local tools of one experiment, not a product UI.

## Not repeated

- `main` has no pre-commit configuration, and all worktrees of a clone share the hooks. Install the
  hooks with `uv run pre-commit install --allow-missing-config`. Without the option, each commit on
  `main` fails.
