# KCS2 — Scope: convert the DeepLabCut project of a user, and train nothing

**Status:** superseded by [RG8Q](RG8Q-the-users-example-project-and-the-pins-of-the-import.md), 2026-12-28.

This entry supersedes [WYN4](WYN4-scope-training-and-export-in-one-repository.md) and
[071F](071F-dependencies-environments-and-folders.md).

## Decision

1. **One job.** A user trains a model with DeepLabCut (DLC) somewhere else. This repository converts that project
   to ONNX files for skellytracker, on the computer of the user. It does not train, and the project publishes no model.
2. **Projects.** Single-animal PyTorch projects of DLC 3 with a ResNet or an HRNet and the heatmap head. RTMPose comes
   later. Multi-animal and TensorFlow projects are out of scope.
3. **FreeMoCap runs it.** The import is in the window "Tracking downloads". The converter is a download of the first
   import, and not a part of the installer. An import with a name that exists asks the user before it replaces.
4. **DLC builds the network.** The converter uses the package of DLC, with the CPU build of PyTorch. skellytracker and
   FreeMoCap never need DLC.
5. **The ONNX file gives raw heatmaps.** The host decodes them, by a rule of the sidecar spec. A point keeps the name
   that the project gives it.
6. **Licence.** It is optional. The import into skellytracker writes it into the sidecar: `unknown` when the user gives none.
7. **Example.** The open-field mouse of DLC (4 points), as a demo. It is a download of a GitHub release, not a file in git.
8. **Not the exporter guide.** The guide is for models that the project publishes. This repository keeps its file format
   and its checks. The guide gets no text for this repository.
9. **Folders.** `converter/` holds the converter and its environment. `deeplabcut_exporter/` holds the checks that need
   skellytracker, and never imports DLC. The root `pyproject.toml` is the environment of the checks. Both run Python 3.13.18.
   Images, videos, checkpoints and DLC projects stay outside git.
10. **Pins.** skellytracker is at commit `54c3891f7a9e5d68b45d9a1d595d5124aaedbe51`, and the spec text at skellyspecs
    `1afdfa1ec4c22b30463aa90953e4821aa6da359e`. Both are on the branch `dom/more-models`. The pin moves when the heatmap
    decode is in skellytracker.
11. **Branch.** `v2` starts from `main` and keeps its history.

## Reason

- Upstream FreeMoCap does the same: the user chooses the `config.yaml` of a trained project, and the app converts it.
  Upstream supports one network and only fp32.
- Training needs a GPU build of PyTorch. With it, the environment was 4.9 GB. The converter environment is 1.4 GB.
- DLC and skellytracker need different versions of shared packages, for example numpy.
- A licence protects the users of a published model. A model that stays on the computer of its maker has no other user.

## Alternatives rejected

- **Build each network again without DLC**, as upstream does. The environment is then about 0.6 GB, but this repository
  must keep a copy of each network.

## Consequences

- The sidecar spec needs a heatmap decode, and it must permit an unknown licence for a local model.
- The training code is deleted. It stays in the history of `main`, in `dlc_training/`.
- The DLC import of FreeMoCap runs a copy of the old `dlc_inference/` in skellytracker. That copy stays until the
  import uses this converter.
