# RG8Q — Scope: convert the DeepLabCut project of a user, train nothing and publish no example

**Status:** accepted, 2026-12-28 (user: the scope, the example and the licence; a session: the pins).

This entry supersedes [KCS2](KCS2-convert-the-project-of-a-user-and-train-nothing.md). Items 6, 7 and 10 changed.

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
6. **Licence.** The import into skellytracker writes `unknown` into the sidecar, with the reason that the user gave none.
7. **Example.** This repository publishes no example. The README points to the public project
   [`openfield-Pranav-2018-10-30`](https://github.com/DeepLabCut/DeepLabCut/tree/1d6ce0d43ab798f4779d6ee7db2feb64e80b8061/examples/openfield-Pranav-2018-10-30)
   of DLC. It has labelled images and no trained network, so a user trains it in DLC first.
8. **Not the exporter guide.** The guide is for models that the project publishes. This repository keeps its file format
   and its checks. The guide gets no text for this repository.
9. **Folders.** `converter/` holds the converter and its environment. `deeplabcut_exporter/` holds the checks that need
   skellytracker, and never imports DLC. The root `pyproject.toml` is the environment of the checks. Both run Python 3.13.18.
   Images, videos, checkpoints and DLC projects stay outside git.
10. **Pins.** skellytracker is at commit `91743f38dc16299980eb4d189f85f9eec79c6d9a`, and the spec text at skellyspecs
    `4692c8be4a46ff4c6efc6e8456c4a2ce3f53e16c`. Both are on the branch `dom/deeplabcut`, which has the heatmap decode and the
    import.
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

- The training code is deleted. It stays in the history of `main`, in `dlc_training/`.
- skellytracker names one commit of `converter/` and the hash of each file. A change of the converter reaches a user only
  when skellytracker names the new commit.
- The old import of FreeMoCap runs a copy of `dlc_inference/` in skellytracker. It stays until the legacy tracker goes.
