# WYN4 — Scope: training and export in one repository

**Status:** superseded by [KCS2](KCS2-convert-the-project-of-a-user-and-train-nothing.md), 2026-12-27.

## Decision

1. **Two jobs.** The repository trains DeepLabCut (DLC) models, and it exports a trained model for
   skellytracker. The export is for each supported DLC project, not for one model.
2. **Version one.** It supports the single-animal networks ResNet and HRNet with the heatmap head of
   DLC. RTMPose comes later. Multi-animal models are out of scope.
3. **Example model.** The public open-field mouse project of DLC (4 points) goes through the full
   model PR. ResNet-50 and HRNet are trained on it in this repository.
4. **Precisions.** `fp32` and `fp16`. The EP keys of the placement check are `cuda` and `trt-rtx`.
5. **DLC in the exporter.** Training and the raw export use DLC in their own environment.
   skellytracker and FreeMoCap never need DLC. This replaces the older rule in
   [the research note](../../research/dlc-independent-inference.md) that a converter must not use DLC.
6. **The ONNX file gives raw heatmaps.** The host decodes them, by a rule of the sidecar spec.
7. **Input size.** It is the size of the training images. The host scales other images to fit.
8. **Licence.** The export command asks for the licence and the training data of a model. It stops
   when the licence of the model is missing.
9. **Branch.** `v2` starts from `main` and keeps its history. It is not an empty branch.

## Reason

- The guide makes a rebuild branch with no history, so that no old code is read. Here the training
  code stays, and it is most of the repository. `main` has no older decision log, so the entry
  IDs cannot collide. A branch with history also lands on `main` with no join of two histories.
- The old `dlc_inference/` built one network again by hand. An export through DLC supports each
  network that DLC builds.

## Consequences

- The export needs a sidecar spec that describes a heatmap decode. The spec has none today.
- `dlc_inference/` is not on this branch. It stays on `main` until `v2` lands. The DLC import of
  FreeMoCap runs a copy of it in skellytracker, so that copy must stay until the import uses this
  exporter.
