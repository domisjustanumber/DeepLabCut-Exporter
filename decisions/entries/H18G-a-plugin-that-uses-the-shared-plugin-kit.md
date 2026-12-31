# H18G — A plugin of FreeMoCap that uses the shared plugin kit

**Status:** accepted, 2026-12-30 (user: the plugin, and the same behaviour in each plugin; a session: the folders and the pins).

This entry supersedes [6VE8](6VE8-the-converter-is-a-plugin-of-freemocap.md). Items 6 and 10 changed, and item 11 is new.

## Decision

1. **One job.** A user trains a model with DeepLabCut (DLC) somewhere else. This repository converts that project
   to ONNX files for skellytracker, on the computer of the user. It does not train, and the project publishes no model.
2. **Projects.** Single-animal PyTorch projects of DLC 3 with a ResNet or an HRNet and the heatmap head. RTMPose comes
   later. Multi-animal and TensorFlow projects are out of scope.
3. **A plugin.** `plugin/` is a converter plugin of FreeMoCap: a Python project with its own environment, that FreeMoCap installs
   and starts. The specs in `specs/plugins/` of FreeMoCap give its form and the messages.
4. **DLC builds the network.** The plugin uses the package of DLC, with the CPU build of PyTorch. skellytracker and
   FreeMoCap never need DLC.
5. **The ONNX file gives raw heatmaps.** The host decodes them, by a rule of the sidecar spec. A point keeps the name
   that the project gives it. A space and a `/` become `_`, because a point name of the spec has none.
6. **The plugin writes each file of the model:** the ONNX files, the sidecar, the landmark schema and the pipeline. The plugin asks for the license
   of the model. `unknown` is one of the answers.
7. **Example.** This repository publishes no example. The README points to the public project
   [`openfield-Pranav-2018-10-30`](https://github.com/DeepLabCut/DeepLabCut/tree/1d6ce0d43ab798f4779d6ee7db2feb64e80b8061/examples/openfield-Pranav-2018-10-30)
   of DLC. It has labelled images and no trained network, so a user trains it in DLC first.
8. **Not the exporter guide.** The guide is for models that the project publishes. The guide gets no text for this repository.
9. **Folders.** The root `pyproject.toml` is the environment of the checks: it has skellytracker and the test host of the plugin helper, and no DLC.
   Both environments run Python 3.13.18. Images, videos, checkpoints and DLC projects stay outside git.
10. **Pins.** The wheel of `freemocap-plugin-kit` in `plugin/` comes from freemocap `4f1225a66`, on its branch `dom/plugins`.
    skellytracker is at commit `91743f38dc16299980eb4d189f85f9eec79c6d9a`, and the spec text at skellyspecs
    `4692c8be4a46ff4c6efc6e8456c4a2ce3f53e16c`. Both are on the branch `dom/deeplabcut`, which has the heatmap decode.
11. **The kit.** The plugin uses `freemocap-plugin-kit` for each thing that all plugins do: the id of a model, the point names, the question for a name, the license, the
    places of the files and the zip of a release. It has no version of its own. The name of a size is height x width.

## Reason

- With a plugin, FreeMoCap needs no code for DLC. It uses the same window and the same checks for each converter.
- The program that knows the project writes the sidecar. Before, skellytracker wrote it from a record with a format of its own.
- Training needs a GPU build of PyTorch. With it, the environment was 4.9 GB.
- Four plugins had four rules for the id of a model. With one rule, a user cannot see who wrote a plugin.

## Alternatives rejected

- **Build each network again without DLC**, as upstream does. The environment is then about 0.6 GB, but this repository
  must keep a copy of each network.

## Consequences

- The `convert.py` of commit `ac5845c`, with its command line and `export.json`, is gone. The import on the branches `dom/deeplabcut` names an older
  commit, so it still works. It stays until FreeMoCap has the plugins.
- A model from that import keeps its key, `<id>@deeplabcut==1.0.0`. An import of the plugin with the same name replaces it.
