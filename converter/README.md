# Converter

This folder has the converter and its environment with DeepLabCut (DLC). It runs on the CPU. Run each command from
this folder.

`uv run --frozen python convert.py PROJECT OUTPUT` converts a project. PROJECT is its folder, and OUTPUT is a new folder.
The converter takes the best checkpoint. When DLC marked no best one, it takes the last one.

| Option | When you need it |
|---|---|
| `--run iteration-0/mouseJan1-trainset95shuffle1` | The current iteration has not exactly one trained network |
| `--size 640x480` | `config.yaml` gives no video size or more than one, or the project crops its videos |
| `--model-id my-mouse` | The name of the model must not be the `Task` of the project |

`uv run --frozen python project.py PROJECT` prints the training runs and the video sizes of a project, as JSON.

[ADR-NBH8](../decisions/entries/NBH8-conversion-from-three-project-files-to-two-onnx-files.md) gives the rules of the
conversion.

`export.json` of the output has no license: the import into skellytracker writes that block of the sidecar.

Test: `uv run --frozen pytest`. It takes about 2 minutes, and it needs the environment of the root folder
too.
