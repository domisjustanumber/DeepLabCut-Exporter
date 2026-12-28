# Converter

This folder has the converter and its environment with DeepLabCut (DLC). It runs on the CPU. Run each command from
this folder.

`uv run --frozen python convert.py PROJECT OUTPUT` converts a project. PROJECT is its folder, and OUTPUT is a new folder.
The converter takes the best checkpoint. When DLC marked no best one, it takes the last one.

| Option | When you need it |
|---|---|
| `--shuffle 2` | The project has more than one trained network |
| `--size 640x480` | `config.yaml` gives no video size, or more than one |
| `--model-id my-mouse` | The name of the model must not be the `Task` of the project |
| `--license license.yaml` | You pass the model on. The file holds the `license` block of the [sidecar](https://github.com/domisjustanumber/skellyspecs/blob/1afdfa1ec4c22b30463aa90953e4821aa6da359e/model-sidecars/common/license.md). List ImageNet with `use: pretraining`, because DLC starts from ImageNet weights |

[ADR-NBH8](../decisions/entries/NBH8-conversion-from-three-project-files-to-two-onnx-files.md) gives the rules of the
conversion.

Test: `uv run --frozen python -m pytest tests`. It takes about 2 minutes, and it needs the environment of the root folder
too.
