# Training

This folder has the DeepLabCut (DLC) environment. Run each command from this folder. The first training
of a network downloads its ImageNet weights.

1. Install the environment: `uv sync --frozen`.
2. Label the images in a DLC project, for example with the GUI of DLC.
3. Train: `uv run python train.py train PROJECT/config.yaml --net-type resnet_50`.
   `hrnet_w32` is the other example. `--help` gives the options.
4. Write a license file. It holds the `license` block of the
   [sidecar](https://github.com/domisjustanumber/skellyspecs/blob/1afdfa1ec4c22b30463aa90953e4821aa6da359e/model-sidecars/common/license.md).
   List ImageNet with `use: pretraining`, because DLC starts from ImageNet weights.
5. Write the handover folder: `uv run python train.py handover PROJECT/config.yaml OUTPUT --license license.yaml`.

The exporter reads only the handover folder:

| File | Content |
|---|---|
| `checkpoint.pt` | The best checkpoint. When DLC marked no best one, it is the last one. |
| `pytorch_config.yaml` | The configuration of DLC for the network. It can hold local paths. |
| `handover.json` | The point names, the skeleton, the image sizes, the licenses, the DLC version and the SHA-256 of the checkpoint |

Only single-animal ResNet and HRNet projects with the heatmap head work
([ADR-WYN4](../decisions/entries/WYN4-scope-training-and-export-in-one-repository.md)).

Test: `uv run python -m pytest tests`. The tests of each training project run from the folder of the project.
