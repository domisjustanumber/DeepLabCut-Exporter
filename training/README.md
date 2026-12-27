# Training and raw export

This folder has the DeepLabCut (DLC) environment, and each program that needs DLC. It runs on Windows or Linux with
an NVIDIA GPU. Run each command from this folder. The first training of a network downloads its ImageNet weights.

1. Install the environment: `uv sync --frozen`.
2. Label the images in a DLC project, for example with the GUI of DLC.
3. Train: `uv run python train.py PROJECT/config.yaml --net-type resnet_50 --shuffle 1`.
   `hrnet_w32` is the other example. Use a new `--shuffle` number for each training. `--help` gives the options.
4. Write a license file. It holds the `license` block of the
   [sidecar](https://github.com/domisjustanumber/skellyspecs/blob/1afdfa1ec4c22b30463aa90953e4821aa6da359e/model-sidecars/common/license.md).
   List ImageNet with `use: pretraining`, because DLC starts from ImageNet weights.
5. Export: `uv run python export.py PROJECT/config.yaml OUTPUT --model-id ID --license license.yaml --shuffle 1`.
   It takes the best checkpoint. When DLC marked no best one, it takes the last one.

The export also takes a project that another tool trained. Only single-animal ResNet and HRNet projects with
the heatmap head work ([ADR-WYN4](../decisions/entries/WYN4-scope-training-and-export-in-one-repository.md)).

Test: `uv run python -m pytest tests`. It takes about 3 minutes, and it needs the environment of the root folder
too. The tests of each training project run from the folder of the project.
