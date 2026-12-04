# DeepLabCut Exporter

Tools that convert a trained [DeepLabCut](https://github.com/DeepLabCut/DeepLabCut) (DLC) pose
model to ONNX. The exported model then runs without DLC, DLC-live or SkellyClicker installed.

The code is copied from [freemocap/skellytracker](https://github.com/freemocap/skellytracker). See
[PROVENANCE.md](PROVENANCE.md) for the source commit and what changed.

## Contents

| Folder | Purpose |
|---|---|
| [`dlc_inference/`](dlc_inference/README.md) | Rebuilds the model without DLC, loads the checkpoint and exports ONNX. Also checks the export matches the original. |
| [`dlc_training/`](dlc_training/README.md) | Separate environment with DLC 3.0.2 for training and for producing reference predictions. |
| [`research/`](research/) | Notes on DLC architecture and on running inference without DLC. |
| [`tools/`](tools/) | Checks the citations in [`references.bib`](references.bib). |

## Setup

Each tool folder is its own [uv](https://docs.astral.sh/uv/) project. Each needs Python 3.11 and
pins its dependencies in `uv.lock`, with PyTorch from the CUDA 12.6 index:

```sh
cd dlc_inference   # or dlc_training
uv sync --frozen
```

Keep the two environments separate. Read each folder's README before you run anything.

## Citations

See [CITATIONS.md](CITATIONS.md). To check the references:

```sh
python -B tools/check_references.py
```

## License

AGPL-3.0-or-later, the license of skellytracker. See [LICENSE](LICENSE).
