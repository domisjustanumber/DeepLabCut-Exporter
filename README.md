# DeepLabCut Exporter

Trains [DeepLabCut](https://github.com/DeepLabCut/DeepLabCut) (DLC) models, and exports a trained model
for [skellytracker](https://github.com/freemocap/skellytracker) and FreeMoCap. They run the exported
model with no DLC installation.

**Status: in work.** The training command works. The export is not written yet.

| Folder | Purpose |
|---|---|
| [`training/`](training/README.md) | The DLC environment, the training command, and the scripts of each training project |
| [`training/projects/openfield-mouse/`](training/projects/openfield-mouse/) | The public example of DLC: a mouse with 4 points |
| [`training/projects/benchy/`](training/projects/benchy/README.md) | An experiment that tracks a 3D-printed boat |
| [`decisions/`](decisions/README.md) | Why the repository is as it is |
| [`research/`](research/README.md) | Notes on DLC and on inference without DLC |

## Setup

The repository has two [uv](https://docs.astral.sh/uv/) environments, both with Python 3.13.18:

```sh
uv sync --frozen                      # the exporter
cd training && uv sync --frozen       # DLC, with PyTorch for CUDA 12.6
```

## License

AGPL-3.0-or-later, the license of skellytracker. See [LICENSE](LICENSE) and [PROVENANCE.md](PROVENANCE.md).
