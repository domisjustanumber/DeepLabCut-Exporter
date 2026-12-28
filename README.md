# DeepLabCut Exporter

Converts a trained [DeepLabCut](https://github.com/DeepLabCut/DeepLabCut) (DLC) project to ONNX files for
[skellytracker](https://github.com/freemocap/skellytracker) and FreeMoCap. They run the converted model with no
DLC installation.

**Status: in work.** The conversion works. The import in FreeMoCap is on the branches `dom/deeplabcut` of skellytracker and
FreeMoCap, and in no release yet. There, the window "Tracking downloads" has the button "Import DeepLabCut project…", and
FreeMoCap gets the converter itself.

## What it converts

You need a project that you trained with DLC 3 (PyTorch), with one animal and a ResNet or an HRNet. TensorFlow and
multi-animal projects do not work. The converter reads only three files of the project folder:

| File | What it holds |
|---|---|
| `config.yaml` | The names of the points, their connections and the video size |
| `dlc-models-pytorch/.../train/pytorch_config.yaml` | The network and the preprocessing |
| `dlc-models-pytorch/.../train/snapshot-....pt` | The trained weights |

## Try it with a public project

DLC has a public project of a mouse in a box:
[`openfield-Pranav-2018-10-30`](https://github.com/DeepLabCut/DeepLabCut/tree/main/examples/openfield-Pranav-2018-10-30). It
has labelled images and no trained network. Get the folder, train it in DLC with the PyTorch engine and a ResNet or an
HRNet, and then import the folder.

## Use without FreeMoCap

Install [uv](https://docs.astral.sh/uv/). Then run the converter. The first run installs DLC and PyTorch (1.4 GB). It
needs no GPU.

```sh
cd converter && uv run --frozen python convert.py PROJECT OUTPUT
```

[`converter/`](converter/README.md) gives the options. To run the ONNX files with skellytracker and compare them with DLC:

```sh
uv run --frozen python -m deeplabcut_exporter.raw_outputs OUTPUT
```

## More

[`decisions/`](decisions/README.md) tells why the repository is as it is. [`research/`](research/README.md) has notes on
DLC and on inference without DLC.

## License

AGPL-3.0-or-later, the license of skellytracker. See [LICENSE](LICENSE) and [PROVENANCE.md](PROVENANCE.md).
