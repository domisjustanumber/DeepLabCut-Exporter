# DeepLabCut Exporter

Converts a trained [DeepLabCut](https://github.com/DeepLabCut/DeepLabCut) (DLC) project to ONNX files for
[skellytracker](https://github.com/freemocap/skellytracker) and FreeMoCap. They run the converted model with no
DLC installation.

**Status: in work.** This is a plugin of FreeMoCap. The plugin works, but no release of FreeMoCap has plugins yet.

## What it converts

You need a project that you trained with DLC 3 (PyTorch), with one animal and a ResNet or an HRNet. TensorFlow and
multi-animal projects do not work. The plugin needs only three files of the project folder:

| File | What it holds |
|---|---|
| `config.yaml` | The names of the points, their connections and the video size |
| `dlc-models-pytorch/.../train/pytorch_config.yaml` | The network and the preprocessing |
| `dlc-models-pytorch/.../train/snapshot-....pt` | The trained weights |

It compares the converted model with DLC before it gives the model to FreeMoCap. With the folder `labeled-data`, it also shows the
points on one of your pictures.

## Try it with a public project

DLC has a public project of a mouse in a box:
[`openfield-Pranav-2018-10-30`](https://github.com/DeepLabCut/DeepLabCut/tree/main/examples/openfield-Pranav-2018-10-30). It
has labelled images and no trained network. Get the folder, train it in DLC with the PyTorch engine and a ResNet or an
HRNet, and then import the folder.

## Work on the plugin

[`plugin/`](plugin/README.md) has the plugin and tells how to run it without FreeMoCap.

## More

[`decisions/`](decisions/README.md) tells why the repository is as it is. [`research/`](research/README.md) has notes on
DLC and on inference without DLC.

## License

AGPL-3.0-or-later, the license of skellytracker. See [LICENSE](LICENSE) and [PROVENANCE.md](PROVENANCE.md).
