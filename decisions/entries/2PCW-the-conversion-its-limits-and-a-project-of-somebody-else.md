# 2PCW — The conversion, its limits, and a project that comes from somebody else

**Status:** accepted, 2026-12-30 (user: the comparison before the model is handed over; a session: the rest).

This entry supersedes [5MSJ](5MSJ-the-conversion-in-the-plugin-and-its-comparison.md). Items 2, 3, 6, 8 and 9 changed, and item 11 is new.
The reasons for the older rules are in [NBH8](NBH8-conversion-from-three-project-files-to-two-onnx-files.md).

## Decision

1. **Source.** The conversion reads three files of the project: `config.yaml`, and
   `pytorch_config.yaml` and the checkpoint of one training run. It takes the best checkpoint, and the last one when DLC
   marked no best one. The run is the only one with a checkpoint in the current iteration. In each other case, the plugin
   asks the user.
2. **Network.** DeepLabCut 3.0.2 builds it, from a list of the settings that shape the network. The other settings are only for the training, and
   do not reach DLC. The checkpoint load is strict.
3. **Input size.** The one video size of `config.yaml`, rounded up to the multiple that the padding of the DLC
   configuration gives. For HRNet, it is 32. With no size or more than one, the plugin asks the user. It also asks for
   a project that crops its videos, because the crop is not the size of the camera picture, and for a size outside 32 to 8192.
4. **Files.** One fp32 file and one fp16 file, at batch 3. skellytracker makes the other batches from them.
5. **Tool.** `torch.onnx.export` of torch 2.14.1 with `dynamo=True`, onnx 1.22.0 and onnxscript 0.7.2. HRNet is at opset
   23. ResNet is at opset 20. The conversion removes `value_info`, `metadata_props` and `doc_string` from each file.
6. **fp16.** onnxconverter-common 1.16.0 with `convert_float_to_float16(keep_io_types=True)`. The input and the outputs stay float32.
   There is no fp16 file when a layer of DLC gives a value above 16376, a quarter of the largest fp16 value, for the test input. The comparison cannot find this:
   on the CPU, ONNX Runtime calculates parts of an fp16 file in float32.
7. **Graph.** The input is the normalized image. The outputs are the raw `heatmap`, with no sigmoid, and the raw
   `locref`, when the model has it. The graph has no decode.
8. **Refusals.** The conversion refuses a DLC configuration that a sidecar cannot describe: a transform of the image at inference other than the
   padding to a multiple and the ImageNet normalization, or scores with no limit. It also refuses a model that was trained
   with memory replay: its points are those of a SuperAnimal model, in another order. It leaves out a line of the skeleton
   with a name that is no point: DLC puts example names in each new project.
9. **Comparison.** Before it writes an ONNX file, the plugin runs it with ONNX Runtime 1.30.0 on the CPU, and compares the raw outputs with those of DLC.
   The input is a labelled picture of the project with two random images, or three random images. The limit is 0.001 of the
   largest value of the output. For fp16, it is 0.05: this finds a broken conversion only. The plugin shows the
   largest difference, and the picture with the points. Above the limit of fp32, the import stops. Above the limit of fp16, the import
   leaves out the fp16 file and tells the user.
10. **Batches.** `plugin/tests/check_batches.py` compares the batches 1, 2 and 6 that skellytracker makes with the batch 3. It
    needs skellytracker, so it is a check of this repository and not of the plugin.
11. **A project from somebody else.** Nothing in a project can run code, or open a file or an address that it names. The checkpoint load accepts
    only weights. The conversion refuses a neck, and a network name with a character other than a letter, a number, `_` or `.`.

## Evidence

2026-12-30, Windows, with the test host of `freemocap-plugin` and the checks of skellytracker:

- A ResNet-50 and an HRNet-w32 of the open-field mouse at 640x480, each from a folder with only the three files. The four ONNX files
  are byte-equal to those of `converter/convert.py` of commit `ac5845c`.
- 2026-12-28, those files in a pipeline of skellytracker `91743f38`, against the points of DLC for the 116 labelled pictures of the project (464 points; on the CPU, 116 points), one run each.
  The largest distance was 0.0000 px in fp32 on the CPU. In fp32 on CUDA, it was 0.0042 px (ResNet) and 0.4009 px (HRNet). In fp16 on CUDA, it was
  0.8311 px and 0.6560 px. Each median was 0.004 px or less.
- The largest difference of the raw outputs was 0.00 % in fp32, and 0.27 % (ResNet) and 0.13 % (HRNet) in fp16.
- A plugin that was installed from the zip with `uv sync --frozen --no-dev` and no git, and then moved, gave the same files.
- An installed plugin is 1485 MiB, with its own Python. The import of one project took 66 to 76 s, with three imports at the same time.
- Before item 11, a project with the network name `hf-hub:<name>` made timm ask Hugging Face for a file, although DLC did not load weights of it. With
  `local-dir:<folder>`, timm read a file of that folder. No prepared project ran code.
- The largest value of a layer was 582 (ResNet) and 286 (HRNet) for a picture and for random input, one run each. The list of item 2 gives the same outputs, bit for bit, as all
  the settings.
- 2026-12-31: an HRNet-w18 that was trained for one epoch from random weights had a layer value of 62 747 060. The comparison on the CPU gave
  0.24 % for its fp16 file and did not find this. The limit of item 6 left the file out.
- A cancel in the convert step ended the plugin after 1.2 s and left no ONNX file.

## Not repeated

- A camera size that the HRNet must round up. DLC pads the picture. The `fit` of the sidecar can also enlarge it, for example by 0.6 %
  from 1000x700 to 1024x704. The effect on the points is not measured.
- A full project on macOS. `.github/workflows/tests.yml` trains and imports small projects on Windows, macOS and Linux after each push, and
  passed at commit `2440c56`.
- ResNet-101 and HRNet-w48. The tests train a ResNet-50 and an HRNet-w18.
