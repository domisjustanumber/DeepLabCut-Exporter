# NBH8 — Conversion from three files of the project to two ONNX files

**Status:** accepted, 2026-12-27 (user: the opset of the ResNet, and the input size from `config.yaml`; a session: the rest).

This entry supersedes [3Q1M](3Q1M-raw-export-in-one-command.md). Its reasons for the kept rules, and its measurements,
stay there.

## Decision

1. **Source.** `converter/convert.py PROJECT OUTPUT` reads three files of the project: `config.yaml`, and
   `pytorch_config.yaml` and the checkpoint of one training run. It takes the best checkpoint, and the last one when DLC
   marked no best one. The run is the only one with a checkpoint in the current iteration. In each other case, the user
   gives the run, by its folder name. `converter/project.py PROJECT` prints the runs and the video sizes as JSON.
2. **Network.** DeepLabCut 3.0.2 builds it. The checkpoint load is strict.
3. **Input size.** The one video size of `config.yaml`, rounded up to the multiple that the padding of the DLC
   configuration gives. For HRNet, it is 32. With no size or more than one, the user gives it. The user also gives it for
   a project that crops its videos: the crop is not the size of the camera picture.
4. **Files.** One fp32 file and one fp16 file, at batch 3. skellytracker makes the other batches from them.
5. **Tool.** `torch.onnx.export` of torch 2.14.1 with `dynamo=True`, onnx 1.22.0 and onnxscript 0.7.2. HRNet is at opset
   23. ResNet is at opset 20. The conversion removes `value_info`, `metadata_props` and `doc_string` from each file.
6. **fp16.** onnxconverter-common 1.16.0 with `convert_float_to_float16(keep_io_types=True)`. The input and the outputs stay float32.
7. **Graph.** The input is the normalized image. The outputs are the raw `heatmap`, with no sigmoid, and the raw
   `locref`, when the model has it. The graph has no decode.
8. **Record.** `export.json` holds the lineage, and the input and the decode with the field names of the sidecar spec. The
   conversion refuses a DLC configuration that it cannot describe: a transform of the image at inference other than the
   padding to a multiple and the ImageNet normalization, or scores with no limit. It also refuses a model that was trained
   with memory replay: its points are those of a SuperAnimal model, in another order. It leaves out a line of the skeleton
   with a name that is no point: DLC puts example names in each new project.
9. **Check.** The converter writes a random input and the outputs of DLC for it. `deeplabcut_exporter/raw_outputs.py`
   runs each file, and the batches 1, 2 and 6 that skellytracker makes from it, and compares. The limit is 0.001 of the
   largest value of the output. For fp16, it is 0.05: this finds a broken conversion only.

## Reason

- The labelled images were needed only for the input size. A user can pass on a project without them.
- Four batches in two precisions are eight files of the same weights. For a local model, one batch is enough, because the
  check compares each batch that skellytracker makes.
- The CPU build of PyTorch gives the same models as the CUDA build (see the evidence).

## Evidence

2026-12-27, a folder with only the three files, for the ResNet-50 and the HRNet-w32 of the open-field mouse at 640x480:

- The batch 3 files, fp32 and fp16, are equal to those of the command of 3Q1M, apart from the text of `producer_version`
  (`2.14.1+cpu` and `2.14.1+cu126`), and of `value_info`, which 3Q1M kept in the fp32 file of the HRNet. So the measurements in 3Q1M apply to them.
- `raw_outputs.py` passed for each file and each converted batch. The largest difference was 2.8e-5 for fp32 and 7.5e-3 for
  fp16, as a share of the largest value of the output.
