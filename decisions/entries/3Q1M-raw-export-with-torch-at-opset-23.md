# 3Q1M — Raw export with torch at opset 23, in one command from the DLC project

**Status:** accepted, 2026-12-27 (user: one command; a session: the rest, on the design of ADR-WYN4).

## Decision

1. **Source.** The source of a model is its DLC project, trained here or with another tool. One command,
   `training/export.py`, goes from the project to the ONNX files. It builds the network with DeepLabCut
   3.0.2 and loads the checkpoint with a strict load. There is no handover folder in between.
2. **Tool.** `torch.onnx.export` of torch 2.14.1 with `dynamo=True`, at opset 23. The packages onnx 1.22.0
   and onnxscript 0.7.2 are in `training/pyproject.toml` for this step.
3. **Graph.** The input is the normalized image. The outputs are the raw `heatmap`, with no sigmoid, and the
   raw `locref`, when the model has it. The graph has no decode.
4. **Notes of torch.** The export removes `metadata_props` and `doc_string`. This is no graph change.
5. **Input size.** The size of the training images, rounded up to the multiple that the padding of the DLC
   configuration gives. For HRNet, it is 32. With training images of more than one size, the user gives one.
6. **fp16.** Each fp32 file has an fp16 file. onnxconverter-common 1.16.0 makes it with
   `convert_float_to_float16(keep_io_types=True)`, and the export then removes `value_info`. The input and the
   outputs stay float32.
7. **Record.** `export.json` holds the lineage, and the input and the decode with the field names of the
   sidecar spec. The export refuses a DLC configuration that it cannot describe: a transform of the image
   at inference other than the padding to a multiple and the ImageNet normalization, or scores with no limit.
8. **Check.** The DLC environment writes a random input and the outputs of DLC for it. The exporter
   environment runs each file with skellytracker and compares. The limit is 0.001 of the largest value of
   the output. For an fp16 file, it is 0.05: this finds a broken conversion only.

## Reason

- Opset 23 is the newest opset that the exporter of torch 2.14.1 names (`ONNX_MAX_OPSET`).
- The notes of torch hold the stack trace of each node, with the folder paths and the user name of the
  computer. A published file must not hold them.
- The training and the export run in the same environment, one directly after the other. A folder between them
  adds a step and a file format, and copies the checkpoint. The cost: a model cannot be passed on without its
  project.
- A wrong record gives wrong points with no error, because the comparison starts after the preprocessing.
- DLC has no fp16 export of its own. The other exporters use the same converter with the same settings. The
  shape vectors in its `value_info` make the batch conversion of skellytracker fail.
- A random input shows a fault of the export. It does not replace the parity run on real images.

## Consequences

- Test the fp16 files of each new model for an overflow, and on the GPU, before a hand-over. The export does
  not do this.
