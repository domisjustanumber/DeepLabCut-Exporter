# 3Q1M — Raw export with torch at opset 23, from the handover folder

**Status:** accepted, 2026-12-27 (a session, on the design of ADR-WYN4 that the user agreed to).

## Decision

1. **Source.** The source of a model is the handover folder of `training/train.py`. The export builds the
   network with DeepLabCut 3.0.2, checks the SHA-256 of the checkpoint and loads it with a strict load.
2. **Tool.** `torch.onnx.export` of torch 2.14.1 with `dynamo=True`, at opset 23. The packages onnx 1.22.0
   and onnxscript 0.7.2 are in `training/pyproject.toml` for this step.
3. **Graph.** The input is the normalized image. The outputs are the raw `heatmap`, with no sigmoid, and the
   raw `offsets`, when the model has them. The graph has no decode.
4. **Notes of torch.** The export removes `metadata_props` and `doc_string`. This is no graph change.
5. **Input size.** The size of the training images, rounded up to the multiple that the padding of the DLC
   configuration gives. For HRNet, it is 32. With training images of more than one size, the user gives one.
6. **Check.** The DLC environment writes a random input and the outputs of DLC for it. The exporter
   environment runs each file with skellytracker and compares. The limit is 0.001 of the largest value of
   the output.

## Reason

- Opset 23 is the newest opset that the exporter of torch 2.14.1 names (`ONNX_MAX_OPSET`).
- The notes of torch hold the stack trace of each node, with the folder paths and the user name of the
  computer. A published file must not hold them.
- A random input shows a fault of the export. It does not replace the parity run on real images.

## Consequences

- The fp16 files are not made yet. They need a trained model: random weights cannot show an overflow.
- The graph review waits for the first trained model.
