"""Export a single-animal DeepLabCut model with a heatmap head to ONNX files. Run it in the DLC environment.

    training/.venv/Scripts/python deeplabcut_exporter/families/heatmap/raw_export.py HANDOVER OUTPUT --model-id ID

HANDOVER is the folder that `training/train.py handover` wrote. OUTPUT is a new scratch folder. It gets:

- one fp32 ONNX file for each verification batch, from the normalized image to the raw heatmaps and offsets;
- `export.json`: the lineage of the files, and the decode facts that only the live model gives;
- `raw_reference.npz`: a random input and the outputs of DLC for it. `parity/raw_outputs.py` reads it.

Run it two times. The two `export.json` files must be equal.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("DLClight", "True")
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import onnx
import torch

BATCHES = (1, 2, 3, 6)
OPSET = 23  # The newest opset that the exporter of torch 2.14.1 supports (ONNX_MAX_OPSET).


class RawOutputs(torch.nn.Module):
    """The model with no sigmoid and no decode: skellytracker does those from the sidecar."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.output_names = ["heatmap"]
        if model.heads["bodypart"].predictor.location_refinement:
            self.output_names.append("offsets")

    def forward(self, image):
        outputs = self.model(image)["bodypart"]
        return tuple(outputs[{"heatmap": "heatmap", "offsets": "locref"}[name]] for name in self.output_names)


def load_model(handover: Path):
    """Build the model of the handover folder with a strict load of its checkpoint."""
    from deeplabcut.pose_estimation_pytorch.config import PoseConfig
    from deeplabcut.pose_estimation_pytorch.models.model import PoseModel

    facts = json.loads((handover / "handover.json").read_text(encoding="utf-8"))
    checkpoint = handover / "checkpoint.pt"
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != facts["checkpoint_sha256"]:
        raise ValueError(f"{checkpoint} is not the checkpoint of handover.json")
    config = PoseConfig.from_yaml(handover / "pytorch_config.yaml")
    model = PoseModel.build(config["model"])
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["model"], strict=True)
    return facts, config, model.eval()


def input_size(facts: dict, config, size: tuple[int, int] | None) -> tuple[int, int]:
    """The width and height of the input: the size of the training images, rounded up to what the network accepts."""
    if size is None:
        sizes = facts["training_image_sizes_wh"]
        if len(sizes) != 1:
            raise ValueError(f"The training images have these sizes: {sizes}. Give one with --size")
        size = sizes[0]
    padding = config["data"]["inference"]["auto_padding"] or {}
    divisors = padding.get("pad_width_divisor") or 1, padding.get("pad_height_divisor") or 1
    width, height = (-(-side // divisor) * divisor for side, divisor in zip(size, divisors, strict=True))
    return width, height


def remove_debug_text(proto: onnx.ModelProto) -> None:
    """Remove the notes of torch. They hold the stack trace of each node, with the folder paths of this computer."""
    if proto.functions:
        raise ValueError("The export has local functions, which this step does not clean")
    graph = proto.graph
    for item in (proto, graph, *graph.node, *graph.input, *graph.output, *graph.initializer, *graph.value_info):
        item.ClearField("metadata_props")
        item.ClearField("doc_string")


def export(handover: Path, output: Path, model_id: str, size: tuple[int, int] | None = None) -> dict:
    facts, config, model = load_model(handover)
    width, height = input_size(facts, config, size)
    raw = RawOutputs(model).eval()
    predictor = model.heads["bodypart"].predictor
    output.mkdir(parents=True, exist_ok=False)

    files = {}
    for batch in BATCHES:
        proto = torch.onnx.export(
            raw,
            (torch.zeros(batch, 3, height, width),),
            dynamo=True,
            opset_version=OPSET,
            input_names=["image"],
            output_names=raw.output_names,
            verbose=False,
        ).model_proto
        remove_debug_text(proto)
        onnx.checker.check_model(proto, full_check=True)
        data = proto.SerializeToString(deterministic=True)
        name = f"{model_id}-{width}x{height}_b{batch}_fp32.onnx"
        (output / name).write_bytes(data)
        files[name] = {
            "batch": batch,
            "precision": "fp32",
            "opset": proto.opset_import[0].version,
            "ir_version": proto.ir_version,
            "sha256": hashlib.sha256(data).hexdigest(),
            "bytes": len(data),
            "published": None,
        }

    image = np.random.default_rng(0).standard_normal((max(BATCHES), 3, height, width), np.float32)
    with torch.inference_mode():
        results = [value.numpy() for value in raw(torch.from_numpy(image))]
    np.savez(output / "raw_reference.npz", image=image, **dict(zip(raw.output_names, results, strict=True)))

    record = {
        "model_id": model_id,
        "net_type": facts["net_type"],
        "input_size_wh": [width, height],
        "deeplabcut_version": facts["deeplabcut_version"],
        "checkpoint_sha256": facts["checkpoint_sha256"],
        "export_tool": f"torch {torch.__version__}",
        "decode": {
            "stride": model.get_stride("bodypart"),
            "apply_sigmoid": predictor.apply_sigmoid,
            "clip_scores": predictor.clip_scores,
            "offset_scale": predictor.locref_std if predictor.location_refinement else None,
        },
        "outputs": {name: list(value.shape[1:]) for name, value in zip(raw.output_names, results, strict=True)},
        "files": files,
    }
    (output / "export.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def parse_size(text: str) -> tuple[int, int]:
    width, height = text.split("x")
    return int(width), int(height)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("handover", type=Path, help="the folder of `train.py handover`")
    parser.add_argument("output", type=Path, help="a new scratch folder")
    parser.add_argument("--model-id", required=True, help="for example dlc-mouse4")
    parser.add_argument("--size", type=parse_size, help="WIDTHxHEIGHT. The default is the size of the training images")
    args = parser.parse_args()
    record = export(args.handover, args.output, args.model_id, args.size)
    print(f"Wrote {len(record['files'])} files to {args.output}")


if __name__ == "__main__":
    main()
