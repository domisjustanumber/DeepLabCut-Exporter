"""Convert a trained single-animal DeepLabCut (DLC) project to ONNX files.

    uv run python convert.py PROJECT OUTPUT

PROJECT is the folder of the project. The conversion reads three files of it: `config.yaml`, and `pytorch_config.yaml`
and the best checkpoint of the training run. OUTPUT is a new folder. It gets:

- one fp32 and one fp16 ONNX file, from the normalized image to the raw heatmaps and offsets. The input and the outputs
  of the fp16 file are float32 too;
- `export.json`: what the sidecar needs, with the field names of the sidecar spec, and the lineage of the files;
- `raw_reference.npz`: a random input and the outputs of DLC for it, for `deeplabcut_exporter/raw_outputs.py`.
"""

import argparse
import hashlib
import json
import os
import re
import sys
from importlib.metadata import version
from pathlib import Path

os.environ.setdefault("DLClight", "True")
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import onnx
import torch
from deeplabcut.pose_estimation_pytorch.apis.utils import get_model_snapshots
from deeplabcut.pose_estimation_pytorch.config import PoseConfig
from deeplabcut.pose_estimation_pytorch.models.model import PoseModel
from deeplabcut.pose_estimation_pytorch.models.predictors import HeatmapPredictor
from deeplabcut.pose_estimation_pytorch.task import Task
from onnxconverter_common.float16 import convert_float_to_float16
from project import ProjectError, choose_run, read_project, read_yaml, reading

BATCH = 3  # skellytracker makes each other batch size from this one.
REFERENCE_BATCH = 6
# 23 is the newest opset that the exporter of torch 2.14.1 supports (ONNX_MAX_OPSET). From opset 21, the CUDA EP runs a
# part of each GroupNormalization of the ResNet on the CPU. At opset 20, torch writes InstanceNormalization in its place.
OPSETS = {"ResNet": 20, "HRNet": 23}
FP16_SETTINGS = {"keep_io_types": True}


class RawOutputs(torch.nn.Module):
    """The model with no sigmoid and no decode: skellytracker does those from the sidecar."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.names = ["heatmap"]
        if model.heads["bodypart"].predictor.location_refinement:
            self.names.append("locref")

    def forward(self, image):
        outputs = self.model(image)["bodypart"]
        return tuple(outputs[name] for name in self.names)


def check_supported(model_cfg: dict) -> None:
    """Refuse a model that the sidecar cannot describe."""
    method = model_cfg["method"].upper()
    backbone = model_cfg["model"]["backbone"]["type"]
    heads = {name: head["type"] for name, head in model_cfg["model"]["heads"].items()}
    if Task(model_cfg["method"]) != Task.BOTTOM_UP or backbone not in OPSETS or heads != {"bodypart": "HeatmapHead"}:
        raise ProjectError(
            f"Not supported: method {method}, backbone {backbone}, heads {heads}. "
            "Use a single-animal ResNet or HRNet with the heatmap head"
        )

    # Each transform here changes the picture that the network sees, so an unknown one must not pass.
    transforms = {name: value for name, value in model_cfg["data"]["inference"].items() if value}
    padding = transforms.pop("auto_padding", {})
    if transforms.pop("normalize_images", None) is not True:
        raise ProjectError("Not supported: data.inference.normalize_images must be true")
    transforms |= {name: padding[name] for name in ("min_width", "min_height") if padding.get(name)}
    if transforms:
        raise ProjectError(f"Not supported: data.inference has {transforms}. Remove it, and train again")

    # Such a model gives the points of the SuperAnimal model, in another order than the points of the project.
    if (model_cfg["train_settings"].get("weight_init") or {}).get("memory_replay"):
        raise ProjectError("Not supported: a model that was trained with memory replay")


def input_size(size: tuple[int, int], model_cfg: dict) -> tuple[int, int]:
    """The width and height, rounded up to the multiple that the padding of DLC gives."""
    padding = model_cfg["data"]["inference"].get("auto_padding") or {}
    divisors = [padding.get(name) or 1 for name in ("pad_width_divisor", "pad_height_divisor")]
    width, height = (-(-side // divisor) * divisor for side, divisor in zip(size, divisors, strict=True))
    return width, height


def decode_block(predictor: torch.nn.Module, stride: float) -> dict:
    """The decode of DLC, with the field names of the sidecar spec."""
    if not isinstance(predictor, HeatmapPredictor):
        raise ProjectError(f"Not supported: the predictor {type(predictor).__name__}")
    if not predictor.apply_sigmoid and not predictor.clip_scores:
        raise ProjectError("Not supported: the scores have no limit. Set clip_scores or apply_sigmoid of the predictor")
    block = {
        "method": "heatmap",
        "score_activation": "sigmoid" if predictor.apply_sigmoid else "none",
        "stride": stride,
        "cell_offset": 0.5,
        "refinement": "none",
    }
    if predictor.location_refinement:
        block |= {"refinement": "offsets", "offset_scale": predictor.locref_std}
    return block


def clean(proto: onnx.ModelProto) -> None:
    """Remove what no session needs: the notes of torch and the list of inner shapes.

    The notes hold the stack trace of each node, with the folder paths of this computer. The batch conversion of
    skellytracker reads the length of a shape constant in the list as the batch size. The fp16 conversion needs the
    list, so clean a model only after it.
    """
    if proto.functions:
        raise ValueError("The export has local functions, which this step does not clean")
    graph = proto.graph
    graph.ClearField("value_info")
    for item in (proto, graph, *graph.node, *graph.input, *graph.output, *graph.initializer):
        item.ClearField("metadata_props")
        item.ClearField("doc_string")


def to_onnx(raw: RawOutputs, width: int, height: int, opset: int) -> onnx.ModelProto:
    return torch.onnx.export(
        raw,
        (torch.zeros(BATCH, 3, height, width),),
        dynamo=True,
        opset_version=opset,
        input_names=["image"],
        output_names=raw.names,
        verbose=False,
    ).model_proto


def to_fp16(fp32: onnx.ModelProto) -> onnx.ModelProto:
    copy = onnx.ModelProto()
    copy.CopyFrom(fp32)  # The converter changes the model that it gets.
    return convert_float_to_float16(copy, **FP16_SETTINGS)


def file_entry(proto: onnx.ModelProto, data: bytes, precision: str) -> dict:
    return {
        "batch": BATCH,
        "precision": precision,
        "opset": proto.opset_import[0].version,
        "ir_version": proto.ir_version,
        "sha256": hashlib.sha256(data).hexdigest(),
        "bytes": len(data),
    }


def convert(
    folder: Path,
    output: Path,
    model_id: str | None = None,
    run_name: str | None = None,
    size: tuple[int, int] | None = None,
) -> dict:
    if output.exists():
        raise ProjectError(f"{output} exists. Give a new folder")
    project = read_project(folder)
    run = choose_run(project, run_name)
    model_id = model_id or re.sub(r"[^a-z0-9]+", "-", project.task.lower()).strip("-")
    if not re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", model_id):
        raise ProjectError(f"Give a --model-id of the characters a-z, 0-9 and -, not {model_id!r}")
    with reading(run / "pytorch_config.yaml"):
        model_cfg = PoseConfig.from_dict(read_yaml(run / "pytorch_config.yaml")).to_dict()
        check_supported(model_cfg)
    if size is None:
        if len(project.video_sizes) != 1:
            raise ProjectError(
                f"config.yaml gives no single size of the full picture: {project.video_sizes}. "
                "Give the width and height of the camera picture with --size"
            )
        [size] = project.video_sizes
    width, height = input_size(size, model_cfg)

    # The last snapshot of DLC is the best one, when the training found a best one.
    checkpoint = get_model_snapshots(-1, run, Task(model_cfg["method"]))[0].path
    with reading(checkpoint):
        model = PoseModel.build(model_cfg["model"])
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["model"], strict=True)
    decode = decode_block(model.heads["bodypart"].predictor, model.get_stride("bodypart"))
    raw = RawOutputs(model).eval()

    image = np.random.default_rng(0).standard_normal((REFERENCE_BATCH, 3, height, width), np.float32)
    with torch.inference_mode():
        results = {name: value.numpy() for name, value in zip(raw.names, raw(torch.from_numpy(image)), strict=True)}
    keypoints = list(model_cfg["metadata"]["bodyparts"])
    if results["heatmap"].shape[1] != len(keypoints):
        raise ProjectError(f"The model gives {results['heatmap'].shape[1]} points, but the project has {len(keypoints)}")
    fp32 = to_onnx(raw, width, height, OPSETS[model_cfg["model"]["backbone"]["type"]])
    data, entries = {}, {}
    for precision, proto in (("fp32", fp32), ("fp16", to_fp16(fp32))):
        clean(proto)
        onnx.checker.check_model(proto, full_check=True)
        name = f"{model_id}-{width}x{height}_b{BATCH}_{precision}.onnx"
        data[name] = proto.SerializeToString(deterministic=True)
        entries[name] = file_entry(proto, data[name], precision)

    record = {
        "model_id": model_id,
        "net_type": model_cfg["net_type"],
        "keypoints": keypoints,
        # DLC puts example names in the skeleton of each new project, and many users leave them there.
        "skeleton": [pair for pair in project.skeleton if set(pair) <= set(keypoints)],
        "input": {
            "size_wh": [width, height],
            "color_order": model_cfg["data"]["colormode"].lower(),
            "normalization": "imagenet",
        },
        "decode": decode,
        "outputs": {name: list(value.shape[1:]) for name, value in results.items()},
        "checkpoint": {
            "name": checkpoint.name,
            "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        },
        "export_tools": {name: version(name) for name in ("deeplabcut", "torch")},
        "fp16_conversion": {
            "tool": "onnxconverter-common",
            "version": version("onnxconverter-common"),
            "settings": FP16_SETTINGS,
            "after": ["remove graph.value_info"],
        },
        "files": entries,
    }

    # Write only now: a refused model must not leave a folder that blocks the next try.
    output.mkdir(parents=True)
    for name, content in data.items():
        (output / name).write_bytes(content)
    np.savez(output / "raw_reference.npz", image=image, **results)
    (output / "export.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def parse_size(text: str) -> tuple[int, int]:
    match = re.fullmatch(r"([1-9]\d*)x([1-9]\d*)", text)
    if not match:
        raise argparse.ArgumentTypeError(f"{text!r} is not WIDTHxHEIGHT, for example 640x480")
    return int(match[1]), int(match[2])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("project", type=Path, help="the folder of the DLC project")
    parser.add_argument("output", type=Path, help="a new folder")
    parser.add_argument("--model-id", help="the name of the model. The default is the Task of config.yaml")
    parser.add_argument("--run", help="the training run, when the current iteration has not exactly one. project.py lists them")
    parser.add_argument("--size", type=parse_size, help="WIDTHxHEIGHT. The default is the video size of config.yaml")
    args = parser.parse_args()
    try:
        record = convert(args.project.resolve(), args.output.resolve(), args.model_id, args.run, args.size)
    except ProjectError as error:
        sys.exit(f"error: {error}")
    print(f"Wrote {len(record['files'])} ONNX files")  # A Windows pipe cannot take each character of a path.


if __name__ == "__main__":
    main()
