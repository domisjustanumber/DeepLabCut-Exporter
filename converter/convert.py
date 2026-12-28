"""Convert a trained single-animal DeepLabCut (DLC) project to ONNX files.

    uv run python convert.py PROJECT OUTPUT

PROJECT is the folder of the project. The conversion reads three files of it: `config.yaml`, and `pytorch_config.yaml`
and the best checkpoint of the training run. OUTPUT is a new folder. It gets:

- one fp32 and one fp16 ONNX file, from the normalized image to the raw heatmaps and offsets. The input and the outputs
  of the fp16 file are float32 too;
- `export.json`: what the sidecar needs, with the field names of the sidecar spec, and the lineage of the files;
- `raw_reference.npz`: a random input and the outputs of DLC for it, for `deeplabcut_exporter/parity/raw_outputs.py`.
"""

import argparse
import hashlib
import json
import os
import re
from importlib.metadata import version
from pathlib import Path

os.environ.setdefault("DLClight", "True")
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import onnx
import torch
import yaml
from onnxconverter_common.float16 import convert_float_to_float16

BATCH = 3  # skellytracker makes each other batch size from this one.
REFERENCE_BATCH = 6
LOCAL_LICENSE = {
    "model": {"id": "unknown", "unknown_reason": "Converted for local use, and the user gave no license"},
    "training_data": "unknown",
    "training_data_unknown_reason": "Converted for local use, and the user gave no training data",
}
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


def describe_model(project_cfg, model_cfg) -> dict:
    """The input and the decode of a model, in the terms of the sidecar spec. Refuse a model that does not fit."""
    from deeplabcut.pose_estimation_pytorch.task import Task

    backbone = model_cfg["model"]["backbone"]["type"]
    heads = {name: head["type"] for name, head in model_cfg["model"]["heads"].items()}
    method = Task(model_cfg["method"])
    if project_cfg["multianimalproject"]:
        raise ValueError("Multi-animal projects are not supported")
    if method != Task.BOTTOM_UP or backbone not in OPSETS or heads != {"bodypart": "HeatmapHead"}:
        raise ValueError(
            f"Not supported: method {method.name}, backbone {backbone}, heads {heads}. "
            "Use a single-animal ResNet or HRNet with the heatmap head"
        )

    # Each transform here changes the picture that the network sees, so an unknown one must not pass.
    transforms = {name: value for name, value in dict(model_cfg["data"]["inference"]).items() if value}
    padding = transforms.pop("auto_padding", None) or {}
    if transforms.pop("normalize_images", None) is not True:
        raise ValueError("Not supported: data.inference.normalize_images must be true")
    transforms |= {name: padding[name] for name in ("min_width", "min_height") if padding.get(name)}
    if transforms:
        raise ValueError(f"Not supported: data.inference has {transforms}. Remove it, and train again")

    predictor = model_cfg["model"]["heads"]["bodypart"]["predictor"]
    if not predictor["apply_sigmoid"] and not predictor["clip_scores"]:
        raise ValueError("Not supported: the scores have no limit. Set clip_scores or apply_sigmoid of the predictor")
    refined = predictor["location_refinement"]
    return {
        "input": {
            "color_order": model_cfg["data"]["colormode"].lower(),
            "normalization": "imagenet",
            "divisors_wh": [padding.get("pad_width_divisor") or 1, padding.get("pad_height_divisor") or 1],
        },
        "decode": {
            "method": "heatmap",
            "score_activation": "sigmoid" if predictor["apply_sigmoid"] else "none",
            "cell_offset": 0.5,
            "refinement": "offsets" if refined else "none",
            **({"offset_scale": predictor["locref_std"]} if refined else {}),
        },
    }


def read_license(path: Path) -> dict:
    """Read the `license` block of the sidecar. The sidecar writer checks each field again."""
    block = yaml.safe_load(path.read_text(encoding="utf-8"))
    block = block.get("license") if isinstance(block, dict) else None
    model = block.get("model") if isinstance(block, dict) else None
    if not isinstance(model, dict) or model.get("id") in (None, "", "unknown"):
        raise ValueError(f"{path}: license.model.id must name the license of the model")
    if not block.get("training_data"):
        raise ValueError(f"{path}: license.training_data must list each dataset")
    try:
        json.dumps(block)
    except TypeError as error:
        raise ValueError(f"{path}: put quotes around each date in license ({error})") from error
    return block


def find_run(root: Path, project_cfg: dict, shuffle: int | None) -> Path:
    """The `train` folder of the one training run that has a checkpoint."""
    name = f"{project_cfg['Task']}{project_cfg['date']}-trainset"
    pattern = re.compile(re.escape(name) + r"\d+shuffle(\d+)")
    runs = {}
    for folder in sorted((root / "dlc-models-pytorch" / f"iteration-{project_cfg['iteration']}").glob("*/train")):
        match = pattern.fullmatch(folder.parent.name)
        if match and (folder / "pytorch_config.yaml").is_file() and any(folder.glob("snapshot*.pt")):
            runs[folder] = int(match[1])
    if not runs:
        raise ValueError(f"{root} has no trained PyTorch model. TensorFlow projects are not supported")
    found = [folder for folder, number in runs.items() if shuffle in (None, number)]
    if len(found) != 1:
        raise ValueError(f"Give one training run with --shuffle: {sorted(runs.values())}")
    return found[0]


def input_size(video_sets: dict | None, divisors: list[int], size: tuple[int, int] | None) -> list[int]:
    """The width and height of the input: the size of the videos, rounded up to what the network accepts."""
    if size is None:
        sizes = set()
        for video in (video_sets or {}).values():
            crop = (video or {}).get("crop")
            x1, x2, y1, y2 = map(int, crop.split(",") if isinstance(crop, str) else crop or (0, 0, 0, 0))
            sizes.add((x2 - x1, y2 - y1))
        if len(sizes) != 1 or min(min(sizes)) <= 0:
            raise ValueError(f"config.yaml gives no single video size: {sorted(sizes)}. Give one with --size")
        size = sizes.pop()
    return [-(-side // divisor) * divisor for side, divisor in zip(size, divisors, strict=True)]


def remove_debug_text(proto: onnx.ModelProto) -> None:
    """Remove the notes of torch. They hold the stack trace of each node, with the folder paths of this computer."""
    if proto.functions:
        raise ValueError("The export has local functions, which this step does not clean")
    graph = proto.graph
    for item in (proto, graph, *graph.node, *graph.input, *graph.output, *graph.initializer, *graph.value_info):
        item.ClearField("metadata_props")
        item.ClearField("doc_string")


def to_onnx(raw: RawOutputs, batch: int, width: int, height: int, opset: int) -> onnx.ModelProto:
    proto = torch.onnx.export(
        raw,
        (torch.zeros(batch, 3, height, width),),
        dynamo=True,
        opset_version=opset,
        input_names=["image"],
        output_names=raw.names,
        verbose=False,
    ).model_proto
    remove_debug_text(proto)
    if any(tensor.data_type == onnx.TensorProto.INT64 for tensor in proto.graph.initializer):
        # The batch conversion of skellytracker reads the length of a shape constant in this list as the batch size.
        proto.graph.ClearField("value_info")
    return proto


def to_fp16(fp32: onnx.ModelProto) -> onnx.ModelProto:
    copy = onnx.ModelProto()
    copy.CopyFrom(fp32)  # The converter changes the model that it gets.
    proto = convert_float_to_float16(copy, **FP16_SETTINGS)
    proto.graph.ClearField("value_info")  # Its shape vectors make the batch conversion of skellytracker fail.
    return proto


def file_entry(proto: onnx.ModelProto, batch: int, precision: str) -> tuple[bytes, dict]:
    onnx.checker.check_model(proto, full_check=True)
    data = proto.SerializeToString(deterministic=True)
    return data, {
        "batch": batch,
        "precision": precision,
        "opset": proto.opset_import[0].version,
        "ir_version": proto.ir_version,
        "sha256": hashlib.sha256(data).hexdigest(),
        "bytes": len(data),
        "published": None,
    }


def convert(
    project: Path,
    output: Path,
    model_id: str | None = None,
    license_file: Path | None = None,
    shuffle: int | None = None,
    size: tuple[int, int] | None = None,
) -> dict:
    import deeplabcut
    from deeplabcut.pose_estimation_pytorch.apis.utils import get_model_snapshots
    from deeplabcut.pose_estimation_pytorch.config import PoseConfig
    from deeplabcut.pose_estimation_pytorch.models.model import PoseModel
    from deeplabcut.pose_estimation_pytorch.task import Task

    if output.exists():
        raise FileExistsError(f"{output} exists. Give a new folder")
    if not (project / "config.yaml").is_file():
        raise FileNotFoundError(f"{project} has no config.yaml. Give the folder of a DeepLabCut project")
    license_block = read_license(license_file) if license_file else LOCAL_LICENSE
    project_cfg = yaml.safe_load((project / "config.yaml").read_text(encoding="utf-8-sig"))
    model_id = model_id or re.sub(r"[^a-z0-9]+", "-", str(project_cfg["Task"]).lower()).strip("-")
    if not re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", model_id):
        raise ValueError(f"Give a --model-id of the characters a-z, 0-9 and -, not {model_id!r}")
    run = find_run(project, project_cfg, shuffle)
    model_cfg = PoseConfig.from_any(run / "pytorch_config.yaml").to_dict()
    facts = describe_model(project_cfg, model_cfg)
    keypoints = list(model_cfg["metadata"]["bodyparts"])
    skeleton = [list(pair) for pair in project_cfg.get("skeleton") or []]
    unknown = {name for pair in skeleton for name in pair} - set(keypoints)
    if unknown:
        raise ValueError(f"The skeleton of config.yaml names unknown body parts: {sorted(unknown)}")
    width, height = input_size(project_cfg.get("video_sets"), facts["input"].pop("divisors_wh"), size)

    # The last snapshot of DLC is the best one, when the training found a best one.
    checkpoint = get_model_snapshots(-1, run, Task(model_cfg["method"]))[0].path
    model = PoseModel.build(model_cfg["model"])
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["model"], strict=True)
    raw = RawOutputs(model).eval()
    facts["decode"]["stride"] = model.get_stride("bodypart")

    image = np.random.default_rng(0).standard_normal((REFERENCE_BATCH, 3, height, width), np.float32)
    with torch.inference_mode():
        values = [value.numpy() for value in raw(torch.from_numpy(image))]
    results = dict(zip(raw.names, values, strict=True))
    fp32 = to_onnx(raw, BATCH, width, height, OPSETS[model_cfg["model"]["backbone"]["type"]])
    files = {
        f"{model_id}-{width}x{height}_b{BATCH}_{precision}.onnx": file_entry(proto, BATCH, precision)
        for precision, proto in (("fp32", fp32), ("fp16", to_fp16(fp32)))
    }
    record = {
        "model_id": model_id,
        "net_type": model_cfg["net_type"],
        "keypoints": keypoints,
        "skeleton": skeleton,
        "input": {"size_wh": [width, height], **facts["input"]},
        "decode": facts["decode"],
        "outputs": {name: list(value.shape[1:]) for name, value in results.items()},
        "license": license_block,
        "checkpoint": {
            "name": checkpoint.name,
            "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        },
        "export_tools": {"deeplabcut": deeplabcut.__version__, "torch": torch.__version__},
        "fp16_conversion": {
            "tool": "onnxconverter-common",
            "version": version("onnxconverter-common"),
            "settings": FP16_SETTINGS,
            "after": ["remove graph.value_info"],
        },
        "files": {name: entry for name, (_, entry) in files.items()},
    }

    # Write only now: a refused model must not leave a folder that blocks the next try.
    output.mkdir(parents=True)
    for name, (data, _) in files.items():
        (output / name).write_bytes(data)
    np.savez(output / "raw_reference.npz", image=image, **results)
    (output / "export.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def parse_size(text: str) -> tuple[int, int]:
    width, height = text.split("x")
    return int(width), int(height)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("project", type=Path, help="the folder of the DLC project")
    parser.add_argument("output", type=Path, help="a new folder")
    parser.add_argument("--model-id", help="the name of the model. The default is the Task of config.yaml")
    parser.add_argument("--shuffle", type=int, help="the number of the training run, when the project has more than one")
    parser.add_argument("--size", type=parse_size, help="WIDTHxHEIGHT. The default is the video size of config.yaml")
    parser.add_argument(
        "--license", type=Path, help="YAML file with the `license` block of the sidecar. A local model needs none"
    )
    args = parser.parse_args()
    record = convert(
        args.project.resolve(), args.output.resolve(), args.model_id, args.license, args.shuffle, args.size
    )
    print(f"Wrote {len(record['files'])} files to {args.output}")


if __name__ == "__main__":
    main()
