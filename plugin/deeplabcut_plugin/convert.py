"""The convert step: from a trained single-animal DeepLabCut (DLC) project to ONNX files. It knows nothing about FreeMoCap.

It reads three files of the project: `config.yaml`, and `pytorch_config.yaml` and the best checkpoint of the training
run. It writes one fp32 and one fp16 ONNX file, from the normalized image to the raw heatmaps and offsets. The input and
the outputs of the fp16 file are float32 too.
"""

import hashlib
import os
import re
from collections.abc import Callable
from dataclasses import dataclass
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

from deeplabcut_plugin.compare import draw_points, largest_difference, make_test_input
from deeplabcut_plugin.project import Project, ProjectError, read_yaml, reading

BATCH = 3  # skellytracker makes each other batch size from this one.
# 23 is the newest opset that the exporter of torch 2.14.1 supports (ONNX_MAX_OPSET). From opset 21, the CUDA EP runs a
# part of each GroupNormalization of the ResNet on the CPU. At opset 20, torch writes InstanceNormalization in its place.
OPSETS = {"ResNet": 20, "HRNet": 23}
# The largest difference of one raw value from DLC, as a share of the largest value of its output. The fp16 limit finds a
# broken conversion only: ONNX Runtime calculates parts of an fp16 file in float32 on the CPU.
LIMITS = {"fp32": 1e-3, "fp16": 5e-2}


@dataclass(frozen=True)
class Model:
    """The converted model: what its sidecar says, with the field names of the sidecar spec, and the comparison with DLC."""

    points: list[str]
    edges: list[list[str]]
    size: tuple[int, int]  # width and height
    decode: dict
    outputs: dict[str, list[int]]  # the shape of each output, without the batch
    files: dict[str, tuple[str, str]]  # for each precision: the file name and the SHA-256
    differences: dict[str, float]  # for each precision: the largest difference from DLC
    picture: bytes | None  # a PNG with the points of the fp32 file, when the project has a labelled picture
    batch: int = BATCH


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
    copy.CopyFrom(fp32)  # The next step changes the model that it gets.
    return convert_float_to_float16(copy, keep_io_types=True)


def point_names(bodyparts: list[str]) -> dict[str, str]:
    """The name of each point in FreeMoCap, which has no space and no `/`."""
    names = {str(part): re.sub(r"[\s/]+", "_", str(part).strip()) for part in bodyparts}
    if len(set(names.values())) != len(names):
        raise ProjectError("Two points of the project have the same name when spaces become underscores. Rename one in DeepLabCut")
    return names


def load_model(run: Path, model_cfg: dict) -> PoseModel:
    # The last snapshot of DLC is the best one, when the training found a best one.
    with reading(run):
        checkpoint = get_model_snapshots(-1, run, Task(model_cfg["method"]))[0].path
    with reading(checkpoint):
        model = PoseModel.build(model_cfg["model"])
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["model"], strict=True)
    return model.eval()


def convert(
    project: Project,
    run_name: str,
    camera_size: tuple[int, int],
    folder: Path,
    file_stem: str,
    progress: Callable[[float, str], None] = lambda fraction, text: None,
) -> Model:
    """Write the ONNX files into `folder`. Raise `ProjectError` when the conversion cannot use the project."""
    run = project.runs[run_name]
    progress(0.1, "Reading the network")
    with reading(run / "pytorch_config.yaml"):
        model_cfg = PoseConfig.from_dict(read_yaml(run / "pytorch_config.yaml")).to_dict()
        check_supported(model_cfg)
    names = point_names(model_cfg["metadata"]["bodyparts"])
    width, height = input_size(camera_size, model_cfg)
    model = load_model(run, model_cfg)
    predictor, stride = model.heads["bodypart"].predictor, model.get_stride("bodypart")
    decode = decode_block(predictor, stride)

    raw = RawOutputs(model)
    test_input, picture = make_test_input(project.folder, BATCH, width, height)
    with torch.inference_mode():
        expected = {name: value.numpy() for name, value in zip(raw.names, raw(torch.from_numpy(test_input)), strict=True)}
    if expected["heatmap"].shape[1] != len(names):
        raise ProjectError(f"The model gives {expected['heatmap'].shape[1]} points, but the project has {len(names)}")

    progress(0.3, "Converting to ONNX")
    fp32 = to_onnx(raw, width, height, OPSETS[model_cfg["model"]["backbone"]["type"]])
    protos = {"fp32": fp32, "fp16": to_fp16(fp32)}

    progress(0.7, "Comparing with DeepLabCut")
    files, differences, outputs = {}, {}, {}
    for precision, proto in protos.items():
        clean(proto)
        onnx.checker.check_model(proto, full_check=True)
        files[precision] = proto.SerializeToString(deterministic=True)
        differences[precision], outputs[precision] = largest_difference(files[precision], test_input, expected)
        if not differences[precision] <= LIMITS[precision]:
            raise ProjectError(f"The converted {precision} model gives other results than DeepLabCut: {differences[precision]:.2%} apart")
    if picture is not None:
        first = {name: torch.from_numpy(value[:1]) for name, value in outputs["fp32"].items()}
        [[points]] = predictor(stride, first)["poses"].numpy()  # one picture, one subject
        picture = draw_points(picture, dict(zip(names.values(), points, strict=True)))

    folder.mkdir(parents=True, exist_ok=True)
    file_names = {precision: f"{file_stem}-{width}x{height}_b{BATCH}_{precision}.onnx" for precision in files}
    for precision, data in files.items():
        (folder / file_names[precision]).write_bytes(data)
    return Model(
        points=list(names.values()),
        # DLC puts example names in the skeleton of each new project, and many users leave them there.
        edges=[[names[point] for point in line] for line in project.skeleton if len(line) == 2 and set(line) <= set(names)],
        size=(width, height),
        decode=decode,
        outputs={name: list(value.shape[1:]) for name, value in expected.items()},
        files={precision: (file_names[precision], hashlib.sha256(data).hexdigest()) for precision, data in files.items()},
        differences=differences,
        picture=picture,
    )
