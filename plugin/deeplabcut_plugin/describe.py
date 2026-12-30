"""The files that tell FreeMoCap how to run the model: the landmark schema, the sidecar and the pipeline.

The rules of these files are in the specs of skellytracker.
"""

import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from deeplabcut_plugin.project import ProjectError

if TYPE_CHECKING:
    from deeplabcut_plugin.convert import Model

PLUGIN = "deeplabcut"
VERSION = "1.0.0"
"""A new import with the same name replaces the old one, so there is no second version."""
SIDECAR_FORMAT, PIPELINE_FORMAT = "2.0.0-alpha.2", "2.0.0-alpha.3"
MAX_NAME = 50

LICENSE = {
    "model": {"id": "unknown", "unknown_reason": "The user imported this model and gave no license."},
    "training_data": "unknown",
    "training_data_unknown_reason": "The user imported this model and did not name the training images.",
}
SEMANTICS = {"heatmap": "heatmap", "locref": "keypoint_offsets"}


def model_id_for(name: str) -> str:
    """The id of the model and of the pipeline for a name of the user. An id starts with a letter."""
    words = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    if not words:
        raise ProjectError("Give a name with a letter from a to z or a number.")
    if re.fullmatch("con|prn|aux|nul|(com|lpt)[0-9]", words):
        raise ProjectError("Windows does not allow this name for a file. Give another name.")
    model_id = words if words[0].isalpha() else f"dlc-{words}"
    if len(model_id) > MAX_NAME:
        raise ProjectError("This name is too long. Give a shorter one.")
    return model_id


def write_files(work_folder: Path, model: "Model", name: str, model_id: str) -> dict[str, list[Path]]:
    """Write the three files, and return the arguments of `Host.done`. The ONNX files are in their place already."""
    (width, height), points = model.size, model.points
    size, precisions = f"{width}x{height}", list(model.files)
    float32 = dict.fromkeys(precisions, "float32")  # also of the fp16 file
    source = {"name": PLUGIN, "version": VERSION}
    schema = {
        "name": f"{PLUGIN}_{model_id.replace('-', '_')}",
        "source": f"The DeepLabCut project of the user: {name}",
        "groups": [{"name": "points", "points": points}],
    }
    sidecar = {
        "schema_version": SIDECAR_FORMAT,
        "source": source,
        "model_id": model_id,
        "display_name": name,
        "role": ["keypoint_detector"],
        "license": LICENSE,
        "input": {
            "name": "image",
            "dtype": float32,
            "color_format": "rgb",  # the only one of DeepLabCut 3
            "normalization": "imagenet",
            "resize": {"method": "fit", "pad_value": 0, "interpolation": "linear"},
        },
        "batching": {"batch": model.batch, "batch_conversion": {"profile_id": "static-batch-v1"}},
        "outputs": [
            {"name": output, "dtype": float32, "shape": [-1, shape[0], -1, -1], "semantic": SEMANTICS[output]}
            for output, shape in model.outputs.items()
        ],
        "keypoint": {
            "estimator_type": "bottom_up",
            "geometry": "2d",
            "landmark_schema": schema["name"],
            "point_names": points,
            "skeletons": [{"name": "project", "edges": model.edges}],
            "decode": model.decode,
        },
        "sizes": {
            size: {
                "input": {"shape": [-1, 3, height, width], "resize": {"target_size": [height, width]}},
                "onnx": {
                    "precision_artifacts": {
                        precision: {"filename": file, "sha256": sha256} for precision, (file, sha256) in model.files.items()
                    },
                    "output_shapes": [[model.batch, *shape] for shape in model.outputs.values()],
                },
            }
        },
    }
    pipeline = {
        "schema_version": PIPELINE_FORMAT,
        "pipeline_id": model_id,
        "name": name,
        "description": f"{len(points)} points of a DeepLabCut project.",
        "source": source,
        "nodes": [
            {
                "id": "subject",
                "type": "onnx_model",
                "inputs": {"image": "frame.image"},
                "params": {"key": f"{model_id}@{PLUGIN}=={VERSION}", "size": size},
            }
        ],
        "outputs": {"keypoints": "subject.keypoints"},
    }
    return {
        "landmark_schemas": [_write(work_folder / "landmark_schemas" / f"{schema['name']}.yaml", schema)],
        "models": [_write(work_folder / PLUGIN / model_id / f"{model_id}.yaml", sidecar)],
        "pipelines": [_write(work_folder / "pipelines" / f"{model_id}.pipeline.yaml", pipeline)],
    }


def _write(path: Path, data: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8", newline="\n")
    return path
