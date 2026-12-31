"""The files that tell FreeMoCap how to run the model: the landmark schema, the sidecar and the pipeline.

The rules of these files are in the specs of skellytracker.
"""

from pathlib import Path
from typing import TYPE_CHECKING

from freemocap_plugin_kit import converter

if TYPE_CHECKING:
    from deeplabcut_plugin.convert import Model

PLUGIN = "deeplabcut"
SIDECAR_FORMAT, PIPELINE_FORMAT = "2.0.0-alpha.2", "2.0.0-alpha.3"
SEMANTICS = {"heatmap": "heatmap", "locref": "keypoint_offsets"}


def describe(work_folder: Path, model: "Model", name: str, license_id: str) -> dict[str, list[Path]]:
    """Write the three files, and return the arguments of `Host.done`. The ONNX files are in their place already."""
    model_id, (width, height), points = converter.model_id(name), model.size, model.points
    size, precisions = f"{height}x{width}", list(model.files)
    float32 = dict.fromkeys(precisions, "float32")  # also of the fp16 file
    schema = {
        "name": converter.schema_name(PLUGIN, model_id),
        "source": f"The DeepLabCut project of the user: {name}",
        "groups": [{"name": "points", "points": points}],
    }
    sidecar = {
        "schema_version": SIDECAR_FORMAT,
        "source": converter.source(PLUGIN),
        "model_id": model_id,
        "display_name": name,
        "role": ["keypoint_detector"],
        "license": converter.license_block(license_id),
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
        "source": converter.source(PLUGIN),
        "nodes": [
            {
                "id": "subject",
                "type": "onnx_model",
                "inputs": {"image": "frame.image"},
                "params": {"key": converter.model_key(PLUGIN, model_id), "size": size},
            }
        ],
        "outputs": {"keypoints": "subject.keypoints"},
    }
    return converter.write_files(work_folder, [sidecar], [pipeline], [schema])
