"""The comparison of raw outputs passes equal values, and refuses a wrong value, a wrong shape and a changed file."""

import hashlib
import json

import numpy as np
import pytest
from onnx import TensorProto, helper

from deeplabcut_exporter.parity.raw_outputs import compare


@pytest.fixture
def folder(tmp_path):
    """One file that doubles its input, with its record and its reference."""
    graph = helper.make_graph(
        [helper.make_node("Add", ["image", "image"], ["heatmap"])],
        "double",
        [helper.make_tensor_value_info("image", TensorProto.FLOAT, [3, 3, 4, 5])],
        [helper.make_tensor_value_info("heatmap", TensorProto.FLOAT, [3, 3, 4, 5])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 23)], ir_version=10)
    data = model.SerializeToString()
    (tmp_path / "double.onnx").write_bytes(data)
    record = {
        "outputs": {"heatmap": [3, 4, 5]},
        "files": {"double.onnx": {"batch": 3, "precision": "fp32", "sha256": hashlib.sha256(data).hexdigest()}},
    }
    (tmp_path / "export.json").write_text(json.dumps(record), encoding="utf-8")
    image = np.random.default_rng(0).standard_normal((6, 3, 4, 5), np.float32)

    def write_reference(heatmap):
        np.savez(tmp_path / "raw_reference.npz", image=image, heatmap=heatmap)

    write_reference(image * 2)
    return tmp_path, image, write_reference


def test_equal_values_pass(folder):
    converted = [f"double.onnx converted to batch {batch}" for batch in (1, 2, 6)]
    assert compare(folder[0]) == {name: {"heatmap": 0.0} for name in ("double.onnx", *converted)}


def test_one_wrong_value_is_refused(folder):
    path, image, write_reference = folder
    wrong = image * 2
    wrong[1, 2, 3, 4] += 0.1
    write_reference(wrong)
    with pytest.raises(ValueError, match="heatmap differs"):
        compare(path)


def test_a_wrong_shape_is_refused(folder):
    path, image, write_reference = folder
    write_reference(image[..., :4])
    with pytest.raises(ValueError, match="shape"):
        compare(path)


def test_a_changed_file_is_refused(folder):
    path = folder[0]
    (path / "double.onnx").write_bytes(b"changed")
    with pytest.raises(ValueError, match="not the file of export.json"):
        compare(path)
