"""Train a small drawn project on the CPU, with no download, and read its handover folder."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(Path(__file__).parents[1]))

import cv2
import numpy as np
import onnx
import pandas as pd
import pytest
import torch
import train

ROOT = Path(__file__).parents[2]
NAMES = ["nose", "tail"]
WIDTH, HEIGHT = 128, 96
LICENSE = """license:
  model: {id: CC0-1.0}
  training_data:
    - {name: drawn dots, use: training, license: {id: CC0-1.0}}
"""


@pytest.fixture
def project(tmp_path, monkeypatch):
    from deeplabcut.pose_estimation_pytorch.models.model import PoseModel
    from deeplabcut.utils import auxiliaryfunctions as af

    build = PoseModel.build
    monkeypatch.setattr(PoseModel, "build", lambda cfg, **kw: build(cfg, **{**kw, "pretrained_backbone": False}))

    root = tmp_path / "project"
    images = root / "labeled-data" / "clip"
    images.mkdir(parents=True)
    points = np.random.default_rng(0).uniform(20, 76, (10, 2, 2)).round(1)
    files = [f"img{i:03d}.png" for i in range(len(points))]
    for file, pair in zip(files, points, strict=True):
        image = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
        for (x, y), color in zip(pair, [(255, 0, 0), (0, 0, 255)], strict=True):
            cv2.circle(image, (int(x), int(y)), 5, color, -1)
        cv2.imwrite(str(images / file), image)
    columns = pd.MultiIndex.from_product([["me"], NAMES, ["x", "y"]], names=["scorer", "bodyparts", "coords"])
    index = pd.MultiIndex.from_tuples([("labeled-data", "clip", file) for file in files])
    pd.DataFrame(points.reshape(10, 4), index=index, columns=columns).to_hdf(
        images / "CollectedData_me.h5", key="df_with_missing", mode="w"
    )
    config, _ = af.create_config_template()
    config.update(
        Task="dots", scorer="me", date="Jan1", project_path=str(root), bodyparts=NAMES, skeleton=[NAMES],
        video_sets={str(root / "videos" / "clip.mp4"): {"crop": f"0, {WIDTH}, 0, {HEIGHT}"}},
        multianimalproject=False, TrainingFraction=[0.8], iteration=0, engine="pytorch",
    )  # fmt: skip
    af.write_config(root / "config.yaml", config)
    (tmp_path / "license.yaml").write_text(LICENSE, encoding="utf-8")
    return root / "config.yaml"


@pytest.mark.parametrize("net_type", ["resnet_50", "hrnet_w18"])
def test_train_then_handover(project, tmp_path, net_type):
    train.train(project, net_type, 1, "cpu", 1, 4)
    output = tmp_path / "handover"
    train.write_handover(project, output, tmp_path / "license.yaml", 1)

    handover = json.loads((output / "handover.json").read_text(encoding="utf-8"))
    checkpoint = (output / "checkpoint.pt").read_bytes()
    assert handover["checkpoint_sha256"] == hashlib.sha256(checkpoint).hexdigest()
    assert handover["net_type"] == net_type
    assert handover["keypoints"] == NAMES
    assert handover["skeleton"] == [NAMES]
    assert handover["training_image_sizes_wh"] == [[WIDTH, HEIGHT]]
    assert handover["license"]["model"] == {"id": "CC0-1.0"}
    assert "model" in torch.load(output / "checkpoint.pt", map_location="cpu", weights_only=True)
    assert (output / "pytorch_config.yaml").is_file()

    with pytest.raises(FileExistsError, match="Shuffle 1"):
        train.train(project, net_type, 1, "cpu", 1, 4)
    with pytest.raises(FileExistsError):
        train.write_handover(project, output, tmp_path / "license.yaml", 1)


    check_raw_export(output, tmp_path, net_type)


def test_each_network_trains_on_the_same_images(project, monkeypatch):
    import deeplabcut
    from deeplabcut.pose_estimation_pytorch.data.dlcloader import DLCLoader

    monkeypatch.setattr(deeplabcut, "train_network", lambda *args, **kwargs: None)
    train.train(project, "resnet_50", 1, "cpu", 1, 4)
    train.train(project, "hrnet_w18", 2, "cpu", 1, 4)
    first, second = ({k: sorted(map(int, v)) for k, v in DLCLoader(project, shuffle=n).split.items()} for n in (1, 2))
    assert first == second
    assert len(first["test"]) == 2


def check_raw_export(handover, tmp_path, net_type):
    """Export two times in two processes, and compare the files with DLC in the exporter environment."""
    script = ROOT / "deeplabcut_exporter/families/heatmap/raw_export.py"
    folders = [tmp_path / "export1", tmp_path / "export2"]
    size = {"resnet_50": "128x96", "hrnet_w18": "130x90"}[net_type]
    runs = [
        subprocess.Popen([sys.executable, str(script), str(handover), str(folder), "--model-id", "dots", "--size", size])
        for folder in folders
    ]
    assert [run.wait() for run in runs] == [0, 0]
    first, second = (json.loads((folder / "export.json").read_text(encoding="utf-8")) for folder in folders)
    assert first == second

    # HRNet needs multiples of 32. The heatmaps have one cell more than the size divided by the stride.
    width, height, stride = {"resnet_50": (128, 96, 8), "hrnet_w18": (160, 96, 2)}[net_type]
    cells = [height // stride + 1, width // stride + 1]
    assert first["input_size_wh"] == [width, height]
    assert first["outputs"] == {"heatmap": [2, *cells], "offsets": [4, *cells]}
    assert first["decode"]["stride"] == stride
    assert first["decode"]["offset_scale"] == 7.2801
    assert [facts["batch"] for facts in first["files"].values()] == [1, 2, 3, 6]
    for name in first["files"]:
        data = (folders[0] / name).read_bytes()
        assert b".py" not in data, "the file holds a stack trace"
        assert not any(node.metadata_props for node in onnx.load_from_string(data).graph.node)

    command = ["uv", "run", "--project", str(ROOT), "python", "-m", "deeplabcut_exporter.parity.raw_outputs"]
    subprocess.run([*command, str(folders[0])], cwd=ROOT, check=True)


def test_other_networks_are_refused_before_training(project):
    with pytest.raises(ValueError, match="method TOP_DOWN, backbone CSPNeXt"):
        train.train(project, "rtmpose_s", 1, "cpu", 1, 4)
    assert not list(project.parent.rglob("*.pt"))


@pytest.mark.parametrize(
    "text",
    [
        "",
        "license: {}",
        "license: {model: {id: unknown}, training_data: [{name: a}]}",
        "license: {model: {id: MIT}, training_data: []}",
    ],
)
def test_missing_license_is_refused(tmp_path, text):
    path = tmp_path / "license.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="license"):
        train.read_license(path)
