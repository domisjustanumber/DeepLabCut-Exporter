"""Let DLC train a small drawn project on the CPU, with no download, and convert it.

The comparison runs in the exporter environment, so install that one too (`uv sync --frozen` in the root folder).
"""

import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(Path(__file__).parents[1]))

import convert
import cv2
import numpy as np
import onnx
import pandas as pd
import pytest

ROOT = Path(__file__).parents[2]
NAMES = ["nose", "tail"]
WIDTH, HEIGHT = 128, 96
LICENSE = """license:
  model: {id: CC0-1.0}
  training_data:
    - {name: drawn dots, use: training, license: {id: CC0-1.0}}
"""


def make_project(folder: Path) -> Path:
    from deeplabcut.utils import auxiliaryfunctions as af

    root = folder / "project"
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
    return root / "config.yaml"


@pytest.fixture(scope="module", params=["resnet_50", "hrnet_w18"])
def trained(request, tmp_path_factory):
    """A folder with only the three files that the conversion reads."""
    import deeplabcut
    from deeplabcut.core.engine import Engine
    from deeplabcut.pose_estimation_pytorch.models.model import PoseModel

    config = make_project(tmp_path_factory.mktemp(request.param))
    build = PoseModel.build
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(PoseModel, "build", lambda cfg, **kw: build(cfg, **{**kw, "pretrained_backbone": False}))
        deeplabcut.create_training_dataset(
            config, Shuffles=[1], net_type=request.param, engine=Engine.PYTORCH, userfeedback=False
        )
        deeplabcut.train_network(config, shuffle=1, engine=Engine.PYTORCH, device="cpu", epochs=1, batch_size=4)
    small = config.parents[1] / "small"
    [model_config] = config.parent.glob("dlc-models-pytorch/*/*/train/pytorch_config.yaml")
    checkpoint = max(model_config.parent.glob("snapshot*.pt"))
    for file in (config, model_config, checkpoint):
        target = small / file.relative_to(config.parent)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(file, target)
    return request.param, small


@pytest.fixture(scope="module")
def exports(trained):
    """Two conversions in two processes. The size of the HRNet needs rounding."""
    net_type, project = trained
    folders = [project.parent / "export1", project.parent / "export2"]
    options = ["--size", "130x90"] if net_type == "hrnet_w18" else []
    command = [sys.executable, str(ROOT / "converter/convert.py"), str(project)]
    runs = [subprocess.Popen([*command, str(folder), *options]) for folder in folders]
    assert [run.wait() for run in runs] == [0, 0]
    return net_type, folders


def test_two_conversions_are_equal(exports):
    first, second = (json.loads((folder / "export.json").read_text(encoding="utf-8")) for folder in exports[1])
    assert first == second


def test_the_record_describes_the_model(exports):
    net_type, (folder, _) = exports
    record = json.loads((folder / "export.json").read_text(encoding="utf-8"))
    # HRNet needs multiples of 32. The heatmaps have one cell more than the size divided by the stride.
    width, height, stride = {"resnet_50": (128, 96, 8), "hrnet_w18": (160, 96, 2)}[net_type]
    cells = [height // stride + 1, width // stride + 1]
    assert record["net_type"] == net_type
    assert record["model_id"] == "dots"
    assert record["keypoints"] == NAMES
    assert record["skeleton"] == [NAMES]
    assert record["input"] == {"size_wh": [width, height], "color_order": "rgb", "normalization": "imagenet"}
    assert record["outputs"] == {"heatmap": [2, *cells], "locref": [4, *cells]}
    assert record["decode"] == {
        "method": "heatmap", "score_activation": "none", "cell_offset": 0.5,
        "refinement": "offsets", "offset_scale": 7.2801, "stride": stride,
    }  # fmt: skip
    assert record["license"] == convert.LOCAL_LICENSE
    files = [(entry["batch"], entry["precision"]) for entry in record["files"].values()]
    assert files == [(3, "fp32"), (3, "fp16")]


def test_the_resnet_has_no_group_normalization(exports):
    """The CUDA EP runs a part of that operator on the CPU."""
    net_type, (folder, _) = exports
    for path in folder.glob("*.onnx"):
        proto = onnx.load(path)
        assert proto.opset_import[0].version == {"resnet_50": 20, "hrnet_w18": 23}[net_type]
        assert "GroupNormalization" not in {node.op_type for node in proto.graph.node}


def test_an_fp16_file_calculates_in_float16_and_keeps_float32_inputs_and_outputs(exports):
    folder = exports[1][0]
    fp32, fp16 = (onnx.load(folder / next(p.name for p in folder.glob(f"*_b3_{name}.onnx"))) for name in ("fp32", "fp16"))
    assert {t.data_type for t in fp16.graph.initializer if t.data_type != onnx.TensorProto.INT64} == {onnx.TensorProto.FLOAT16}
    for value in (*fp16.graph.input, *fp16.graph.output):
        assert value.type.tensor_type.elem_type == onnx.TensorProto.FLOAT
    assert [v.name for v in fp16.graph.output] == [v.name for v in fp32.graph.output]
    assert not fp16.graph.value_info


def test_the_files_hold_no_notes_of_torch(exports):
    folder = exports[1][0]
    for name, entry in json.loads((folder / "export.json").read_text(encoding="utf-8"))["files"].items():
        data = (folder / name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == entry["sha256"]
        proto = onnx.load_from_string(data)
        assert not any(node.metadata_props for node in proto.graph.node)
        for tensor in proto.graph.initializer:
            tensor.ClearField("raw_data")  # The bytes of the weights can spell ".py" by chance.
        assert b".py" not in proto.SerializeToString(), "the file holds a stack trace"


def test_skellytracker_gives_the_raw_outputs_of_dlc(exports):
    command = ["uv", "run", "--project", str(ROOT), "python", "-m", "deeplabcut_exporter.parity.raw_outputs"]
    subprocess.run([*command, str(exports[1][0])], cwd=ROOT, check=True)


def test_a_model_that_the_sidecar_cannot_describe_is_refused(trained):
    from deeplabcut.pose_estimation_pytorch.config import PoseConfig

    [model_config] = trained[1].glob("dlc-models-pytorch/*/*/train/pytorch_config.yaml")
    project_cfg, model_cfg = {"multianimalproject": False}, PoseConfig.from_any(model_config).to_dict()
    convert.describe_model(project_cfg, model_cfg)

    def refuses(match, change):
        project, model = copy.deepcopy(project_cfg), copy.deepcopy(model_cfg)
        change(project, model)
        with pytest.raises(ValueError, match=match):
            convert.describe_model(project, model)

    inference = lambda model: model["data"]["inference"]  # noqa: E731
    predictor = lambda model: model["model"]["heads"]["bodypart"]["predictor"]  # noqa: E731
    refuses("Multi-animal", lambda p, m: p.update(multianimalproject=True))
    refuses("backbone CSPNeXt", lambda p, m: m["model"]["backbone"].update(type="CSPNeXt"))
    refuses("resize", lambda p, m: inference(m).update(resize={"height": 64, "width": 64}))
    refuses("scale_to_unit_range", lambda p, m: inference(m).update(scale_to_unit_range=True))
    refuses("min_width", lambda p, m: inference(m).update(auto_padding={"min_width": 640}))
    refuses("normalize_images", lambda p, m: inference(m).update(normalize_images=False))
    refuses("no limit", lambda p, m: predictor(m).update(apply_sigmoid=False, clip_scores=False))


def test_a_refused_conversion_leaves_no_folder(trained, tmp_path):
    license_file = tmp_path / "license.yaml"
    license_file.write_text(LICENSE.replace("drawn dots", "2026-12-27"), encoding="utf-8")
    with pytest.raises(ValueError, match="quotes around each date"):
        convert.convert(trained[1], tmp_path / "out", license_file=license_file)
    assert not (tmp_path / "out").exists()


def test_a_folder_that_is_no_project_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError, match="no config.yaml"):
        convert.convert(tmp_path, tmp_path / "out")


def test_the_training_run_is_the_only_one_with_a_checkpoint(tmp_path):
    project_cfg = {"Task": "dots", "date": "Jan1", "iteration": 0}
    with pytest.raises(ValueError, match="no trained PyTorch model"):
        convert.find_run(tmp_path, project_cfg, None)
    runs = {}
    for number in (1, 2, 3):
        runs[number] = tmp_path / f"dlc-models-pytorch/iteration-0/dotsJan1-trainset80shuffle{number}/train"
        runs[number].mkdir(parents=True)
        (runs[number] / "pytorch_config.yaml").touch()
    (runs[2] / "snapshot-best-100.pt").touch()
    assert convert.find_run(tmp_path, project_cfg, None) == runs[2]
    (runs[3] / "snapshot-050.pt").touch()
    with pytest.raises(ValueError, match=r"--shuffle: \[2, 3\]"):
        convert.find_run(tmp_path, project_cfg, None)
    assert convert.find_run(tmp_path, project_cfg, 3) == runs[3]


def test_the_input_size_is_the_one_video_size_or_the_given_one():
    videos = {"a.mp4": {"crop": "0, 640, 0, 480"}, "b.mp4": {"crop": [10, 650, 20, 500]}}
    assert convert.input_size(videos, [1, 1], None) == [640, 480]
    assert convert.input_size(videos, [32, 32], (130, 90)) == [160, 96]
    for bad in (None, {"a.mp4": None}, {**videos, "c.mp4": {"crop": "0, 800, 0, 600"}}):
        with pytest.raises(ValueError, match="--size"):
            convert.input_size(bad, [1, 1], None)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "license: {}",
        "license: {model: {id: unknown}, training_data: [{name: a}]}",
        "license: {model: {id: MIT}, training_data: []}",
    ],
)
def test_an_incomplete_license_is_refused(tmp_path, text):
    path = tmp_path / "license.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="license"):
        convert.read_license(path)
