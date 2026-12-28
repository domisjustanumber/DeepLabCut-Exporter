"""Let DLC train a small drawn project on the CPU, with no download, and convert it.

The comparison runs in the exporter environment, so install that one too (`uv sync --frozen` in the root folder).
"""

import argparse
import copy
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import convert
import cv2
import numpy as np
import onnx
import pandas as pd
import pytest
from project import ProjectError, choose_run, read_project, video_sizes

ROOT = Path(__file__).parents[2]
NAMES = ["nose", "tail"]
WIDTH, HEIGHT = 128, 96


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
        Task="dots", scorer="me", date="Jan1", project_path=str(root), bodyparts=NAMES, skeleton=[NAMES, ["objectA", "bodypart3"]],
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
    command = ["uv", "run", "--project", str(ROOT), "python", "-m", "deeplabcut_exporter.raw_outputs"]
    subprocess.run([*command, str(exports[1][0])], cwd=ROOT, check=True)


def set_field(model_cfg, path, value):
    *parents, last = path.split(".")
    for name in parents:
        model_cfg = model_cfg[name]
    model_cfg[last] = value


def test_a_model_that_the_sidecar_cannot_describe_is_refused(trained):
    from deeplabcut.pose_estimation_pytorch.config import PoseConfig

    project = read_project(trained[1])
    model_cfg = PoseConfig.from_any(project.runs[project.run] / "pytorch_config.yaml").to_dict()
    convert.check_supported(model_cfg)
    for match, path, value in (
        ("backbone CSPNeXt", "model.backbone.type", "CSPNeXt"),
        ("resize", "data.inference.resize", {"height": 64, "width": 64}),
        ("scale_to_unit_range", "data.inference.scale_to_unit_range", True),
        ("min_width", "data.inference.auto_padding", {"min_width": 640}),
        ("normalize_images", "data.inference.normalize_images", False),
        ("memory replay", "train_settings.weight_init", {"memory_replay": True}),
    ):
        changed = copy.deepcopy(model_cfg)
        set_field(changed, path, value)
        with pytest.raises(ProjectError, match=match):
            convert.check_supported(changed)


def test_scores_with_no_limit_are_refused():
    assert convert.decode_block(convert.HeatmapPredictor(), 8)["score_activation"] == "sigmoid"
    with pytest.raises(ProjectError, match="no limit"):
        convert.decode_block(convert.HeatmapPredictor(apply_sigmoid=False), 8)


def test_a_refusal_is_one_line_and_leaves_no_folder(tmp_path):
    command = [sys.executable, str(ROOT / "converter/convert.py"), str(tmp_path), str(tmp_path / "out")]
    run = subprocess.run(command, capture_output=True, text=True)
    assert run.returncode == 1
    assert run.stderr.splitlines()[-1].startswith("error: ") and "no config.yaml" in run.stderr
    assert "Traceback" not in run.stderr
    assert not (tmp_path / "out").exists()


CONFIG = "{Task: dots, date: Jan1, iteration: 0}"


def make_run(project, name):
    run = project / "dlc-models-pytorch" / name / "train"
    run.mkdir(parents=True)
    (run / "pytorch_config.yaml").touch()
    (run / "snapshot-050.pt").touch()
    return run


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("{Task: a, iteration: 0, multianimalproject: true}", "Multi-animal"),
        ("{Task: a}", "Cannot read .*config.yaml: KeyError: 'iteration'"),
        ("{Task: [}", "Cannot read .*config.yaml"),
        (CONFIG, "PyTorch engine"),
    ],
)
def test_a_project_that_cannot_be_used_is_refused(tmp_path, text, match):
    (tmp_path / "config.yaml").write_text(text, encoding="utf-8")
    if "PyTorch" not in match:
        make_run(tmp_path, "iteration-0/a")
    with pytest.raises(ProjectError, match=match) as error:
        read_project(tmp_path)
    assert "\n" not in str(error.value)


def test_the_only_run_of_the_current_iteration_is_the_default(tmp_path):
    (tmp_path / "config.yaml").write_text(CONFIG, encoding="utf-8")
    old = make_run(tmp_path, "iteration-1/dotsJan1-trainset80shuffle1")
    (tmp_path / "dlc-models-pytorch/iteration-0/dotsJan1-trainset80shuffle2/train").mkdir(parents=True)  # not trained
    with pytest.raises(ProjectError, match="--run: iteration-1/dotsJan1-trainset80shuffle1$"):
        choose_run(read_project(tmp_path), None)
    assert choose_run(read_project(tmp_path), "iteration-1/dotsJan1-trainset80shuffle1") == old
    first = make_run(tmp_path, "iteration-0/dotsJan1-trainset80shuffle1")
    assert choose_run(read_project(tmp_path), None) == first
    second = make_run(tmp_path, "iteration-0/dotsJan1-trainset95shuffle1")
    with pytest.raises(ProjectError, match="--run"):
        choose_run(read_project(tmp_path), None)
    assert choose_run(read_project(tmp_path), "iteration-0/dotsJan1-trainset95shuffle1") == second


@pytest.mark.parametrize("encoding", ["utf-8", "cp1252"])
def test_each_encoding_of_dlc_is_read(tmp_path, monkeypatch, encoding):
    monkeypatch.setattr("locale.getencoding", lambda: "cp1252")
    make_run(tmp_path, "iteration-0/a")
    text = "Task: Mäuse\niteration: 0\nskeleton:\n- [Öhr, no]\n"  # DLC reads `no` as text, not as false.
    (tmp_path / "config.yaml").write_bytes(text.encode(encoding))
    project = read_project(tmp_path)
    assert (project.task, project.skeleton) == ("Mäuse", [["Öhr", "no"]])


def test_the_choices_of_a_project_are_printed_as_json(tmp_path):
    (tmp_path / "config.yaml").write_text("{Task: dots, iteration: 0, video_sets: {a: {crop: '0, 64, 0, 48'}}}", encoding="utf-8")
    make_run(tmp_path, "iteration-0/a")
    run = subprocess.run([sys.executable, str(ROOT / "converter/project.py"), str(tmp_path)], capture_output=True, text=True, check=True)
    assert json.loads(run.stdout) == {"task": "dots", "runs": ["iteration-0/a"], "run": "iteration-0/a", "video_sizes": [[64, 48]]}


def test_only_a_project_with_no_crop_gives_the_video_sizes():
    videos = {"a.mp4": {"crop": "0, 640, 0, 480"}, "b.mp4": {"crop": [0, 640, 0, 480]}, "c.mp4": None}
    assert video_sizes({"video_sets": videos}) == [(640, 480)]
    assert video_sizes({"video_sets": {**videos, "d.mp4": {"crop": "0, 800, 0, 600"}}}) == [(640, 480), (800, 600)]
    assert video_sizes({"video_sets": {**videos, "d.mp4": {"crop": "100, 500, 50, 400"}}}) == []
    assert video_sizes({"video_sets": videos, "cropping": True}) == []


@pytest.mark.parametrize("text", ["640", "640x", "0x480", "-1x5", "640x480x3"])
def test_a_wrong_size_is_refused(text):
    with pytest.raises(argparse.ArgumentTypeError, match="WIDTHxHEIGHT"):
        convert.parse_size(text)
