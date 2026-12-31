"""Let DLC train a small drawn project on the CPU, with no download, and import it with the test host of FreeMoCap.

The test host and the check of the batches run in the environment of the root folder, which has skellytracker, so install
that one too (`uv sync --frozen` in the root folder). `PLUGIN_FOLDER` names an installed plugin that the test host starts
in place of this folder: the CI unpacks the zip of a release for it.
"""

import copy
import json
import os
import shutil
import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import onnx
import pandas as pd
import pytest
import torch
import yaml
from deeplabcut_plugin import convert, describe
from deeplabcut_plugin.__main__ import choices
from deeplabcut_plugin.compare import largest_difference, make_test_input
from deeplabcut_plugin.project import ProjectError, bodyparts, read_project, video_sizes
from freemocap_plugin_kit.screens import flatten, screen_problems

PLUGIN = Path(__file__).parents[1]
ROOT = PLUGIN.parent
INSTALLED = os.environ.get("PLUGIN_FOLDER")
NAMES = ["nose", "tail base"]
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
    """A folder with only the three files that the conversion reads, and for the ResNet also the labelled pictures."""
    import deeplabcut
    from deeplabcut.core.engine import Engine
    from deeplabcut.pose_estimation_pytorch.models.model import PoseModel

    config = make_project(tmp_path_factory.mktemp(request.param))
    build = PoseModel.build

    def build_with_no_download(cfg, **kw):
        model = build(cfg, **{**kw, "pretrained_backbone": False})
        # DLC keeps the statistics of a pretrained HRNet. With random weights, its values then grow to more than fp16 can hold.
        model.backbone.freeze_bn_stats = False
        for layer in model.modules():
            if isinstance(layer, torch.nn.BatchNorm2d):
                layer.momentum = 1
        return model

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(PoseModel, "build", build_with_no_download)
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
    if request.param == "resnet_50":
        shutil.copytree(config.parent / "labeled-data", small / "labeled-data")
    else:  # the user gives the size, which needs rounding
        text = (small / "config.yaml").read_text(encoding="utf-8")
        (small / "config.yaml").write_text(text.replace("cropping: false", "cropping: true"), encoding="utf-8")
    return request.param, small


def launch(folder: Path, script: dict) -> tuple[int, str]:
    """Start the test host with `script`. It keeps the files of the plugin in `folder/work`."""
    folder.mkdir(exist_ok=True)
    (folder / "answers.json").write_text(json.dumps(script), encoding="utf-8")
    run = subprocess.run(
        ["uv", "run", "--frozen", "--project", ROOT, "python", "-m", "freemocap_plugin_kit.test_host"]
        + ([INSTALLED] if INSTALLED else [PLUGIN, "--python", sys.executable])
        + ["--answers", folder / "answers.json", "--keep", folder / "work"],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
    )  # fmt: skip
    return run.returncode, run.stdout + run.stderr


@pytest.fixture(scope="module")
def imported(trained):
    """Two imports of one project: the folder of each, and what the test host showed."""
    net_type, project = trained
    first = {"name": "Dots", "license": "MIT"} | ({} if net_type == "resnet_50" else {"width": 130, "height": 90})
    script = {"answers": [{"folder": str(project)}, first, {**first, "name": "Two dots"}], "taken_names": ["dots"]}
    folders = [project.parent / "import1", project.parent / "import2"]
    results = [launch(folder, script) for folder in folders]
    assert [code for code, _ in results] == [0, 0], results
    return net_type, [folder / "work" for folder in folders], results[0][1]


def test_an_import_passes_the_checks_of_skellytracker_and_shows_the_comparison(imported):
    net_type, _, shown = imported
    assert "('dots', 'taken')" in shown and "('two-dots', 'free')" in shown
    assert "checked by skellytracker" in shown and "imported: two-dots" in shown
    assert "gives the results of DeepLabCut" in shown
    assert "Another model has this name" in shown
    has_pictures = net_type == "resnet_50"
    assert ("check.png" in shown, "advice" in shown) == (has_pictures, not has_pictures)  # the advice is to show a picture


def test_two_imports_are_equal(imported):
    first, second = ({p.relative_to(work): p.read_bytes() for p in work.rglob("*") if p.is_file()} for work in imported[1])
    assert first == second


def test_the_files_describe_the_model(imported):
    net_type, (work, _), _ = imported
    # HRNet needs multiples of 32. The heatmaps have one cell more than the size divided by the stride.
    width, height, stride = {"resnet_50": (128, 96, 8), "hrnet_w18": (160, 96, 2)}[net_type]
    cells = [height // stride + 1, width // stride + 1]
    sidecar = yaml.safe_load((work / "deeplabcut/two-dots/two-dots.yaml").read_text(encoding="utf-8"))
    assert (sidecar["display_name"], sidecar["license"]["model"]) == ("Two dots", {"id": "MIT"})
    assert sidecar["keypoint"]["point_names"] == ["nose", "tail_base"]
    assert sidecar["keypoint"]["skeletons"] == [{"name": "project", "edges": [["nose", "tail_base"]]}]
    assert sidecar["keypoint"]["decode"] == {
        "method": "heatmap", "score_activation": "none", "cell_offset": 0.5,
        "refinement": "offsets", "offset_scale": 7.2801, "stride": stride,
    }  # fmt: skip
    [(size, entry)] = sidecar["sizes"].items()
    assert size == f"{height}x{width}"
    assert sorted(path.name for path in work.rglob("*.onnx")) == [f"two-dots-{size}_b3_{name}.onnx" for name in ("fp16", "fp32")]
    assert entry["onnx"]["output_shapes"] == [[3, 2, *cells], [3, 4, *cells]]
    assert list(entry["onnx"]["precision_artifacts"]) == ["fp32", "fp16"]
    schema = yaml.safe_load((work / "landmark_schemas/deeplabcut_two_dots.yaml").read_text(encoding="utf-8"))
    assert schema["groups"] == [{"name": "points", "points": ["nose", "tail_base"]}]
    pipeline = yaml.safe_load((work / "pipelines/two-dots.pipeline.yaml").read_text(encoding="utf-8"))
    assert pipeline["outputs"] == {"keypoints": "subject.keypoints"}
    assert pipeline["nodes"][0]["params"] == {"key": "two-dots@deeplabcut==1.0.0", "size": size}


def test_the_resnet_has_no_group_normalization(imported):
    """The CUDA EP runs a part of that operator on the CPU."""
    net_type, (work, _), _ = imported
    for path in work.rglob("*.onnx"):
        proto = onnx.load(path)
        assert proto.opset_import[0].version == {"resnet_50": 20, "hrnet_w18": 23}[net_type]
        assert "GroupNormalization" not in {node.op_type for node in proto.graph.node}


def test_an_fp16_file_calculates_in_float16_and_keeps_float32_inputs_and_outputs(imported):
    work = imported[1][0]
    fp32, fp16 = (onnx.load(next(work.rglob(f"*_b3_{name}.onnx"))) for name in ("fp32", "fp16"))
    assert {t.data_type for t in fp16.graph.initializer if t.data_type != onnx.TensorProto.INT64} == {onnx.TensorProto.FLOAT16}
    for value in (*fp16.graph.input, *fp16.graph.output):
        assert value.type.tensor_type.elem_type == onnx.TensorProto.FLOAT
    assert [v.name for v in fp16.graph.output] == [v.name for v in fp32.graph.output]
    assert not fp16.graph.value_info


def test_the_files_hold_no_notes_of_torch(imported):
    for path in imported[1][0].rglob("*.onnx"):
        proto = onnx.load(path)
        assert not any(node.metadata_props for node in proto.graph.node)
        for tensor in proto.graph.initializer:
            tensor.ClearField("raw_data")  # The bytes of the weights can spell ".py" by chance.
        assert b".py" not in proto.SerializeToString(), "the file holds a stack trace"


def test_the_batches_of_skellytracker_give_the_same_results(imported):
    command = ["uv", "run", "--frozen", "--project", ROOT, "python", PLUGIN / "tests/check_batches.py", imported[1][0]]
    subprocess.run(command, cwd=ROOT, check=True)


def convert_dots(project_folder, folder):
    project = read_project(project_folder)
    return convert.convert(project, project.runs[project.run], (128, 96), dict(zip(NAMES, "ab", strict=True)), folder, "dots")


def test_a_model_with_other_results_than_dlc_is_refused(trained, tmp_path, monkeypatch):
    monkeypatch.setattr(convert, "LIMITS", {"fp32": -1})
    with pytest.raises(ProjectError, match="other results than DeepLabCut"):
        convert_dots(trained[1], tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(("limit", "value"), [("LIMITS", {"fp32": 1e-3, "fp16": -1}), ("LARGEST_FP16_VALUE", 0)])
def test_only_the_fp16_file_is_left_out_when_only_it_is_bad(trained, tmp_path, monkeypatch, limit, value):
    monkeypatch.setattr(convert, limit, value)
    assert list(convert_dots(trained[1], tmp_path).files) == ["fp32"]
    assert [path.name for path in tmp_path.iterdir()] == ["dots-96x128_b3_fp32.onnx"]


def test_one_wrong_value_shows_in_the_difference():
    image = np.random.default_rng(0).standard_normal((3, 3, 4, 5), np.float32)
    value = onnx.helper.make_tensor_value_info("image", onnx.TensorProto.FLOAT, image.shape)
    double = onnx.helper.make_tensor_value_info("heatmap", onnx.TensorProto.FLOAT, image.shape)
    graph = onnx.helper.make_graph([onnx.helper.make_node("Add", ["image", "image"], ["heatmap"])], "double", [value], [double])
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 23)], ir_version=10).SerializeToString()
    expected = image * 2
    assert largest_difference(model, image, {"heatmap": expected})[0] == 0
    expected[1, 2, 3, 4] += 1
    assert largest_difference(model, image, {"heatmap": expected})[0] == pytest.approx(1 / np.abs(expected).max(), rel=1e-3)


def test_an_output_that_is_no_number_shows_in_the_difference():
    image = np.ones((3, 3, 4, 5), np.float32)
    values = [onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, image.shape) for name in ("image", "heatmap", "locref")]
    nodes = [onnx.helper.make_node("Identity", ["image"], ["heatmap"]), onnx.helper.make_node("Log", ["negative"], ["locref"])]
    nodes.insert(0, onnx.helper.make_node("Neg", ["image"], ["negative"]))
    graph = onnx.helper.make_graph(nodes, "nan", values[:1], values[1:])
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 23)], ir_version=10).SerializeToString()
    assert np.isnan(largest_difference(model, image, {"heatmap": image, "locref": image})[0])


def test_a_labelled_picture_of_each_size_becomes_the_test_input(tmp_path):
    assert make_test_input(tmp_path, 3, 64, 32)[1] is None
    folder = tmp_path / "labeled-data" / "Mäuse"
    folder.mkdir(parents=True)
    cv2.imencode(".png", np.full((40, 50, 3), (255, 0, 0), np.uint8))[1].tofile(folder / "a.png")  # blue; higher and less wide
    image, picture = make_test_input(tmp_path, 3, 64, 32)
    assert (image.shape, picture.shape, picture[0, 49].tolist(), picture[0, 50].tolist()) == ((3, 3, 32, 64), (32, 64, 3), [255, 0, 0], [0, 0, 0])
    assert image[0, 2, 0, 0] > 2 and image[0, 0, 0, 0] < -2  # blue is the last channel
    (folder / "._a.png").write_bytes(b"a note of macOS")
    assert make_test_input(tmp_path, 3, 64, 32)[1] is not None
    for data in (b"no picture", b""):
        (folder / "a.png").write_bytes(data)
        assert make_test_input(tmp_path, 3, 64, 32)[1] is None


def test_a_checkpoint_with_a_name_that_dlc_does_not_know_is_refused(tmp_path):
    (tmp_path / "snapshot-010 (1).pt").touch()
    with pytest.raises(ProjectError, match="Cannot read"):
        convert.load_model(tmp_path, {"method": "bu"})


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
        ("network hf-hub:a/b", "model.backbone.model_name", "hf-hub:a/b"),
        ("network local-dir:a", "model.backbone.model_name", "local-dir:a"),
        ("neck", "model.neck", {"type": "Transformer", "pretrained": "weights.pt"}),
        ("OtherPredictor", "model.heads.bodypart.predictor.type", "OtherPredictor"),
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


def test_a_prepared_project_runs_nothing_and_opens_no_connection(trained, tmp_path, monkeypatch):
    from deeplabcut.pose_estimation_pytorch.config import PoseConfig

    def refuse(*args):
        raise AssertionError("a connection")

    monkeypatch.setattr("socket.socket.connect", refuse)
    project = read_project(trained[1])
    run = project.runs[project.run]
    model_cfg = PoseConfig.from_any(run / "pytorch_config.yaml").to_dict()
    # DLC would build each of these. The settings that the network needs are the only ones that reach it.
    for path, value in (
        ("model.backbone.pretrained", True),
        ("model.backbone.repo_id", "a/b"),
        ("model.heads.bodypart.weight_init", {"type": "a", "path": "weights.pt"}),
        ("model.heads.bodypart.criterion", {"type": "a"}),
        ("model.heads.bodypart.target_generator", {"type": "a"}),
    ):
        set_field(model_cfg, path, value)
    convert.load_model(run, model_cfg)

    class Program:
        def __reduce__(self):
            return Path.touch, (tmp_path / "it-ran",)

    for content in ({"model": Program()}, {"model": {}}, {}, []):
        torch.save(content, tmp_path / "snapshot-010.pt")
        with pytest.raises(ProjectError, match="is damaged, or it does not belong"):
            convert.load_model(tmp_path, model_cfg)
    (tmp_path / "snapshot-010.pt").write_text("no checkpoint")
    with pytest.raises(ProjectError, match="is damaged, or it does not belong"):
        convert.load_model(tmp_path, model_cfg)
    assert not (tmp_path / "it-ran").exists()


def test_scores_with_no_limit_are_refused():
    predictor = SimpleNamespace(apply_sigmoid=True, clip_scores=False, location_refinement=False)
    assert convert.decode_block(predictor, 8)["score_activation"] == "sigmoid"
    predictor.apply_sigmoid = False
    with pytest.raises(ProjectError, match="no limit"):
        convert.decode_block(predictor, 8)


def test_a_folder_with_no_project_shows_the_reason_on_the_screen(tmp_path):
    code, shown = launch(tmp_path / "run", {"answers": [{"folder": str(tmp_path)}]})
    assert code == 1 and "{'folder': '" in shown and "has no config.yaml" in shown and "Value error" not in shown


def test_a_network_that_cannot_be_read_ends_the_import_with_one_sentence(tmp_path):
    (tmp_path / "config.yaml").write_text("{Task: dots, iteration: 0, video_sets: {a: {crop: '0, 64, 0, 48'}}}", encoding="utf-8")
    config = make_run(tmp_path, "iteration-0/a") / "pytorch_config.yaml"
    for number, (text, message) in enumerate((
        ("", "\nfailed: Cannot read "),
        ("{metadata: {bodyparts: [left ear, left_ear]}}", "\nfailed: More than one point has the name left_ear. Change"),
        ("{metadata: {bodyparts: [ear]}}", "\nfailed: Cannot read "),
    )):  # fmt: skip
        config.write_text(text, encoding="utf-8")
        code, shown = launch(tmp_path / str(number), {"answers": [{"folder": str(tmp_path)}, {"license": "unknown"}]})
        assert code == 1 and message in shown


def test_the_description_names_the_formats_that_the_plugin_writes():
    table = tomllib.loads((PLUGIN / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["freemocap"]["plugin"]
    assert table["writes"] == {"sidecar": describe.SIDECAR_FORMAT, "pipeline": describe.PIPELINE_FORMAT}
    assert (table["name"], table["module"]) == (describe.PLUGIN, "deeplabcut_plugin")


@pytest.mark.parametrize(
    ("runs", "sizes", "fields"),
    [
        (["a"], [(640, 480)], ["license", "name"]),
        (["a", "b"], [(640, 480)], ["run", "license", "name"]),
        (["a"], [], ["width", "height", "license", "name"]),
        (["a"], [(640, 480), (800, 600)], ["width", "height", "license", "name"]),
    ],
)
def test_the_second_screen_asks_only_what_the_project_does_not_tell(runs, sizes, fields):
    project = SimpleNamespace(task="dots" * 20, runs=dict.fromkeys(runs), run=runs[0] if len(runs) == 1 else None, video_sizes=sizes)
    screen = flatten(choices(project).model_json_schema())
    assert screen_problems(screen) == []
    assert list(screen["properties"]) == fields
    assert screen["properties"]["name"]["default"] == "dots" * 10
    if "width" in fields:
        assert screen["properties"]["width"].get("default") == (640 if sizes else None)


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
        ("{Task: a}", "Cannot read .*config.yaml.*KeyError: 'iteration'"),
        ("{Task: [}", "Cannot read .*config.yaml"),
        ("", "Cannot read .*config.yaml"),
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
    project = read_project(tmp_path)
    assert (project.run, project.runs) == (None, {"iteration-1/dotsJan1-trainset80shuffle1": old})
    make_run(tmp_path, "iteration-0/dotsJan1-trainset80shuffle1")
    assert read_project(tmp_path).run == "iteration-0/dotsJan1-trainset80shuffle1"
    make_run(tmp_path, "iteration-0/dotsJan1-trainset95shuffle1")
    project = read_project(tmp_path)
    assert (project.run, len(project.runs)) == (None, 3)


@pytest.mark.parametrize("encoding", ["utf-8", "cp1252"])
def test_each_encoding_of_dlc_is_read(tmp_path, monkeypatch, encoding):
    monkeypatch.setattr("locale.getencoding", lambda: "cp1252")
    make_run(tmp_path, "iteration-0/a")
    text = "Task: Mäuse\niteration: 0\nskeleton:\n- [Öhr, no]\n"  # DLC reads `no` as text, not as false.
    (tmp_path / "config.yaml").write_bytes(text.encode(encoding))
    project = read_project(tmp_path)
    assert (project.task, project.skeleton) == ("Mäuse", [["Öhr", "no"]])


def test_the_letters_of_another_computer_are_not_guessed(tmp_path, monkeypatch):
    monkeypatch.setattr("locale.getencoding", lambda: "utf-8")
    (tmp_path / "config.yaml").write_bytes("Task: Mäuse".encode("cp1252"))
    with pytest.raises(ProjectError, match="save it as UTF-8"):
        read_project(tmp_path)


def test_the_points_come_from_the_training_run(tmp_path):
    run = make_run(tmp_path, "iteration-0/a")
    (run / "pytorch_config.yaml").write_text("{metadata: {bodyparts: [left ear, 3]}}", encoding="utf-8")
    assert bodyparts(run) == ["left ear", "3"]


def test_only_a_project_with_no_crop_gives_the_video_sizes():
    videos = {"a.mp4": {"crop": "0, 640, 0, 480"}, "b.mp4": {"crop": [0, 640, 0, 480]}, "c.mp4": None}
    assert video_sizes({"video_sets": videos}) == [(640, 480)]
    assert video_sizes({"video_sets": {**videos, "d.mp4": {"crop": "0, 800, 0, 600"}}}) == [(640, 480), (800, 600)]
    assert video_sizes({"video_sets": {**videos, "d.mp4": {"crop": "100, 500, 50, 400"}}}) == []
    assert video_sizes({"video_sets": videos, "cropping": True}) == []
    assert video_sizes({"video_sets": {"a.mp4": {"crop": "0, 0, 0, 0"}}}) == []


def test_the_zip_has_the_plugin_and_no_tests(tmp_path):
    subprocess.run([sys.executable, "-m", "freemocap_plugin_kit.pack", PLUGIN, tmp_path], check=True)
    with zipfile.ZipFile(next(tmp_path.glob("*.zip"))) as archive:
        names = set(archive.namelist())
    assert {"pyproject.toml", "uv.lock", "LICENSE", "deeplabcut_plugin/__main__.py"} <= names
    assert not any(name.startswith("tests") or "__pycache__" in name for name in names)
