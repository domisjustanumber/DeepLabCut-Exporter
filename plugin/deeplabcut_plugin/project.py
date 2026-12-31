"""Read what the conversion needs from the folder of a DeepLabCut (DLC) project. It does not load DLC, so it is fast."""

import locale
import textwrap
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from ruamel.yaml import YAML

MIN_SIDE, MAX_SIDE = 32, 8192
"""The limits of the width and the height of a picture, in pixels."""


class ProjectError(ValueError):
    """The conversion cannot use this project. The text tells the user why, and what to do."""


@dataclass(frozen=True)
class Project:
    folder: Path
    task: str
    runs: dict[str, Path]  # Each training run with a checkpoint: its name and its `train` folder.
    run: str | None  # The only run of the current iteration.
    skeleton: list[list[str]]
    video_sizes: list[tuple[int, int]]  # Each different width and height. A cropped project gives none.


@contextmanager
def reading(path: Path) -> Iterator[None]:
    """Give the user one line for each way in which a file of the project can be wrong."""
    try:
        yield
    except ProjectError:
        raise
    except Exception as error:
        text = textwrap.shorten(str(error), 200)
        raise ProjectError(
            f"Cannot read {path}. The file is damaged, or it is from a version of DeepLabCut that this plugin does not know. "
            f"The plugin knows DeepLabCut 3.0. ({type(error).__name__}: {text})"
        ) from error


def read_yaml(path: Path) -> dict:
    """Read a file with the YAML rules of DLC. DLC writes it in the encoding of the computer, which Windows does not set to UTF-8."""
    data = path.read_bytes()
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            text = data.decode(locale.getencoding())
        except UnicodeDecodeError as error:
            raise ProjectError(f"{path} has letters of another computer. Open it in a text editor and save it as UTF-8") from error
    return YAML(typ="safe", pure=True).load(text)


def read_project(folder: Path) -> Project:
    path = folder / "config.yaml"
    if not path.is_file():
        raise ProjectError(f"{folder} has no config.yaml. Choose the folder of a DeepLabCut project")
    with reading(path):
        config = read_yaml(path)
        if config.get("multianimalproject"):
            raise ProjectError("Multi-animal projects are not supported")
        runs = find_runs(folder)
        current = [name for name in runs if name.startswith(f"iteration-{config['iteration']}/")]
        return Project(
            folder=folder,
            task=str(config["Task"]),
            runs=runs,
            run=current[0] if len(current) == 1 else None,
            skeleton=[[str(name) for name in pair] for pair in config.get("skeleton") or []],
            video_sizes=video_sizes(config),
        )


def find_runs(folder: Path) -> dict[str, Path]:
    models = folder / "dlc-models-pytorch"
    if not models.is_dir():
        raise ProjectError(f"{folder} has no PyTorch model. Train the project with the PyTorch engine of DeepLabCut 3")
    runs = {
        f"{run.parents[1].name}/{run.parent.name}": run
        for run in sorted(models.glob("iteration-*/*/train"))
        if (run / "pytorch_config.yaml").is_file() and any(run.glob("snapshot*.pt"))
    }
    if not runs:
        raise ProjectError(f"{models} has no trained model. Train the project first")
    return runs


def bodyparts(run: Path) -> list[str]:
    """The names of the points of a training run, in the order of its outputs. The names in `config.yaml` can be newer."""
    path = run / "pytorch_config.yaml"
    with reading(path):
        return [str(part) for part in read_yaml(path)["metadata"]["bodyparts"]]


def video_sizes(config: dict) -> list[tuple[int, int]]:
    """The sizes from `crop`, which is the full picture only when the project does not crop its videos."""
    crops = [(video or {}).get("crop") for video in (config.get("video_sets") or {}).values()]
    boxes = [tuple(map(int, crop.split(",") if isinstance(crop, str) else crop)) for crop in crops if crop]
    sizes = sorted({(x2, y2) for _, x2, _, y2 in boxes})
    cropped = config.get("cropping") or any(x1 or y1 for x1, _, y1, _ in boxes)
    return [] if cropped or not all(MIN_SIDE <= side <= MAX_SIDE for size in sizes for side in size) else sizes
