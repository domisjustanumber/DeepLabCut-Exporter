"""Read what the conversion needs from the folder of a DeepLabCut (DLC) project.

    uv run python project.py PROJECT

prints, as JSON, what a user can choose from: the training runs and the video sizes. It does not load DLC, so it is fast.
"""

import json
import locale
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from ruamel.yaml import YAML


class ProjectError(ValueError):
    """The conversion cannot use this project. The text tells the user why, and what to do."""


@dataclass(frozen=True)
class Project:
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
        text = " ".join(str(error).split())
        raise ProjectError(f"Cannot read {path}: {type(error).__name__}: {text}") from error


def read_yaml(path: Path) -> dict:
    """Read a file with the YAML rules of DLC. DLC writes it in the encoding of the computer, which Windows does not set to UTF-8."""
    data = path.read_bytes()
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode(locale.getencoding())
    return YAML(typ="safe", pure=True).load(text)


def read_project(folder: Path) -> Project:
    path = folder / "config.yaml"
    if not path.is_file():
        raise ProjectError(f"{folder} has no config.yaml. Give the folder of a DeepLabCut project")
    with reading(path):
        config = read_yaml(path)
        if config.get("multianimalproject"):
            raise ProjectError("Multi-animal projects are not supported")
        runs = find_runs(folder)
        current = [name for name in runs if name.startswith(f"iteration-{config['iteration']}/")]
        return Project(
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


def video_sizes(config: dict) -> list[tuple[int, int]]:
    """The sizes from `crop`, which is the full picture only when the project does not crop its videos."""
    crops = [(video or {}).get("crop") for video in (config.get("video_sets") or {}).values()]
    boxes = [tuple(map(int, crop.split(",") if isinstance(crop, str) else crop)) for crop in crops if crop]
    if config.get("cropping") or any(x1 or y1 for x1, _, y1, _ in boxes):
        return []
    return sorted({(x2, y2) for _, x2, _, y2 in boxes})


def choose_run(project: Project, name: str | None) -> Path:
    name = name or project.run
    if name not in project.runs:
        raise ProjectError(f"Give one training run with --run: {', '.join(project.runs)}")
    return project.runs[name]


def main() -> None:
    try:
        project = read_project(Path(sys.argv[1]).resolve())
    except ProjectError as error:
        sys.exit(f"error: {error}")
    print(json.dumps({"task": project.task, "runs": list(project.runs), "run": project.run, "video_sizes": project.video_sizes}))


if __name__ == "__main__":
    main()
