"""Train a DeepLabCut (DLC) project, and write the folder that the exporter reads.

    train.py train PROJECT/config.yaml --net-type resnet_50 --shuffle 1
    train.py handover PROJECT/config.yaml OUTPUT --license license.yaml --shuffle 1

`handover` also takes a project that another tool trained, for example the GUI of DLC.
"""

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

os.environ.setdefault("DLClight", "True")
os.environ.setdefault("MPLBACKEND", "Agg")

SUPPORTED_BACKBONES = ("ResNet", "HRNet")
SPLIT_SEED = 42


def check_supported(project_cfg, model_cfg) -> None:
    """Refuse a model that the exporter cannot describe (ADR-WYN4)."""
    from deeplabcut.pose_estimation_pytorch.task import Task

    if project_cfg["multianimalproject"]:
        raise ValueError("Multi-animal projects are not supported")
    backbone = model_cfg["model"]["backbone"]["type"]
    heads = {name: head["type"] for name, head in model_cfg["model"]["heads"].items()}
    method = Task(model_cfg["method"])
    if (
        method != Task.BOTTOM_UP
        or backbone not in SUPPORTED_BACKBONES
        or heads != {"bodypart": "HeatmapHead"}
    ):
        raise ValueError(
            f"Not supported: method {method.name}, backbone {backbone}, heads {heads}. "
            "Use a single-animal ResNet or HRNet with the heatmap head"
        )


def read_license(path: Path) -> dict:
    """Read the `license` block of the sidecar. The exporter checks each field again."""
    import yaml

    block = yaml.safe_load(path.read_text(encoding="utf-8"))
    block = block.get("license") if isinstance(block, dict) else None
    model = block.get("model") if isinstance(block, dict) else None
    if not isinstance(model, dict) or model.get("id") in (None, "", "unknown"):
        raise ValueError(f"{path}: license.model.id must name the license of the model")
    if not block.get("training_data"):
        raise ValueError(f"{path}: license.training_data must list each dataset")
    return block


def train(
    config: Path, net_type: str, shuffle: int, device: str | None, epochs: int | None, batch_size: int | None
) -> None:
    import deeplabcut
    import numpy as np
    from deeplabcut.core.engine import Engine
    from deeplabcut.pose_estimation_pytorch.data.dlcloader import DLCLoader
    from deeplabcut.utils.auxiliaryfunctions import read_config

    # DLC replaces an existing shuffle without a question, and its trained checkpoints with it.
    iteration = read_config(config)["iteration"]
    if any(config.parent.glob(f"dlc-models-pytorch/iteration-{iteration}/*shuffle{shuffle}")):
        raise FileExistsError(f"Shuffle {shuffle} of this project exists. Use a new --shuffle number")
    # DLC splits the images with the global generator. Each network must get the same split.
    np.random.seed(SPLIT_SEED)
    deeplabcut.create_training_dataset(
        config, Shuffles=[shuffle], net_type=net_type, engine=Engine.PYTORCH, userfeedback=False
    )
    loader = DLCLoader(config, shuffle=shuffle)
    check_supported(loader.project_cfg, loader.model_cfg)
    deeplabcut.train_network(
        config, shuffle=shuffle, engine=Engine.PYTORCH, device=device, epochs=epochs, batch_size=batch_size
    )


def write_handover(config: Path, output: Path, license_file: Path, shuffle: int) -> dict:
    import deeplabcut
    from deeplabcut.pose_estimation_pytorch.apis.utils import get_model_snapshots
    from deeplabcut.pose_estimation_pytorch.data.dlcloader import DLCLoader
    from deeplabcut.pose_estimation_pytorch.task import Task

    license_block = read_license(license_file)
    loader = DLCLoader(config, shuffle=shuffle)
    check_supported(loader.project_cfg, loader.model_cfg)
    keypoints = list(loader.model_cfg["metadata"]["bodyparts"])
    skeleton = [list(pair) for pair in loader.project_cfg["skeleton"] or []]
    unknown = {name for pair in skeleton for name in pair} - set(keypoints)
    if unknown:
        raise ValueError(f"The skeleton of config.yaml names unknown body parts: {sorted(unknown)}")
    # The last snapshot of DLC is the best one, when the training found a best one.
    snapshot = get_model_snapshots(-1, loader.model_folder, Task(loader.model_cfg["method"]))[0]

    loader.load_data("train")  # DLC finds the image sizes only when it reads the labels.
    sizes_hw = loader.image_resolutions()

    output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(snapshot.path, output / "checkpoint.pt")
    shutil.copyfile(loader.model_config_path, output / "pytorch_config.yaml")
    handover = {
        "deeplabcut_version": deeplabcut.__version__,
        "net_type": loader.model_cfg["net_type"],
        "checkpoint_name": snapshot.path.name,
        "checkpoint_sha256": hashlib.sha256((output / "checkpoint.pt").read_bytes()).hexdigest(),
        "keypoints": keypoints,
        "skeleton": skeleton,
        "training_image_sizes_wh": sorted([int(w), int(h)] for h, w in sizes_hw),
        "license": license_block,
    }
    (output / "handover.json").write_text(json.dumps(handover, indent=2) + "\n", encoding="utf-8")
    return handover


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="make a training set of the labels, and train on it")
    handover = commands.add_parser("handover", help="write the folder that the exporter reads")
    for command in (training, handover):
        command.add_argument("config", type=Path, help="config.yaml of the DLC project")
        command.add_argument("--shuffle", type=int, default=1, help="the number of the training set")
    training.add_argument("--net-type", required=True, help="for example resnet_50 or hrnet_w32")
    training.add_argument("--device", help="for example cuda:0 or cpu. DLC selects it by default")
    training.add_argument("--epochs", type=int)
    training.add_argument("--batch-size", type=int)
    handover.add_argument("output", type=Path, help="a new folder")
    handover.add_argument(
        "--license",
        type=Path,
        required=True,
        help="YAML file with the `license` block of the sidecar. List ImageNet with `use: pretraining` "
        "when the training started from the ImageNet weights of DLC (its default)",
    )
    args = parser.parse_args()
    config = args.config.resolve()
    if args.command == "train":
        train(config, args.net_type, args.shuffle, args.device, args.epochs, args.batch_size)
    else:
        write_handover(config, args.output.resolve(), args.license, args.shuffle)
        print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
