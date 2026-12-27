"""Train a single-animal DeepLabCut (DLC) project. `export.py` then exports it.

    uv run python train.py PROJECT/config.yaml --net-type resnet_50 --shuffle 1
"""

import argparse
import os
from pathlib import Path

os.environ.setdefault("DLClight", "True")
os.environ.setdefault("MPLBACKEND", "Agg")

SUPPORTED_NETS = ("resnet_", "hrnet_")
SPLIT_SEED = 42


def train(
    config: Path, net_type: str, shuffle: int, device: str | None, epochs: int | None, batch_size: int | None
) -> None:
    import deeplabcut
    import numpy as np
    from deeplabcut.core.engine import Engine
    from deeplabcut.utils.auxiliaryfunctions import read_config

    # Refuse before DLC writes a training set: a refused network must not use up the shuffle number.
    project = read_config(config)
    if project["multianimalproject"]:
        raise ValueError("Multi-animal projects are not supported")
    if not net_type.startswith(SUPPORTED_NETS):
        raise ValueError(f"{net_type} is not supported. Use a ResNet or an HRNet, for example resnet_50 or hrnet_w32")
    # DLC replaces an existing shuffle without a question: the split of its images and its checkpoints.
    # The TensorFlow models of an older project (dlc-models) share the numbers and the splits.
    used = (
        f"dlc-models*/iteration-{project['iteration']}/*shuffle{shuffle}",
        f"training-datasets/iteration-{project['iteration']}/*/Documentation_data-*shuffle{shuffle}.pickle",
    )
    if any(any(config.parent.glob(pattern)) for pattern in used):
        raise FileExistsError(f"Shuffle {shuffle} of this project exists. Use a new --shuffle number")

    # DLC splits the images with the global generator. Each network must get the same split.
    np.random.seed(SPLIT_SEED)
    deeplabcut.create_training_dataset(
        config, Shuffles=[shuffle], net_type=net_type, engine=Engine.PYTORCH, userfeedback=False
    )
    deeplabcut.train_network(
        config, shuffle=shuffle, engine=Engine.PYTORCH, device=device, epochs=epochs, batch_size=batch_size
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path, help="config.yaml of the DLC project")
    parser.add_argument("--net-type", required=True, help="for example resnet_50 or hrnet_w32")
    parser.add_argument("--shuffle", type=int, default=1, help="the number of the new training set")
    parser.add_argument("--device", help="for example cuda:0 or cpu. DLC selects it by default")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    args = parser.parse_args()
    train(args.config.resolve(), args.net_type, args.shuffle, args.device, args.epochs, args.batch_size)


if __name__ == "__main__":
    main()
