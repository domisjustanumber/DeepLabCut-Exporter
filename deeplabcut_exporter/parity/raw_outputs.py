"""Compare the raw outputs of exported ONNX files with those of DLC. Run it in the exporter environment.

    uv run python -m deeplabcut_exporter.parity.raw_outputs EXPORT_FOLDER

EXPORT_FOLDER is the output of `training/export.py`. The CPU EP of skellytracker runs each file.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from skellytracker.core.eps import build_session

# The largest difference of one raw value, as a share of the largest value of its output. The fp16 limit finds a broken
# conversion only: the CPU EP calculates parts of an fp16 file in float32. The check on a GPU gives the verdict.
LIMITS = {"fp32": 1e-3, "fp16": 5e-2}


def compare(folder: Path) -> dict[str, dict[str, float]]:
    """The largest difference of each output of each file. Raise ValueError above the limit."""
    record = json.loads((folder / "export.json").read_text(encoding="utf-8"))
    reference = np.load(folder / "raw_reference.npz")
    differences = {}
    for name, facts in record["files"].items():
        data = (folder / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != facts["sha256"]:
            raise ValueError(f"{name} is not the file of export.json")
        names = list(record["outputs"])
        session, _ = build_session(data, execution_provider="cpu")
        outputs = session.run(names, {"image": reference["image"][: facts["batch"]]})
        differences[name] = {}
        for output_name, value in zip(names, outputs, strict=True):
            expected = reference[output_name][: facts["batch"]]
            if value.shape != expected.shape:
                raise ValueError(f"{name}: {output_name} has the shape {value.shape}, not {expected.shape}")
            difference = float(np.abs(value - expected).max() / np.abs(expected).max())
            if not difference <= LIMITS[facts["precision"]]:
                raise ValueError(f"{name}: {output_name} differs by {difference:.2g} of its largest value")
            differences[name][output_name] = difference
    return differences


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    for name, values in compare(parser.parse_args().folder).items():
        print(name, ", ".join(f"{output} {value:.1e}" for output, value in values.items()))


if __name__ == "__main__":
    main()
