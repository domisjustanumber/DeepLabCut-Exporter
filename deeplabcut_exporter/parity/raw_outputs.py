"""Compare the raw outputs of exported ONNX files with those of DLC. Run it in the exporter environment.

    uv run python -m deeplabcut_exporter.parity.raw_outputs EXPORT_FOLDER

EXPORT_FOLDER is the output of `converter/convert.py`. The CPU EP of skellytracker runs each file, and each batch that
skellytracker makes from a batch 3 file.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from skellytracker.core.detectors.generic.batch_conversion import model_batch_convert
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
        models = {(name, facts["batch"]): data}
        if facts["batch"] == 3:
            for batch in (1, 2, 6):
                converted = model_batch_convert(folder / name, source_batch=3, target_batch=batch)
                models[f"{name} converted to batch {batch}", batch] = converted
        for (label, batch), model in models.items():
            differences[label] = differences_of(label, model, batch, reference, record["outputs"], facts["precision"])
    return differences


def differences_of(label: str, model: bytes, batch: int, reference, names, precision: str) -> dict[str, float]:
    session, _ = build_session(model, execution_provider="cpu")
    differences = {}
    for name, value in zip(names, session.run(list(names), {"image": reference["image"][:batch]}), strict=True):
        expected = reference[name][:batch]
        if value.shape != expected.shape:
            raise ValueError(f"{label}: {name} has the shape {value.shape}, not {expected.shape}")
        differences[name] = float(np.abs(value - expected).max() / np.abs(expected).max())
        if not differences[name] <= LIMITS[precision]:
            raise ValueError(f"{label}: {name} differs by {differences[name]:.2g} of its largest value")
    return differences


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    for name, values in compare(parser.parse_args().folder).items():
        print(name, ", ".join(f"{output} {value:.1e}" for output, value in values.items()))


if __name__ == "__main__":
    main()
