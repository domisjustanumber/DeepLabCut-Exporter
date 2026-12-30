"""Run each ONNX file of a folder, and compare it with the batches 1, 2 and 6 that skellytracker makes from it.

It needs skellytracker, so run it in the environment of the root folder: `uv run python plugin/tests/check_batches.py FOLDER`.
"""

import sys
from pathlib import Path

import numpy as np
from skellytracker.core.detectors.generic.batch_conversion import model_batch_convert
from skellytracker.core.eps import build_session

SOURCE = 3
LIMITS = {"fp32": 1e-3, "fp16": 5e-2}


def outputs_of(session, image: np.ndarray, batch: int) -> list[np.ndarray]:
    names = [output.name for output in session.get_outputs()]
    parts = [session.run(names, {"image": image[start : start + batch]}) for start in range(0, len(image), batch)]
    return [np.concatenate(values) for values in zip(*parts, strict=True)]


def main() -> None:
    files = sorted(Path(sys.argv[1]).rglob("*.onnx"))
    assert files, "no ONNX file"
    for file in files:
        session, _ = build_session(file.read_bytes(), execution_provider="cpu")
        _, *shape = session.get_inputs()[0].shape
        image = np.random.default_rng(1).standard_normal((6, *shape), np.float32)
        expected = outputs_of(session, image, SOURCE)
        limit = LIMITS[file.stem.rsplit("_", 1)[1]]
        for batch in (1, 2, 6):
            converted, _ = build_session(model_batch_convert(file, source_batch=SOURCE, target_batch=batch), execution_provider="cpu")
            found = outputs_of(converted, image, batch)
            difference = max(float(np.abs(a - b).max() / np.abs(b).max()) for a, b in zip(found, expected, strict=True))
            assert difference <= limit, f"{file.name} at batch {batch} differs by {difference:.2g}"
            print(f"{file.name} at batch {batch}: {difference:.1e}")


if __name__ == "__main__":
    main()
