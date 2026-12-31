"""The comparison of a converted model with DeepLabCut (DLC), on a picture of the project when it has one."""

from pathlib import Path

import cv2
import numpy as np
import onnxruntime

MEAN, STD = np.float32([0.485, 0.456, 0.406]), np.float32([0.229, 0.224, 0.225])
MIN_SCORE = 0.4
"""The default of the DeepLabCut tracker of upstream skellytracker. The picture leaves out a weaker point."""


def make_test_input(project: Path, batch: int, width: int, height: int) -> tuple[np.ndarray, np.ndarray | None]:
    """A normalized input, and the picture that is its first entry. Without a labelled picture, all of it is random."""
    image = np.random.default_rng(0).standard_normal((batch, 3, height, width), np.float32)
    file = next(iter(sorted(project.glob("labeled-data/*/[!.]*.png"))), None)
    # macOS writes files such as `._img.png` that are no pictures. `imread` cannot open each path of Windows. `imdecode` gives None for bytes that are no picture, and refuses zero bytes.
    data = np.empty(0, np.uint8) if file is None else np.fromfile(file, np.uint8)
    found = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if found is None:
        return image, None
    found = found[:height, :width]
    picture = np.zeros((height, width, 3), np.uint8)
    picture[: found.shape[0], : found.shape[1]] = found
    image[0] = ((picture[..., ::-1] / np.float32(255) - MEAN) / STD).transpose(2, 0, 1)
    return image, picture


def largest_difference(
    model: bytes, test_input: np.ndarray, expected: dict[str, np.ndarray]
) -> tuple[float, dict[str, np.ndarray]]:
    """The largest difference of one value, as a share of the largest value of its output, and the outputs of the model."""
    session = onnxruntime.InferenceSession(model, providers=["CPUExecutionProvider"])
    outputs = dict(zip(expected, session.run(list(expected), {"image": test_input}), strict=True))
    shares = [np.abs(outputs[name] - value).max() / np.abs(value).max() for name, value in expected.items()]
    return float(np.max(shares)), outputs  # the `max` of Python can lose a NaN


def draw_points(picture: np.ndarray, points: dict[str, np.ndarray]) -> bytes:
    """A PNG of the picture with each point that the model finds: x, y and score."""
    drawn = picture.copy()
    for name, (x, y, score) in points.items():
        if score >= MIN_SCORE:
            place = (round(float(x)), round(float(y)))
            cv2.circle(drawn, place, 4, (0, 255, 255), 2)
            cv2.putText(drawn, name, (place[0] + 7, place[1] - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
    return cv2.imencode(".png", drawn)[1].tobytes()
