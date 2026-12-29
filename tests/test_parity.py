"""All backends must agree on trained weights. Skipped until `raven train` and `raven export` have run."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from raven.data import list_images
from raven.detector import Detector
from raven.metrics import iou

W = Path(__file__).resolve().parents[1] / "weights"
IMAGES = Path(__file__).resolve().parents[1] / "datasets/african-wildlife/images/test"
needs_models = pytest.mark.skipif(
    not (W / "robust.onnx").exists() or not IMAGES.is_dir(), reason="trained models or data not present")


@needs_models
@pytest.mark.parametrize("backend,model", [("opencv", "robust.onnx"), ("pytorch", "robust.pt"),
                                           ("openvino", "robust_fp32_openvino_model")])
def test_backend_matches_onnxruntime(backend, model):
    if not (W / model).exists():
        pytest.skip(f"{model} not present, run `raven export`")
    reference = Detector(W / "robust.onnx", "onnxruntime")
    other = Detector(W / model, backend)
    for path in list_images(IMAGES)[:5]:
        img = cv2.imread(str(path))
        blob = reference.preprocess(img)[0]
        np.testing.assert_allclose(other.forward(blob), reference.forward(blob), atol=0.5)
        confident = [d for d in reference(img) if d[1] > 0.4]
        found = other(img)
        for cls, _, box in confident:
            assert any(c == cls and iou(box, b) > 0.95 for c, _, b in found)
