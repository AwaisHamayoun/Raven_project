import numpy as np
import pytest

from raven.degrade import CONDITIONS, random_degrade
from raven.detector import decode, letterbox
from raven.metrics import bootstrap_diff, image_f1, iou, load_labels
from raven.quality import enhance_low_light, image_condition

IMG = np.random.default_rng(0).integers(0, 256, (90, 160, 3), dtype=np.uint8)


@pytest.mark.parametrize("name", list(CONDITIONS))
def test_conditions_keep_shape_and_type(name):
    out = CONDITIONS[name][1](IMG)
    assert out.shape == IMG.shape and out.dtype == np.uint8


def test_random_degrade_is_seeded():
    a = random_degrade(IMG, np.random.default_rng(3))
    b = random_degrade(IMG, np.random.default_rng(3))
    assert np.array_equal(a, b)


def test_enhance_brightens_dark_and_leaves_bright_alone():
    dark = CONDITIONS["lowlight_g3"][1](IMG // 2)
    assert image_condition(enhance_low_light(dark))["brightness"] > image_condition(dark)["brightness"]
    bright = np.full_like(IMG, 200)
    assert enhance_low_light(bright) is bright


def test_letterbox_and_decode_round_trip():
    boxed, scale, pad = letterbox(IMG, 320)
    assert boxed.shape == (320, 320, 3) and scale == 2 and pad == (0, 70)
    out = np.zeros((1, 8, 3), np.float32)
    out[0, :4, 0] = out[0, :4, 1] = [100, 150, 40, 60]  # two overlapping anchors
    out[0, 5, 0], out[0, 5, 1] = 0.9, 0.8
    result = decode(out, scale, pad, IMG.shape)
    assert len(result) == 1
    cls, score, box = result[0]
    assert cls == 1 and score == pytest.approx(0.9)
    assert box == pytest.approx([40, 25, 60, 55])


def test_decode_empty():
    assert decode(np.zeros((1, 8, 5), np.float32), 1, (0, 0), IMG.shape) == []


def test_iou_and_f1():
    a, b = [0, 0, 10, 10], [20, 20, 30, 30]
    assert iou(a, a) == 1 and iou(a, b) == 0
    assert image_f1([(0, a)], [(0, 0.9, a)]) == 1
    assert image_f1([(0, a)], [(1, 0.9, a)]) == 0
    assert image_f1([(0, a)], [(0, 0.9, a), (0, 0.8, a)]) == pytest.approx(2 / 3)
    assert image_f1([], []) == 1


def test_load_labels(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("2 0.5 0.5 0.5 0.5\n")
    assert load_labels(f, 100, 200) == [(2, [25, 50, 75, 150])]


def test_bootstrap_detects_constant_gain():
    mean, lo, hi = bootstrap_diff([0.1, 0.2, 0.3], [0.2, 0.3, 0.4])
    assert mean == pytest.approx(0.1) and lo == pytest.approx(0.1) and hi == pytest.approx(0.1)
