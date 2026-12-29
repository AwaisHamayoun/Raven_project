"""The training augmentation must be active, pixel-only, and survive the close_mosaic rebuild."""
import cv2
import numpy as np
from ultralytics.cfg import get_cfg

from raven.train import DegradeDataset, RandomDegrade


def test_transform_present_before_and_after_close_mosaic(tmp_path):
    (tmp_path / "images").mkdir()
    (tmp_path / "labels").mkdir()
    cv2.imwrite(str(tmp_path / "images" / "a.png"), np.full((64, 64, 3), 128, np.uint8))
    (tmp_path / "labels" / "a.txt").write_text("0 0.5 0.5 0.5 0.5\n")

    class Dataset(DegradeDataset):
        degrade_p = 1.0

    hyp = get_cfg()
    ds = Dataset(img_path=str(tmp_path / "images"), imgsz=64, augment=True, hyp=hyp,
                 data={"names": {0: "x"}, "channels": 3}, task="detect", batch_size=1)

    def count():
        return sum(isinstance(t, RandomDegrade) for t in ds.transforms.transforms)

    assert count() == 1
    ds.close_mosaic(hyp)
    assert count() == 1
    assert ds[0]["img"].shape == (3, 64, 64)
