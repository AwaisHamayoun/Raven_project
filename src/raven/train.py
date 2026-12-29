"""Fine-tune a detector, optionally with degradation augmentation."""
import os
import shutil
from pathlib import Path

import numpy as np
from ultralytics import YOLO
from ultralytics.data.dataset import YOLODataset
from ultralytics.models.yolo.detect import DetectionTrainer

from raven.degrade import random_degrade


class RandomDegrade:
    """Pixel-only transform, so boxes stay valid."""

    def __init__(self, p):
        self.p = p
        self.rng = None
        self.pid = None

    def __call__(self, labels):
        if self.pid != os.getpid():  # one independent stream per dataloader worker
            self.pid = os.getpid()
            self.rng = np.random.default_rng(np.random.randint(2**31))
        if self.rng.random() < self.p:
            labels["img"] = random_degrade(np.ascontiguousarray(labels["img"]), self.rng)
        return labels


class DegradeDataset(YOLODataset):
    """Adds RandomDegrade just before formatting. Also survives the close_mosaic rebuild."""

    degrade_p = 0.0

    def build_transforms(self, hyp=None):
        transforms = super().build_transforms(hyp)
        if self.augment and self.degrade_p > 0:
            transforms.insert(len(transforms.transforms) - 1, RandomDegrade(self.degrade_p))
        return transforms


def make_trainer(degrade_p):
    class Trainer(DetectionTrainer):
        def build_dataset(self, img_path, mode="train", batch=None):
            dataset = super().build_dataset(img_path, mode, batch)
            if mode == "train" and degrade_p > 0:
                dataset.__class__ = DegradeDataset
                dataset.degrade_p = degrade_p
                dataset.transforms = dataset.build_transforms(self.args)
            return dataset

    return Trainer


def train(cfg, arm, device="cpu", out="runs", epochs=None):
    """arm: 'baseline' (standard augmentation) or 'robust' (plus degradations)."""
    if arm not in ("baseline", "robust"):
        raise ValueError("arm must be 'baseline' or 'robust'")
    model = YOLO(cfg["weights"])
    model.train(
        trainer=make_trainer(cfg["degrade_p"] if arm == "robust" else 0.0),
        data=cfg["data"], imgsz=cfg["imgsz"], batch=cfg["batch"],
        epochs=epochs or cfg["epochs"], seed=cfg["seed"], deterministic=True,
        device=device, workers=2, project=str(Path(out).resolve()), name=arm, exist_ok=True,
        plots=True, patience=100,
    )
    Path("weights").mkdir(exist_ok=True)
    best = Path(model.trainer.save_dir) / "weights" / "best.pt"
    target = Path("weights") / f"{arm}.pt"
    shutil.copy(best, target)
    return target
