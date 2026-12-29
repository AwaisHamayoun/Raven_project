"""Dataset download and construction of degraded copies of a split."""
import shutil
import urllib.request
import zipfile
from pathlib import Path

import cv2
import yaml

URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/african-wildlife.zip"
NAMES = {0: "buffalo", 1: "elephant", 2: "rhino", 3: "zebra"}
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def list_images(folder):
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMG_EXTS)


def write_yaml(root, train="images/train", val="images/val", test="images/test", names=NAMES):
    cfg = Path(root) / "data.yaml"
    cfg.write_text(yaml.safe_dump({"path": str(Path(root).resolve()), "train": train,
                                   "val": val, "test": test, "names": names}))
    return cfg


def download(dest="datasets/african-wildlife"):
    """Fetch African Wildlife (CC BY 4.0, about 100 MB) unless it is already there."""
    dest = Path(dest)
    if not (dest / "images" / "train").is_dir():
        dest.mkdir(parents=True, exist_ok=True)
        archive = dest.with_suffix(".zip")
        urllib.request.urlretrieve(URL, archive)
        with zipfile.ZipFile(archive) as z:
            z.extractall(dest)
        archive.unlink()
    return write_yaml(dest)


def build_split(src_root, out_root, fn, split="test", names=NAMES):
    """Apply `fn` to every image of a split. Saved as PNG so no extra JPEG loss is added."""
    src_root, out_root = Path(src_root), Path(out_root)
    if out_root.exists():
        shutil.rmtree(out_root)
    images, labels = out_root / "images" / split, out_root / "labels" / split
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    for p in list_images(src_root / "images" / split):
        img = cv2.imread(str(p))
        if img is None:
            raise ValueError(f"unreadable image: {p}")
        cv2.imwrite(str(images / f"{p.stem}.png"), fn(img))
        label = src_root / "labels" / split / f"{p.stem}.txt"
        if label.exists():
            shutil.copy(label, labels)
    rel = f"images/{split}"
    return write_yaml(out_root, train=rel, val=rel, test=rel, names=names)
