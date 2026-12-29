"""Per-image F1 and a paired bootstrap."""
import numpy as np


def load_labels(path, w, h):
    """YOLO txt (class cx cy w h, normalised) -> list of (class, [x1, y1, x2, y2])."""
    boxes = []
    if path.exists():
        for line in path.read_text().splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            c, x, y, bw, bh = (float(v) for v in parts)
            boxes.append((int(c), [(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h]))
    return boxes


def iou(a, b):
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def image_f1(gt, preds, thr=0.5):
    """gt: [(cls, box)], preds: [(cls, score, box)]. Greedy, class-aware matching."""
    matched = set()
    for cls, _, box in sorted(preds, key=lambda p: -p[1]):
        cands = [(iou(box, g), j) for j, (c, g) in enumerate(gt) if c == cls and j not in matched]
        if cands:
            value, j = max(cands)
            if value >= thr:
                matched.add(j)
    total = len(gt) + len(preds)
    return 2 * len(matched) / total if total else 1.0


def bootstrap_diff(a, b, n=5000, seed=0):
    """Mean of (b - a) over paired images with a 95% percentile interval."""
    d = np.asarray(b, float) - np.asarray(a, float)
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)
