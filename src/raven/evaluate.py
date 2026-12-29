"""Held-out test evaluation: mAP under every condition, paired per-image F1, condition analysis."""
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from raven.data import build_split, list_images
from raven.degrade import CONDITIONS
from raven.detector import Detector
from raven.metrics import bootstrap_diff, image_f1, load_labels
from raven.quality import enhance_low_light, image_condition

# arm name -> (weights file, test-time preprocessing)
ARMS = {
    "baseline": ("baseline.pt", None),
    "baseline+enhance": ("baseline.pt", enhance_low_light),
    "robust": ("robust.pt", None),
}


def val_map(model, data, imgsz, out):
    m = YOLO(str(model), task="detect").val(
        data=str(data), split="test", imgsz=imgsz, batch=1, device="cpu", rect=False,
        plots=False, verbose=False, project=str(Path(out).resolve() / "val"), name="tmp", exist_ok=True)
    return {"map50": float(m.box.map50), "map5095": float(m.box.map),
            "precision": float(m.box.mp), "recall": float(m.box.mr)}


def evaluate(cfg, weights_dir="weights", out="results"):
    out, weights_dir = Path(out), Path(weights_dir)
    out.mkdir(exist_ok=True)
    src = Path(cfg["data"]).parent
    work = Path("work") / "conditions"
    detectors = {name: Detector(weights_dir / w, "pytorch", cfg["imgsz"], cfg["threads"])
                 for name, (w, _) in ARMS.items()}
    accuracy, rows = {a: {} for a in ARMS}, []
    for cond, (_, fn) in CONDITIONS.items():
        plain = build_split(src, work / cond, fn)
        enhanced = build_split(src, work / f"{cond}_enh", lambda im, fn=fn: enhance_low_light(fn(im)))
        for arm, (w, pre) in ARMS.items():
            accuracy[arm][cond] = val_map(weights_dir / w, enhanced if pre else plain, cfg["imgsz"], out)
            print(f"  {arm:18s} {cond:12s} mAP50-95={accuracy[arm][cond]['map5095']:.3f}", flush=True)
        for p in list_images(plain.parent / "images" / "test"):
            img = cv2.imread(str(p))
            h, w = img.shape[:2]
            gt = load_labels(plain.parent / "labels" / "test" / f"{p.stem}.txt", w, h)
            row = {"condition": cond, "image": p.name, **image_condition(img)}
            for arm, (_, pre) in ARMS.items():
                row[f"f1_{arm}"] = image_f1(gt, detectors[arm](pre(img) if pre else img))
            rows.append(row)

    paired = {}
    for cond in CONDITIONS:
        sub = [r for r in rows if r["condition"] == cond]
        paired[cond] = {}
        for arm in ("baseline+enhance", "robust"):
            mean, lo, hi = bootstrap_diff([r["f1_baseline"] for r in sub], [r[f"f1_{arm}"] for r in sub])
            paired[cond][arm] = {"f1_gain": mean, "ci95": [lo, hi]}

    clean = [r for r in rows if r["condition"] == "clean"]
    corr = {}
    for key in ("brightness", "contrast", "sharpness"):
        corr[key] = {"clean_only": spearman([r[key] for r in clean], [r["f1_baseline"] for r in clean]),
                     "all_conditions": spearman([r[key] for r in rows], [r["f1_baseline"] for r in rows])}

    with open(out / "per_image.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = {"test_images": len(clean), "accuracy": accuracy, "paired_f1": paired, "spearman": corr}
    (out / "accuracy.json").write_text(json.dumps(result, indent=2))
    plots(result, rows, out)
    return result


def spearman(x, y):
    def rank(v):
        v = np.asarray(v, float)
        _, inverse, counts = np.unique(v, return_inverse=True, return_counts=True)
        return (np.cumsum(counts) - (counts - 1) / 2)[inverse]

    a, b = rank(x), rank(y)
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def plots(result, rows, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    conds = list(CONDITIONS)
    x = np.arange(len(conds))
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for i, (arm, acc) in enumerate(result["accuracy"].items()):
        ax.bar(x + (i - 1) * 0.27, [acc[c]["map5095"] for c in conds], 0.27, label=arm)
    ax.set_xticks(x, conds, rotation=30, ha="right")
    ax.set_ylabel("mAP50-95 (test split)")
    ax.set_title("Accuracy under degradation (motion blur and noise were never trained on)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "map_by_condition.png", dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, key in zip(axes, ["brightness", "contrast", "sharpness"]):
        ax.scatter([r[key] for r in rows], [r["f1_baseline"] for r in rows], s=5, alpha=0.3)
        ax.set_xlabel(key)
        ax.set_ylabel("per-image F1 (baseline)")
        if key == "sharpness":
            ax.set_xscale("symlog")
    fig.tight_layout()
    fig.savefig(out / "condition_vs_f1.png", dpi=130)
    plt.close(fig)
