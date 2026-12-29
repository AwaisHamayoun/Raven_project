"""Latency and memory per runtime. Each runtime runs in its own process so peak RAM is its own."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import psutil

from raven.data import list_images

# label -> (backend, exported-model key)
RUNTIMES = {
    "PyTorch FP32": ("pytorch", "pytorch"),
    "ONNX Runtime FP32": ("onnxruntime", "onnx"),
    "OpenCV DNN FP32": ("opencv", "onnx"),
    "OpenVINO FP32": ("openvino", "openvino"),
    "OpenVINO INT8": ("openvino", "openvino_int8"),
}


def size_mb(path):
    p = Path(path)
    files = p.rglob("*") if p.is_dir() else [p]
    keep = [f for f in files if f.is_file() and f.suffix in {".pt", ".onnx", ".xml", ".bin", ".data"}]
    return sum(f.stat().st_size for f in keep) / 2**20


def peak_ram_mb():
    """Peak resident memory of this process only."""
    status = Path("/proc/self/status")
    if status.exists():  # Linux: ru_maxrss would also count the parent's peak, VmHWM does not
        line = next(x for x in status.read_text().splitlines() if x.startswith("VmHWM"))
        return int(line.split()[1]) / 1024
    info = psutil.Process().memory_info()  # Windows has peak_wset; macOS only current RSS
    return getattr(info, "peak_wset", info.rss) / 2**20


def worker(backend, model, images_dir, imgsz, threads, repeats, warmup=10):
    from raven.detector import Detector, decode

    detector = Detector(model, backend, imgsz, threads)
    images = [cv2.imread(str(p)) for p in list_images(images_dir)[:100]]
    for img in images[:warmup]:
        detector(img)
    infer, total = [], []
    for _ in range(repeats):
        for img in images:
            t0 = time.perf_counter()
            blob, scale, pad = detector.preprocess(img)
            t1 = time.perf_counter()
            out = detector.forward(blob)
            t2 = time.perf_counter()
            decode(out, scale, pad, img.shape)
            total.append((time.perf_counter() - t0) * 1000)
            infer.append((t2 - t1) * 1000)
    peak = peak_ram_mb()
    return {"inference_ms": float(np.median(infer)), "mean_ms": float(np.mean(total)),
            "p95_ms": float(np.percentile(total, 95)), "fps": float(1000 / np.mean(total)),
            "peak_ram_mb": peak}


def benchmark(models, images_dir, imgsz=320, threads=2, repeats=3):
    """models: {'pytorch': path, 'onnx': path, 'openvino': dir, 'openvino_int8': dir}."""
    env = {**os.environ, "OMP_NUM_THREADS": str(threads)}
    results = {}
    for label, (backend, key) in RUNTIMES.items():
        args = [backend, str(models[key]), str(images_dir), str(imgsz), str(threads), str(repeats)]
        proc = subprocess.run([sys.executable, "-m", "raven.benchmark", *args],
                              capture_output=True, text=True, env=env, check=False)
        if proc.returncode:
            results[label] = {"error": proc.stderr.strip().splitlines()[-1]}
            continue
        results[label] = json.loads(proc.stdout.strip().splitlines()[-1])
        results[label]["size_mb"] = size_mb(models[key])
    return results


if __name__ == "__main__":
    b, m, d, s, t, r = sys.argv[1:]
    print(json.dumps(worker(b, m, d, int(s), int(t), int(r))))
