"""Inference with identical pre/post-processing on every backend, so timings are comparable."""
from pathlib import Path

import cv2
import numpy as np

BACKENDS = ("pytorch", "onnxruntime", "opencv", "openvino")


def letterbox(img, size):
    """Resize keeping aspect ratio and pad to a square. Returns image, scale, (left, top)."""
    h, w = img.shape[:2]
    scale = min(size / h, size / w)
    nw, nh = round(w * scale), round(h * scale)
    if (nw, nh) != (w, h):
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    left, top = (size - nw) // 2, (size - nh) // 2
    out = cv2.copyMakeBorder(img, top, size - nh - top, left, size - nw - left,
                             cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return out, scale, (left, top)


def decode(output, scale, pad, shape, conf=0.25, iou=0.7):
    """YOLO11 raw output (1, 4 + classes, anchors) -> list of (class, score, [x1, y1, x2, y2])."""
    pred = output[0].T
    scores = pred[:, 4:]
    cls = scores.argmax(1)
    best = scores[np.arange(len(cls)), cls]
    keep = best >= conf
    boxes, cls, best = pred[keep, :4], cls[keep], best[keep]
    if not len(best):
        return []
    xy = (boxes[:, :2] - boxes[:, 2:] / 2 - np.array(pad)) / scale
    wh = boxes[:, 2:] / scale
    idx = cv2.dnn.NMSBoxesBatched(np.hstack([xy, wh]).tolist(), best.tolist(), cls.tolist(), conf, iou)
    h, w = shape[:2]
    result = []
    for i in np.array(idx).reshape(-1):
        x, y = xy[i]
        bw, bh = wh[i]
        box = [float(np.clip(x, 0, w)), float(np.clip(y, 0, h)),
               float(np.clip(x + bw, 0, w)), float(np.clip(y + bh, 0, h))]
        result.append((int(cls[i]), float(best[i]), box))
    return result


class Detector:
    """model: .pt (pytorch), .onnx (onnxruntime / opencv) or OpenVINO folder or .xml."""

    def __init__(self, model, backend="onnxruntime", imgsz=320, threads=2):
        if backend not in BACKENDS:
            raise ValueError(f"backend must be one of {BACKENDS}")
        self.imgsz = imgsz
        model = str(model)
        cv2.setNumThreads(threads)
        if backend == "onnxruntime":
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = threads
            opts.inter_op_num_threads = 1
            session = ort.InferenceSession(model, opts, providers=["CPUExecutionProvider"])
            name = session.get_inputs()[0].name
            self.forward = lambda blob: session.run(None, {name: blob})[0]
        elif backend == "opencv":
            net = cv2.dnn.readNetFromONNX(model)

            def forward(blob):
                net.setInput(blob)
                return net.forward()

            self.forward = forward
        elif backend == "openvino":
            import openvino as ov

            xml = next(Path(model).glob("*.xml")) if Path(model).is_dir() else Path(model)
            compiled = ov.Core().compile_model(
                str(xml), "CPU", {"INFERENCE_NUM_THREADS": threads, "PERFORMANCE_HINT": "LATENCY"})
            self.forward = lambda blob: compiled(blob)[0]
        else:
            import torch
            from ultralytics import YOLO

            torch.set_num_threads(threads)
            net = YOLO(model).model.float().fuse().eval()

            def forward(blob):
                with torch.inference_mode():
                    out = net(torch.from_numpy(blob))
                return (out[0] if isinstance(out, (tuple, list)) else out).numpy()

            self.forward = forward

    def preprocess(self, img):
        boxed, scale, pad = letterbox(img, self.imgsz)
        blob = cv2.dnn.blobFromImage(boxed, 1 / 255.0, swapRB=True)
        return blob, scale, pad

    def __call__(self, img, conf=0.25, iou=0.7):
        blob, scale, pad = self.preprocess(img)
        return decode(self.forward(blob), scale, pad, img.shape, conf, iou)
