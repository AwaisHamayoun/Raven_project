"""Run the detector on an image, video or webcam and overlay the image-condition measures."""
import time
from pathlib import Path

import cv2

from raven.data import IMG_EXTS, NAMES
from raven.degrade import CONDITIONS
from raven.detector import Detector
from raven.quality import enhance_low_light, image_condition

COLORS = [(36, 140, 255), (80, 200, 80), (220, 90, 200), (0, 215, 255)]


def annotate(frame, detector, conf=0.25, enhance=False):
    cond = image_condition(frame)
    view = enhance_low_light(frame) if enhance else frame
    t0 = time.perf_counter()
    detections = detector(view, conf=conf)
    ms = (time.perf_counter() - t0) * 1000
    out = view.copy()
    unit = max(out.shape[1] / 640, 0.6)
    for cls, score, (x1, y1, x2, y2) in detections:
        color = COLORS[cls % len(COLORS)]
        cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), color, max(1, int(2 * unit)))
        cv2.putText(out, f"{NAMES.get(cls, cls)} {score:.2f}", (int(x1), max(int(y1) - 4, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5 * unit, color, max(1, int(unit)), cv2.LINE_AA)
    text = (f"{ms:.0f} ms  bright {cond['brightness']:.0f}  contrast {cond['contrast']:.0f}  "
            f"sharp {cond['sharpness']:.0f}")
    origin = (6, out.shape[0] - 8)
    for color, thickness in (((0, 0, 0), 3), ((255, 255, 255), 1)):
        cv2.putText(out, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.45 * unit, color, thickness, cv2.LINE_AA)
    return out, detections


def run(source, model, backend="onnxruntime", condition="clean", output=None, show=False,
        enhance=False, imgsz=320, threads=2, conf=0.25):
    detector = Detector(model, backend, imgsz, threads)
    degrade = CONDITIONS[condition][1]
    source = str(source)
    if Path(source).suffix.lower() in IMG_EXTS:
        img = cv2.imread(source)
        if img is None:
            raise FileNotFoundError(source)
        out, detections = annotate(degrade(img), detector, conf, enhance)
        output = output or "demo.jpg"
        cv2.imwrite(str(output), out)
        if show:
            cv2.imshow("RAVEN", out)
            cv2.waitKey(0)
        return detections
    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open {source}")
    writer, frames = None, 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            out, _ = annotate(degrade(frame), detector, conf, enhance)
            frames += 1
            if output:
                if writer is None:
                    fps = cap.get(cv2.CAP_PROP_FPS) or 25
                    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                             (out.shape[1], out.shape[0]))
                writer.write(out)
            if show:
                cv2.imshow("RAVEN (q quits)", out)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()
    return frames
