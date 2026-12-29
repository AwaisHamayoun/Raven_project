"""Export trained weights to ONNX, OpenVINO FP32 and OpenVINO INT8."""
import shutil
from pathlib import Path

from ultralytics import YOLO


def export_all(weights, data, imgsz=320):
    """INT8 is calibrated on the validation split, never on the test split."""
    weights = Path(weights)
    stem = weights.with_suffix("")
    onnx = Path(YOLO(str(weights)).export(format="onnx", imgsz=imgsz, simplify=False))
    fp32 = Path(YOLO(str(weights)).export(format="openvino", imgsz=imgsz))
    fp32_dir = Path(f"{stem}_fp32_openvino_model")
    shutil.rmtree(fp32_dir, ignore_errors=True)
    fp32.rename(fp32_dir)
    int8 = Path(YOLO(str(weights)).export(format="openvino", imgsz=imgsz, int8=True,
                                          data=str(data), fraction=1.0))
    return {"pytorch": weights, "onnx": onnx, "openvino": fp32_dir, "openvino_int8": int8}
