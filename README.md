# RAVEN: object detection that holds up in bad images, on a CPU

YOLO11n fine-tuned on African wildlife (buffalo, elephant, rhino, zebra), tested under low light, blur,
JPEG compression and noise, and deployed with PyTorch, ONNX Runtime, **OpenCV DNN** and OpenVINO (FP32 and INT8).

![examples](results/examples.jpg)

*These are the three test images with the largest gain under motion blur, picked to show the failure mode.
They are not typical; the tables below are the measure.*

## Results (held-out test split, 216 images, 320 px)

- Degradation-augmented training raised mAP50-95 under **motion blur, which it never trained on**, from 0.595 to 0.677.
- Under heavy Gaussian blur it rose from 0.706 to 0.744, and under unseen noise from 0.703 to 0.737.
- OpenVINO INT8 ran 4.7× faster end to end than PyTorch, with no measurable accuracy loss on clean test images.

| Test condition | Baseline | Baseline + OpenCV enhancement | **Robust (ours)** | Robust − baseline |
|---|---|---|---|---|
| Clean | 0.775 | 0.776 | **0.781** | +0.006 |
| Low light γ=2 | 0.747 | 0.747 | **0.765** | +0.018 |
| Low light γ=3 | 0.698 | 0.736 | **0.742** | +0.045 |
| Gaussian blur k=7 | 0.766 | 0.766 | **0.769** | +0.002 |
| Gaussian blur k=15 | 0.706 | 0.706 | **0.744** | +0.039 |
| JPEG q=30 | 0.767 | 0.767 | **0.772** | +0.005 |
| JPEG q=10 | 0.736 | 0.733 | **0.748** | +0.012 |
| Motion blur k=15 (unseen) | 0.595 | 0.595 | **0.677** | +0.082 |
| Gaussian noise σ=25 (unseen) | 0.703 | 0.702 | **0.737** | +0.035 |

![mAP by condition](results/map_by_condition.png)

### CPU deployment (2 threads, batch 1)

| Runtime | Median inference (ms) | End to end, mean / p95 (ms) | FPS | Model (MB) | Peak RAM (MB) | mAP50-95 |
|---|---|---|---|---|---|---|
| PyTorch FP32 | 28.9 | 32.7 / 43.3 | 31 | 5.2 | 757 | 0.781 |
| ONNX Runtime FP32 | 12.9 | 14.1 / 15.0 | 71 | 10.0 | 283 | 0.781 |
| OpenCV DNN FP32 | 20.0 | 21.1 / 22.4 | 47 | 10.0 | 249 | 0.781* |
| OpenVINO FP32 | 11.0 | 13.1 / 18.8 | 77 | 10.2 | 335 | 0.781 |
| OpenVINO INT8 | 5.7 | 7.0 / 8.0 | 142 | 3.1 | 334 | 0.784 |

\* Same ONNX file as ONNX Runtime; the parity test checks that the raw outputs agree.

## Quick start

```bash
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -e ".[dev]"
raven demo path/to/image.jpg --output out.jpg         # trained weights are included
raven demo 0 --show                                   # webcam, q quits
raven demo video.mp4 --condition motion_k15 --output out.mp4
```

## Reproduce everything

```bash
raven data        # downloads African Wildlife (about 100 MB)
raven train       # baseline and robust models (about 70 min on 2 CPU cores)
raven export      # ONNX, OpenVINO FP32, OpenVINO INT8
raven evaluate    # nine test conditions, confidence intervals, plots
raven benchmark   # one process per runtime
pytest
```

`raven all` runs the whole chain. Settings are in `configs/experiment.yaml`; `--device 0` trains on a GPU.
`notebooks/train_gpu.ipynb` is a larger 640 px, 100 epoch run that **has not been executed yet**.

## Layout

```
src/raven/     degrade, quality, data, train, export, detector, evaluate, benchmark, demo, cli
tests/         unit tests, augmentation test, cross-backend parity test
weights/       baseline.pt, robust.pt, robust ONNX and INT8 (`raven export` adds OpenVINO FP32)
results/       JSON, CSV, figures, training curves
docs/          REPORT.md, MODEL_CARD.md, PRESENTATION.md
```

## Read before quoting these numbers

One training seed, one small dataset with fairly easy images, 320 px, and one CPU. See
[docs/REPORT.md](docs/REPORT.md) for what that does and does not support.

## License

Code and weights: AGPL-3.0, because they build on Ultralytics YOLO11. Dataset: African Wildlife, CC BY 4.0
(original by Bianca Ferreira, adapted by Ultralytics).
