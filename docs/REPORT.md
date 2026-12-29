# RAVEN Phase 1: technical report

## Question
Does adding degradations during fine-tuning make a small detector more robust than (a) ordinary fine-tuning and
(b) ordinary fine-tuning plus classical OpenCV enhancement at test time? What does each CPU runtime cost?

## Method
- **Model:** YOLO11n, COCO-pretrained, fine-tuned for 25 epochs at 320 px, batch 16, seed 0, AdamW.
- **Data:** African Wildlife: 1027 train, 220 validation, 216 test. An MD5 check found no identical files across
  splits, and a 16×16 thumbnail comparison found no near-duplicate of a training image in validation or test.
- **Baseline:** Ultralytics default augmentation.
- **Robust:** the same, plus one of gamma darkening (1.5–3.5), Gaussian blur (k 3–17) or JPEG (q 8–50) on 60% of samples.
- **Enhancement:** baseline weights; test images with mean grey below 70 are gamma-corrected and CLAHE-equalised.
- **Test:** nine conditions. Motion blur and noise are never used in training. Degraded images are saved as PNG,
  so no second JPEG loss is added.
- **Checkpoint:** best epoch on clean validation, for both arms. The test split was not used for any choice.

![training curves](../results/training/curves.png)

## Accuracy (mAP50-95, PyTorch models; INT8 was checked on clean images only)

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

## Are the gains larger than image-sampling noise?
Paired bootstrap over test images (5000 resamples) of per-image F1 at IoU 0.5 and confidence 0.25.

| Test condition | Robust: F1 change [95% CI] | Enhancement: F1 change [95% CI] |
|---|---|---|
| Clean | -0.015 [-0.033, +0.002] | +0.000 [+0.000, +0.000] |
| Low light γ=2 | -0.007 [-0.028, +0.014] | +0.006 [-0.003, +0.018] |
| Low light γ=3 | +0.021 [-0.008, +0.051] | +0.047 [+0.022, +0.073] |
| Gaussian blur k=7 | -0.007 [-0.027, +0.015] | +0.000 [+0.000, +0.000] |
| Gaussian blur k=15 | +0.037 [+0.004, +0.072] | +0.000 [+0.000, +0.000] |
| JPEG q=30 | +0.006 [-0.014, +0.024] | +0.000 [+0.000, +0.000] |
| JPEG q=10 | -0.007 [-0.026, +0.011] | -0.005 [-0.014, +0.000] |
| Motion blur k=15 (unseen) | +0.079 [+0.043, +0.117] | +0.000 [+0.000, +0.000] |
| Gaussian noise σ=25 (unseen) | +0.030 [+0.007, +0.057] | +0.000 [+0.000, +0.000] |

- The robust model's F1 gain has an interval above zero for **motion blur, blur k=15 and noise**.
- For low light γ=3 the enhancement's gain is clear in F1, while the robust model's F1 interval includes zero,
  although their mAP is close (0.736 and 0.742).
- On mild degradations and clean images F1 shows no reliable difference; the clean estimate is slightly negative.
- Intervals are per condition, not corrected for nine comparisons, and do not cover training randomness.

## Deployment
| Runtime | Median inference (ms) | End to end, mean / p95 (ms) | FPS | Model (MB) | Peak RAM (MB) | mAP50-95 |
|---|---|---|---|---|---|---|
| PyTorch FP32 | 28.9 | 32.7 / 43.3 | 31 | 5.2 | 757 | 0.781 |
| ONNX Runtime FP32 | 12.9 | 14.1 / 15.0 | 71 | 10.0 | 283 | 0.781 |
| OpenCV DNN FP32 | 20.0 | 21.1 / 22.4 | 47 | 10.0 | 249 | 0.781* |
| OpenVINO FP32 | 11.0 | 13.1 / 18.8 | 77 | 10.2 | 335 | 0.781 |
| OpenVINO INT8 | 5.7 | 7.0 / 8.0 | 142 | 3.1 | 334 | 0.784 |

\* Same ONNX file as ONNX Runtime; the parity test checks that the raw outputs agree.

Every runtime uses the same letterbox, decoding and NMS code in `detector.py`. INT8 was calibrated on the
220 validation images (the exporter recommends more than 300). Latency varies between runs, p95 more than the median.
mAP differences between FP32 and INT8 of a few thousandths are noise.

## Can image statistics predict failure?
| Measure | Spearman ρ, clean test images | ρ, all conditions pooled |
|---|---|---|
| brightness | +0.029 | +0.020 |
| contrast | +0.009 | +0.030 |
| sharpness | -0.175 | -0.028 |

Not on this evidence. None of brightness, contrast or Laplacian sharpness has a useful monotonic relation with
per-image F1 (|ρ| < 0.2), so they should not be used as a quality gate.
The pooled column repeats each image nine times, so it is descriptive only.

## Limitations
1. One seed. Repeat with at least three before claiming an effect size.
2. Small, four-class dataset with mostly large animals; COCO pretraining already knows elephants and zebras.
3. Degradations are synthetic. Real night and motion footage differ.
4. 320 px only, and timings from a cloud Xeon with 2 threads. Re-run `raven benchmark` on the target machine.

## Next steps
Three or more seeds; the 640 px GPU run; a real low-light test set such as ExDark; a Raspberry Pi benchmark.

## Changes from the first demo
| First demo | Now |
|---|---|
| No training | Two-arm training experiment |
| mAP on coco8/coco128, images the pretrained model had trained on | Held-out test split |
| Degraded copies re-saved as JPEG | Lossless PNG |
| Peak RAM included every loaded runtime | One process per runtime |
| Threads fixed for PyTorch only | Fixed for every runtime |
| Pearson over repeated images | Spearman, with clean images reported separately |
| No INT8, no tests | INT8 and automated tests |
