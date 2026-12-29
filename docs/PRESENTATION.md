# 30-minute talk

| Min | Section | Show |
|---|---|---|
| 0–3 | Problem: detectors degrade in poor images | `results/examples.jpg` (say the examples were picked) |
| 3–8 | Question and two-arm design | REPORT.md, Method |
| 8–12 | Live demo | `raven demo 0 --show`, or `raven demo photo.jpg --condition motion_k15` |
| 12–19 | Accuracy, including unseen corruptions | `results/map_by_condition.png` |
| 19–22 | Is it real? | Confidence-interval table |
| 22–26 | Deployment: FP32 vs INT8 | Runtime table |
| 26–28 | Limitations and next steps | REPORT.md |
| 28–30 | Questions | |

The demo recognises only buffalo, elephant, rhino and zebra, so point the webcam at printed photos of them.

**Likely questions**
- *Why not coco128?* The pretrained weights had already trained on those images.
- *Why does enhancement help only low light?* It only acts on dark images.
- *Is one seed enough?* No. It is the first limitation listed.
- *What is your own contribution?* The controlled comparison and the measurement pipeline, not the detector architecture.

**Backup:** if anything fails live, open the files in `results/`.
