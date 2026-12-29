# Model card: RAVEN robust YOLO11n

- **Task:** detect buffalo, elephant, rhino, zebra. Input 320×320, letterboxed.
- **Trained on:** African Wildlife, 1027 images (CC BY 4.0), from COCO-pretrained YOLO11n.
- **Test (clean):** mAP50 0.948, mAP50-95 0.781, precision 0.955, recall 0.889.
- **Intended use:** teaching and research on robustness and CPU deployment.
- **Not for:** anti-poaching, safety or counting decisions. It has not been validated on camera-trap, aerial,
  infrared or real night footage.
- **Known weakness:** motion blur is still the hardest condition (mAP50-95 0.677).
- It only knows four classes and may force other animals into one of them.
