"""Cheap image-condition measures and a classical OpenCV enhancement baseline."""
import cv2
import numpy as np


def image_condition(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return {
        "brightness": float(gray.mean()),
        "contrast": float(gray.std()),
        "sharpness": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
    }


def enhance_low_light(img, threshold=70.0, target=110.0):
    """If the image is dark: gamma-correct towards `target` mean, then CLAHE on lightness."""
    mean = float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean())
    if mean >= threshold:
        return img
    gamma = np.clip(np.log(target / 255) / np.log(max(mean, 1.0) / 255), 0.3, 1.0)
    table = ((np.arange(256) / 255.0) ** gamma * 255).astype(np.uint8)
    lab = cv2.cvtColor(cv2.LUT(img, table), cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
