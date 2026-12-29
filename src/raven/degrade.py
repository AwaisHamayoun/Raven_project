"""Image degradations. All take and return a uint8 BGR image."""
import cv2
import numpy as np


def low_light(img, gamma):
    """gamma > 1 darkens."""
    table = ((np.arange(256) / 255.0) ** gamma * 255).astype(np.uint8)
    return cv2.LUT(img, table)


def gaussian_blur(img, k):
    return cv2.GaussianBlur(img, (k, k), 0)


def jpeg(img, quality):
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


def motion_blur(img, k):
    kernel = np.zeros((k, k), np.float32)
    kernel[k // 2, :] = 1.0 / k
    return cv2.filter2D(img, -1, kernel)


def gaussian_noise(img, sigma, seed=0):
    noise = np.random.default_rng(seed).normal(0.0, sigma, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


# Test conditions. "seen" families are also used in training augmentation; "unseen" never are.
CONDITIONS = {
    "clean": ("clean", lambda im: im),
    "lowlight_g2": ("seen", lambda im: low_light(im, 2.0)),
    "lowlight_g3": ("seen", lambda im: low_light(im, 3.0)),
    "blur_k7": ("seen", lambda im: gaussian_blur(im, 7)),
    "blur_k15": ("seen", lambda im: gaussian_blur(im, 15)),
    "jpeg_q30": ("seen", lambda im: jpeg(im, 30)),
    "jpeg_q10": ("seen", lambda im: jpeg(im, 10)),
    "motion_k15": ("unseen", lambda im: motion_blur(im, 15)),
    "noise_s25": ("unseen", lambda im: gaussian_noise(im, 25)),
}


def random_degrade(img, rng):
    """One degradation of a random family and severity (training augmentation)."""
    kind = rng.integers(3)
    if kind == 0:
        return low_light(img, rng.uniform(1.5, 3.5))
    if kind == 1:
        return gaussian_blur(img, int(rng.integers(1, 9)) * 2 + 1)  # 3..17
    return jpeg(img, rng.integers(8, 51))
