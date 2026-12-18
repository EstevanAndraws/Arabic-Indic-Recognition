"""Build synthetic 'photos' of handwritten numbers from isolated digit images.
Used to measure COMPLETE-NUMBER accuracy and robustness (tilt, noise, blur, shadows)."""
from __future__ import annotations
import cv2
import numpy as np


def render_number(digits28, rng: np.random.RandomState, tilt=0.0, blur=0.0, noise=0.0,
                  shading=0.0, height=(110, 160), gap=(25, 70), margin=70) -> np.ndarray:
    """digits28: list of float32 28x28 (white digit on black). Returns uint8 gray photo
    (dark ink on light paper)."""
    tiles = []
    H = rng.randint(*height)
    for d in digits28:
        ys, xs = np.where(d > 0.25)
        if len(ys) == 0:
            continue
        t = d[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1]
        s = H * rng.uniform(0.85, 1.0) / max(t.shape)
        t = cv2.resize(t, (max(2, int(t.shape[1] * s)), max(2, int(t.shape[0] * s))),
                       interpolation=cv2.INTER_CUBIC)
        tiles.append(np.clip(t, 0, 1))
    W = margin * 2 + sum(t.shape[1] for t in tiles) + gap[1] * len(tiles)
    Hc = margin * 2 + H + 40
    paper = rng.randint(200, 245)
    ink = rng.randint(10, 90)
    mask = np.zeros((Hc, W), np.float32)
    x = margin
    for t in tiles:
        y = margin + (H - t.shape[0]) // 2 + rng.randint(-12, 13)
        y = int(np.clip(y, 0, Hc - t.shape[0]))
        mask[y:y + t.shape[0], x:x + t.shape[1]] = np.maximum(mask[y:y + t.shape[0], x:x + t.shape[1]], t)
        x += t.shape[1] + rng.randint(*gap)
    img = paper - mask * (paper - ink)
    if shading > 0:
        grad = 1 - shading * np.linspace(0, 1, W, dtype=np.float32)[None, :]
        img = img * grad
    if abs(tilt) > 0:
        M = cv2.getRotationMatrix2D((W / 2, Hc / 2), tilt, 1.0)
        img = cv2.warpAffine(img, M, (W, Hc), borderValue=float(paper), flags=cv2.INTER_LINEAR)
    if blur > 0:
        img = cv2.GaussianBlur(img, (0, 0), blur)
    if noise > 0:
        img = img + rng.randn(*img.shape) * noise
    return np.clip(img, 0, 255).astype(np.uint8)
