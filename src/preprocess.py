"""
OpenCV preprocessing + multi-digit segmentation (NO torch dependency).

The SAME `normalize_digit()` is used for
  * the MADBase training images,
  * the images you collected yourself,
  * every digit crop cut out of a photo at inference time,
so the network never sees a train/test "style" mismatch (this was the main reason
the old notebook got ~99 % on MADBase but only ~86 % on real photos).

Convention everywhere in this project:  digit = WHITE (1.0) on BLACK (0.0), 28x28, float32.
Arabic-Indic numbers are read LEFT -> RIGHT (like every number, even inside Arabic text).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np

ARABIC_DIGITS = "٠١٢٣٤٥٦٧٨٩"
IMG = 28          # network input size
BOX = 20          # digit is scaled to fit a 20x20 box (MNIST convention)


def to_arabic(number: str) -> str:
    return "".join(ARABIC_DIGITS[int(c)] if c.isdigit() else c for c in number)


def _odd(n: float) -> int:
    n = int(round(n))
    return n if n % 2 == 1 else n + 1


def to_gray(img: np.ndarray) -> np.ndarray:
    """uint8 BGR / BGRA / gray  ->  uint8 gray"""
    if img.ndim == 3:
        code = cv2.COLOR_BGRA2GRAY if img.shape[2] == 4 else cv2.COLOR_BGR2GRAY
        img = cv2.cvtColor(img, code)
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    return img


# --------------------------------------------------------------------------- #
# 1. Ink map: bright ink on dark background, independent of lighting/polarity
# --------------------------------------------------------------------------- #
def make_dark_ink(gray: np.ndarray) -> np.ndarray:
    """Return an image with DARK ink on LIGHT paper (auto-detects polarity:
    the majority colour is the paper)."""
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    t, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    light_fraction = float((blur > t).mean())
    return gray if light_fraction >= 0.5 else 255 - gray


def flatten_illumination(dark_ink: np.ndarray, kernel_frac: float = 0.10,
                         min_kernel: int = 21) -> np.ndarray:
    """Remove shadows / uneven light: estimate the paper with a big morphological
    closing and divide by it (paper -> ~255, ink -> dark)."""
    h, w = dark_ink.shape
    k = _odd(max(min_kernel, kernel_frac * max(h, w)))
    kern = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    bg = cv2.morphologyEx(dark_ink, cv2.MORPH_CLOSE, kern)
    bg = cv2.GaussianBlur(bg, (k, k), 0)
    return cv2.divide(dark_ink, np.maximum(bg, 1), scale=255)


def ink_map(gray: np.ndarray, flatten: bool = True) -> np.ndarray:
    """uint8 image, ink = bright."""
    gray = cv2.GaussianBlur(gray, (3, 3), 0) if min(gray.shape) > 40 else gray
    dark = make_dark_ink(gray)
    if flatten:
        dark = flatten_illumination(dark)
    return 255 - dark


def stretch(ink: np.ndarray) -> np.ndarray:
    """Contrast stretch to float32 [0,1]. Returns zeros for blank images."""
    f = ink.astype(np.float32)
    lo, hi = np.percentile(f, [10, 99.5])
    if hi - lo < 12:
        return np.zeros_like(f)
    return np.clip((f - lo) / (hi - lo), 0, 1)


def binarize(ink_f: np.ndarray, min_thr: int = 40) -> np.ndarray:
    """Otsu on the stretched ink map -> uint8 mask {0,255}."""
    u8 = (ink_f * 255).astype(np.uint8)
    u8 = cv2.GaussianBlur(u8, (3, 3), 0)
    t, _ = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return ((u8 > max(t, min_thr)) * 255).astype(np.uint8)


# --------------------------------------------------------------------------- #
# 2. One digit  ->  centred 28x28 tensor (MNIST style)
# --------------------------------------------------------------------------- #
def center_digit(ink_f: np.ndarray, out: int = IMG, box: int = BOX) -> Optional[np.ndarray]:
    """ink_f: float32 [0,1] (bright ink). Crop -> scale to 20x20 -> centre by centre-of-mass."""
    m = binarize(ink_f)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return None
    areas = stats[1:, cv2.CC_STAT_AREA]
    biggest = areas.max()
    keep = [i + 1 for i, a in enumerate(areas) if a >= max(3, 0.03 * biggest)]
    keepmask = np.isin(lab, keep).astype(np.uint8)
    keepmask = cv2.dilate(keepmask, np.ones((3, 3), np.uint8))
    img = ink_f * keepmask
    ys, xs = np.where(keepmask > 0)
    crop = img[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1]
    h, w = crop.shape
    s = box / max(h, w)
    nh, nw = max(1, int(round(h * s))), max(1, int(round(w * s)))
    crop = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((out, out), np.float32)
    y0, x0 = (out - nh) // 2, (out - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = crop
    tot = canvas.sum()
    if tot > 0:
        yy, xx = np.mgrid[0:out, 0:out]
        cy, cx = (canvas * yy).sum() / tot, (canvas * xx).sum() / tot
        M = np.float32([[1, 0, (out - 1) / 2 - cx], [0, 1, (out - 1) / 2 - cy]])
        canvas = cv2.warpAffine(canvas, M, (out, out), flags=cv2.INTER_LINEAR)
    return np.clip(canvas, 0, 1).astype(np.float32)


def normalize_digit(gray: np.ndarray, flatten: bool = True) -> Optional[np.ndarray]:
    """Any image that contains ONE digit  ->  28x28 float32 (white digit / black bg)."""
    gray = to_gray(gray)
    return center_digit(stretch(ink_map(gray, flatten=flatten)))


# --------------------------------------------------------------------------- #
# 3. Whole number: segmentation
# --------------------------------------------------------------------------- #
@dataclass
class SegParams:
    max_side: int = 1600           # big photos are down-scaled first
    min_area_frac: float = 2e-4    # ignore blobs smaller than this fraction of the image
    min_h_ratio: float = 0.18      # ignore blobs shorter than 18 % of the median digit height
    merge_overlap: float = 0.5     # merge boxes whose x-ranges overlap > 50 % (broken strokes)
    pad_frac: float = 0.10         # padding around each box when cropping


@dataclass
class Segmentation:
    base_bgr: np.ndarray                       # (resized) original image, for drawing
    ink: np.ndarray                            # float32 ink map [0,1]
    mask: np.ndarray                           # uint8 binary mask
    boxes: List[Tuple[int, int, int, int]] = field(default_factory=list)  # x0,y0,x1,y1  (left->right)
    digits: np.ndarray = field(default_factory=lambda: np.zeros((0, IMG, IMG), np.float32))


def _hoverlap(a, b) -> float:
    inter = min(a[2], b[2]) - max(a[0], b[0])
    return max(0, inter) / max(1, min(a[2] - a[0], b[2] - b[0]))


def segment_number(img: np.ndarray, params: SegParams = SegParams()) -> Segmentation:
    """Find every digit in an image of a handwritten number, sorted LEFT -> RIGHT."""
    if img.ndim == 2:
        base = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        base = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    else:
        base = img.copy()
    h0, w0 = base.shape[:2]
    if max(h0, w0) > params.max_side:
        s = params.max_side / max(h0, w0)
        base = cv2.resize(base, (int(w0 * s), int(h0 * s)), interpolation=cv2.INTER_AREA)
    H, W = base.shape[:2]

    gray = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY)
    ink_f = stretch(ink_map(gray, flatten=True))
    mask = binarize(ink_f)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    comps = []
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if a < params.min_area_frac * H * W:
            continue
        if w > 0.9 * W and h > 0.9 * H:                 # page border / big shadow
            continue
        if w > 0.6 * W and h < 0.05 * H:                # ruled line
            continue
        comps.append([x, y, x + w, y + h, {i}])
    if not comps:
        return Segmentation(base, ink_f, mask)

    med_h = float(np.median([c[3] - c[1] for c in comps]))
    comps = [c for c in comps if (c[3] - c[1]) >= params.min_h_ratio * med_h]
    comps.sort(key=lambda c: c[0])

    merged: List[list] = []
    for c in comps:
        if merged and _hoverlap(merged[-1], c) > params.merge_overlap:
            m = merged[-1]
            m[0], m[1] = min(m[0], c[0]), min(m[1], c[1])
            m[2], m[3] = max(m[2], c[2]), max(m[3], c[3])
            m[4] |= c[4]
        else:
            merged.append(c)

    boxes, crops = [], []
    for x0, y0, x1, y1, labels in merged:
        pad = int(params.pad_frac * max(x1 - x0, y1 - y0))
        X0, Y0 = max(0, x0 - pad), max(0, y0 - pad)
        X1, Y1 = min(W, x1 + pad), min(H, y1 + pad)
        roi_mask = np.isin(lab[Y0:Y1, X0:X1], list(labels)).astype(np.uint8)   # only THIS digit's pixels
        roi_mask = cv2.dilate(roi_mask, np.ones((3, 3), np.uint8))
        d = center_digit(ink_f[Y0:Y1, X0:X1] * roi_mask)
        if d is None:
            continue
        boxes.append((int(x0), int(y0), int(x1), int(y1)))
        crops.append(d)

    digits = np.stack(crops).astype(np.float32) if crops else np.zeros((0, IMG, IMG), np.float32)
    return Segmentation(base, ink_f, mask, boxes, digits)


def draw_boxes(seg: Segmentation, labels: Optional[List[str]] = None) -> np.ndarray:
    """BGR image with numbered green boxes."""
    vis = seg.base_bgr.copy()
    th = max(2, int(round(min(vis.shape[:2]) / 250)))
    for i, (x0, y0, x1, y1) in enumerate(seg.boxes):
        cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 200, 0), th)
        txt = labels[i] if labels else str(i + 1)
        cv2.putText(vis, txt, (x0, max(15, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                    max(0.6, th / 3), (0, 0, 255), th)
    return vis
