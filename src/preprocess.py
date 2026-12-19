"""OpenCV preprocessing + multi-digit / multi-line segmentation (no torch dependency).
Mirror of notebook section 1 (Arabic_Indic_Project_Jupyter_LineGrouping_Fix.ipynb)."""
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
def _stroke_width(mask: np.ndarray) -> float:
    """Approximate pen width in pixels: 2*area/boundary (exact for widths >= 2 px)."""
    m = (mask > 0).astype(np.uint8)
    area = int(m.sum())
    if area == 0:
        return 0.0
    boundary = area - int(cv2.erode(m, np.ones((3, 3), np.uint8)).sum())
    return 2.0 * area / max(boundary, 1)


MIN_STROKE = 2.0   # pen width (px) wanted inside the 20x20 box (MADBase digits are ~2-3 px)


def center_digit(ink_f: np.ndarray, out: int = IMG, box: int = BOX,
                 mask: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
    """ink_f: float32 [0,1] (bright ink). Crop -> normalise pen width -> scale to 20x20 ->
    centre by centre-of-mass. Returns (out,out) float32 or None if the image is blank.
    `mask` (optional): a ready binary mask of the digit (used by the segmenter so faint strokes are kept)."""
    if mask is not None:
        mask0 = (mask > 0).astype(np.uint8)
        if mask0.sum() == 0:
            return None
        img = np.maximum(ink_f * mask0, 0.7 * mask0)        # faint pen strokes -> clearly visible
    else:
        m = binarize(ink_f)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        if n <= 1:
            return None
        areas = stats[1:, cv2.CC_STAT_AREA]
        biggest = areas.max()
        keep = [i + 1 for i, a in enumerate(areas) if a >= max(3, 0.03 * biggest)]
        mask0 = np.isin(lab, keep).astype(np.uint8)
        img = ink_f * mask0

    # --- thin pen -> thicker, so that after scaling to 20 px the stroke is ~2 px (like MADBase)
    ys, xs = np.where(mask0 > 0)
    h0, w0 = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
    s0 = box / max(h0, w0)
    extra = MIN_STROKE / s0 - _stroke_width(mask0)
    r = int(round(extra / 2))
    r = min(r, max(1, int(0.12 * max(h0, w0))))
    if r >= 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        pad = r + 1
        img = cv2.dilate(np.pad(img, pad), k)
        mask0 = cv2.dilate(np.pad(mask0, pad), k)

    keepmask = cv2.dilate(mask0, np.ones((3, 3), np.uint8))
    img = img * keepmask
    ys, xs = np.where(keepmask > 0)
    crop = img[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1]
    h, w = crop.shape
    s = box / max(h, w)
    nh, nw = max(1, int(round(h * s))), max(1, int(round(w * s)))
    crop = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    peak = np.percentile(crop[crop > 0.05], 95) if (crop > 0.05).any() else 1.0
    crop = np.clip(crop / max(peak, 0.3), 0, 1)            # ink -> full brightness like MADBase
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
# 3. Whole image of a number (one or SEVERAL lines): segmentation
# --------------------------------------------------------------------------- #
@dataclass
class SegParams:
    max_side: int = 1600           # big photos are down-scaled first
    noise_k: float = 6.0           # threshold = background + k * noise (lower = more sensitive to faint pens)
    min_area_frac: float = 2e-5    # allow small isolated digits such as handwritten zero
    min_h_ratio: float = 0.08      # basic height filter; compact zero-like blobs get a separate check
    merge_overlap: float = 0.5     # merge boxes (same line) whose x-ranges overlap > 50 %
    line_tol: float = 1.15         # tolerate vertical drift / wavy handwriting within one text line
    pad_frac: float = 0.10         # padding around each box when cropping


@dataclass
class Segmentation:
    base_bgr: np.ndarray                       # (resized) original image, for drawing
    ink: np.ndarray                            # float32 ink map [0,1]
    mask: np.ndarray                           # uint8 binary mask
    boxes: List[Tuple[int, int, int, int]] = field(default_factory=list)  # reading order
    digits: np.ndarray = field(default_factory=lambda: np.zeros((0, IMG, IMG), np.float32))
    line_idx: List[int] = field(default_factory=list)                     # text line of every digit


def robust_mask(ink_u8: np.ndarray, k: float = 6.0, floor: float = 10.0) -> np.ndarray:
    """Threshold = background + k * noise (median/MAD) with hysteresis: a blob must contain a
    STRONG pixel to survive. Works for faint pens and is not fooled by dark borders / shadows."""
    f = ink_u8.astype(np.float32)
    bg = float(np.median(f))
    mad = 1.4826 * float(np.median(np.abs(f - bg)))
    lo = bg + max(k * mad, floor)
    hi = bg + max(2.2 * k * mad, 2.2 * floor)
    weak = (f > lo).astype(np.uint8)
    n, lab, _, _ = cv2.connectedComponentsWithStats(weak, connectivity=8)
    strong_ids = np.unique(lab[f > hi])
    keep = np.isin(lab, strong_ids[strong_ids > 0])
    return (keep * 255).astype(np.uint8)


def _hoverlap(a, b) -> float:
    inter = min(a[2], b[2]) - max(a[0], b[0])
    return max(0, inter) / max(1, min(a[2] - a[0], b[2] - b[0]))


def segment_number(img: np.ndarray, params: SegParams = SegParams()) -> Segmentation:
    """Find every digit in a photo of a handwritten number.
    Reading order: text lines top -> bottom, digits inside a line LEFT -> RIGHT."""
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

    gray = base.min(axis=2)                      # darkest channel: best contrast for blue / black / red pens
    ink_u8 = ink_map(gray, flatten=True)
    ink_f = stretch(ink_u8)
    mask = robust_mask(ink_u8, params.noise_k)
    ck = _odd(max(3, 0.004 * max(H, W)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((ck, ck), np.uint8))

    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    comps = []
    for i in range(1, n):
        x, y, w, h, a = [int(v) for v in stats[i]]
        if a < params.min_area_frac * H * W:
            continue
        tl, tr, tt, tb = x <= 1, x + w >= W - 1, y <= 1, y + h >= H - 1
        if (tl or tr) and h > 0.6 * H:                       # dark strip / page edge at the side
            continue
        if (tt or tb) and w > 0.6 * W:                       # edge at top / bottom
            continue
        if (tt or tb) and h < 0.12 * H and w > 0.05 * W:     # shallow shadow blob on the border
            continue
        if w > 0.6 * W and h < 0.05 * H:                     # ruled line
            continue
        comps.append([x, y, x + w, y + h, {i}, a])
    if not comps:
        return Segmentation(base, ink_f, mask)

    # Estimate normal digit height from the taller components first. A handwritten zero
    # can be much smaller than the other digits, so it must not define the reference height.
    max_h = max(c[3] - c[1] for c in comps)
    tall = [c[3] - c[1] for c in comps if (c[3] - c[1]) >= 0.35 * max_h]
    med_h = float(np.median(tall if tall else [c[3] - c[1] for c in comps]))

    kept = []
    for c in comps:
        x0, y0, x1, y1, labels, area = c
        cw, ch = x1 - x0, y1 - y0
        height_ratio = ch / max(med_h, 1.0)
        aspect = cw / max(ch, 1)
        fill = area / max(cw * ch, 1)

        # Keep ordinary tall digit components.
        ordinary = ch >= params.min_h_ratio * med_h

        # Keep a compact, approximately round component (e.g. a small handwritten ٠)
        # when its size is plausible relative to the main digits. This rejects tiny specks.
        round_candidate = (
            0.12 <= height_ratio <= 0.70
            and 0.55 <= aspect <= 1.80
            and fill >= 0.08
            and area >= max(12, 0.00001 * H * W)
        )
        if ordinary or round_candidate:
            kept.append(c[:5])

    comps = kept
    if not comps:
        return Segmentation(base, ink_f, mask)
    med_h = float(np.median([c[3] - c[1] for c in comps]))

    # ---- group into text lines robustly (top -> bottom)
    # The old centre-only rule split a single handwritten row when digits were
    # tilted, written on a curve, or had different vertical positions.
    # We now combine two signals:
    #   1) overlap of vertical bounding-box intervals;
    #   2) distance from the line's median vertical centre.
    # A line is updated using medians, which are less sensitive to tall/slanted digits.
    def _cy(box):
        return (box[1] + box[3]) / 2.0

    def _vertical_overlap_ratio(box, line_boxes):
        ly0 = float(np.median([b[1] for b in line_boxes]))
        ly1 = float(np.median([b[3] for b in line_boxes]))
        inter = max(0.0, min(float(box[3]), ly1) - max(float(box[1]), ly0))
        h_box = max(1.0, float(box[3] - box[1]))
        h_line = max(1.0, ly1 - ly0)
        return inter / min(h_box, h_line)

    # Process large/tall components first so small zeros/dots do not establish
    # a misleading line position. Final reading order is restored afterwards.
    comps_for_lines = sorted(comps, key=lambda c: (-(c[3] - c[1]), c[0]))
    lines: List[List[list]] = []

    for c in comps_for_lines:
        cy = _cy(c)
        best_line = None
        best_score = float("inf")

        for line in lines:
            line_cy = float(np.median([_cy(d) for d in line]))
            centre_distance = abs(cy - line_cy) / max(med_h, 1.0)
            overlap = _vertical_overlap_ratio(c, line)

            # Join when boxes share a meaningful vertical band, or when their
            # centres are reasonably close relative to the typical digit height.
            if overlap >= 0.20 or centre_distance <= params.line_tol:
                score = centre_distance - 0.75 * overlap
                if score < best_score:
                    best_score = score
                    best_line = line

        if best_line is None:
            lines.append([c])
        else:
            best_line.append(c)

    # Sort lines top-to-bottom using their median centre.
    lines.sort(key=lambda line: float(np.median([_cy(c) for c in line])))

    boxes, crops, line_idx = [], [], []
    for li, line in enumerate(lines):
        line.sort(key=lambda c: c[0])
        merged: List[list] = []                      # merge broken strokes (x-overlap) inside the line
        for c in line:
            if merged and _hoverlap(merged[-1], c) > params.merge_overlap:
                m = merged[-1]
                m[0], m[1] = min(m[0], c[0]), min(m[1], c[1])
                m[2], m[3] = max(m[2], c[2]), max(m[3], c[3])
                m[4] |= c[4]
            else:
                merged.append(c)
        for x0, y0, x1, y1, labels in merged:
            pad = int(params.pad_frac * max(x1 - x0, y1 - y0))
            X0, Y0 = max(0, x0 - pad), max(0, y0 - pad)
            X1, Y1 = min(W, x1 + pad), min(H, y1 + pad)
            roi_mask = np.isin(lab[Y0:Y1, X0:X1], list(labels)).astype(np.uint8)   # only THIS digit's pixels
            d = center_digit(ink_f[Y0:Y1, X0:X1], mask=roi_mask)
            if d is None:
                continue
            boxes.append((int(x0), int(y0), int(x1), int(y1)))
            crops.append(d)
            line_idx.append(li)

    digits = np.stack(crops).astype(np.float32) if crops else np.zeros((0, IMG, IMG), np.float32)
    return Segmentation(base, ink_f, mask, boxes, digits, line_idx)


def draw_boxes(seg: Segmentation, labels: Optional[List[str]] = None) -> np.ndarray:
    """BGR image with numbered boxes (a different colour per text line)."""
    palette = [(0, 200, 0), (255, 120, 0), (200, 0, 200), (0, 160, 255)]
    vis = seg.base_bgr.copy()
    th = max(1, int(round(min(vis.shape[:2]) / 250)))
    for i, (x0, y0, x1, y1) in enumerate(seg.boxes):
        col = palette[(seg.line_idx[i] if seg.line_idx else 0) % len(palette)]
        cv2.rectangle(vis, (x0, y0), (x1, y1), col, th)
        txt = labels[i] if labels else str(i + 1)
        cv2.putText(vis, txt, (x0, max(15, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                    max(0.5, th / 3), (0, 0, 255), max(1, th))
    return vis
