"""End-to-end recognition: image -> segmentation -> CNN / ResNet18 / ensemble -> full number."""
from __future__ import annotations
import os, sys
from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from models import MODEL_FILES, load_model, predict_probs
from preprocess import SegParams, Segmentation, draw_boxes, segment_number, to_arabic


@dataclass
class Result:
    number: str
    number_ar: str
    digits: List[int]
    confidences: List[float]
    seg: Segmentation
    overlay: np.ndarray
    model: str


class Recognizer:
    def __init__(self, weights_dir, device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.models = {}
        for key, fname in MODEL_FILES.items():
            p = Path(weights_dir) / fname
            if p.exists():
                _, m, _ = load_model(p, self.device)
                self.models[key] = m
        if not self.models:
            raise FileNotFoundError(f"No weights found in {weights_dir}. Run src/train.py first.")
        self.choices = list(self.models) + (["ensemble"] if len(self.models) == 2 else [])

    def probs(self, digits28: np.ndarray, model: str = "ensemble") -> np.ndarray:
        if len(digits28) == 0:
            return np.zeros((0, 10), np.float32)
        if model == "ensemble":
            return np.mean([predict_probs(m, digits28, self.device) for m in self.models.values()], axis=0)
        return predict_probs(self.models[model], digits28, self.device)

    def recognize(self, img: np.ndarray, model: str = "ensemble", params: SegParams = SegParams()) -> Result:
        seg = segment_number(img, params)
        p = self.probs(seg.digits, model)
        digits = p.argmax(1).tolist() if len(p) else []
        conf = p.max(1).tolist() if len(p) else []
        number = "".join(map(str, digits))
        labels = [f"{d}" for d in digits]
        return Result(number, to_arabic(number), digits, conf, seg, draw_boxes(seg, labels), model)


if __name__ == "__main__":
    import argparse, cv2
    ap = argparse.ArgumentParser()
    ap.add_argument("image"); ap.add_argument("--weights", default="weights")
    ap.add_argument("--model", default="ensemble")
    a = ap.parse_args()
    r = Recognizer(a.weights)
    res = r.recognize(cv2.imread(a.image), a.model)
    print("Number:", res.number, res.number_ar)
    print("Confidences:", [f"{c:.2f}" for c in res.confidences])
