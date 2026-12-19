"""Image -> segmentation -> models -> number(s).   python src/pipeline.py photo.jpg --weights <ROOT>/weights
Mirror of notebook section 6."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import MODEL_FILES, load_model, predict_probs
from preprocess import SegParams, Segmentation, draw_boxes, segment_number, to_arabic
import os, sys
from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np
import torch



@dataclass
class Result:
    number: str                 # all lines joined by a space
    number_ar: str
    lines: List[str]            # one string per text line (top -> bottom)
    lines_ar: List[str]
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
        lines = ["".join(str(d) for d, l in zip(digits, seg.line_idx) if l == li)
                 for li in sorted(set(seg.line_idx))]
        number = " ".join(lines)
        labels = [f"{d}" for d in digits]
        return Result(number, to_arabic(number), lines, [to_arabic(x) for x in lines], digits, conf,
                      seg, draw_boxes(seg, labels), model)


def predict_main(argv=None):
    import argparse, cv2
    ap = argparse.ArgumentParser()
    ap.add_argument("image"); ap.add_argument("--weights", default="weights")
    ap.add_argument("--model", default="ensemble")
    a = ap.parse_args(argv)
    r = Recognizer(a.weights)
    res = r.recognize(cv2.imread(a.image), a.model)
    for i, (l, la) in enumerate(zip(res.lines, res.lines_ar), 1):
        print(f"Line {i}: {l}   {la}")
    print("Confidences:", [f"{c:.2f}" for c in res.confidences])


if __name__ == "__main__":
    predict_main()
