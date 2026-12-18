"""Evaluate + compare Custom CNN vs ResNet18 (+ ensemble) on the SAME unseen test data.

  python src/evaluate.py --root /content/Arabic_Indic_Recognition

Outputs (root/results): model_comparison.csv, number_level_results.csv, *.png figures.
Metrics: accuracy, loss, training time, model size, inference time, real-image performance
(own held-out digits), complete-number accuracy through the full OpenCV pipeline, robustness to
tilt / blur / noise / uneven lighting.
"""
from __future__ import annotations
import argparse, os, sys, time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix

sys.path.insert(0, os.path.dirname(__file__))
from data import build_datasets
from models import MODEL_FILES, MODEL_TITLES, load_model, predict_probs
from preprocess import segment_number
from synth import render_number


def nll(p, y):
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-9, 1)).mean())


def acc(p, y):
    return float((p.argmax(1) == y).mean() * 100)


def time_single(model, device, n=300):
    x = torch.rand(1, 1, 28, 28, device=device)
    with torch.no_grad():
        for _ in range(20):
            model(x)
        ts = []
        for _ in range(n):
            if device.type == "cuda": torch.cuda.synchronize()
            t = time.perf_counter(); model(x)
            if device.type == "cuda": torch.cuda.synchronize()
            ts.append((time.perf_counter() - t) * 1000)
    return float(np.median(ts))


def number_level(predict_fn, test_X, test_y, n_numbers, cfg, seed):
    rng = np.random.RandomState(seed)
    ok_num = ok_dig = tot_dig = seg_ok = 0
    for _ in range(n_numbers):
        L = rng.randint(3, 9)
        idx = rng.randint(0, len(test_y), L)
        truth = "".join(str(int(test_y[i])) for i in idx)
        img = render_number([test_X[i].astype(np.float32) / 255 for i in idx], rng, **cfg)
        seg = segment_number(img)
        seg_ok += int(len(seg.boxes) == L)
        pred = "".join(map(str, predict_fn(seg.digits).argmax(1))) if len(seg.digits) else ""
        ok_num += int(pred == truth)
        if len(pred) == L:
            ok_dig += sum(a == b for a, b in zip(pred, truth))
        tot_dig += L
    return 100 * ok_num / n_numbers, 100 * ok_dig / tot_dig, 100 * seg_ok / n_numbers


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/content/Arabic_Indic_Recognition")
    ap.add_argument("--numbers", type=int, default=200, help="synthetic numbers per robustness setting")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    root = Path(a.root); res_dir = root / "results"; res_dir.mkdir(exist_ok=True, parents=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    D = build_datasets(root, a.seed)
    sets = {"MADBase test": D["mad_test"]}
    if "own_test" in D:
        sets[f"Own handwriting test ({D['own_split_mode']})"] = D["own_test"]

    models, metas, sizes = {}, {}, {}
    for key, fname in MODEL_FILES.items():
        p = root / "weights" / fname
        if p.exists():
            _, models[key], metas[key] = load_model(p, device); sizes[key] = p.stat().st_size / 1e6
    assert models, "train the models first"
    names = list(models) + (["ensemble"] if len(models) == 2 else [])

    def predict(name, X):
        if name == "ensemble":
            return np.mean([predict_probs(m, X, device) for m in models.values()], axis=0)
        return predict_probs(models[name], X, device)

    rows = []
    for n in names:
        r = {"Model": MODEL_TITLES[n]}
        for sname, (X, y) in sets.items():
            p = predict(n, X)
            r[f"Accuracy % - {sname}"] = round(acc(p, y), 2)
            r[f"Loss - {sname}"] = round(nll(p, y), 4)
        if n in models:
            r["Parameters"] = metas[n].get("params")
            r["Train time (min)"] = round(metas[n].get("train_time_sec", 0) / 60, 2)
            r["Model size (MB)"] = round(sizes[n], 2)
            r["Inference ms / digit (batch=1)"] = round(time_single(models[n], device), 3)
        else:
            r["Parameters"] = sum(metas[k]["params"] for k in models)
            r["Train time (min)"] = round(sum(metas[k]["train_time_sec"] for k in models) / 60, 2)
            r["Model size (MB)"] = round(sum(sizes.values()), 2)
            r["Inference ms / digit (batch=1)"] = round(sum(time_single(m, device) for m in models.values()), 3)
        rows.append(r)
    df = pd.DataFrame(rows); df.to_csv(res_dir / "model_comparison.csv", index=False)
    print("\n" + df.T.to_string())

    # ---- confusion matrices
    fig, axes = plt.subplots(len(sets), len(names), figsize=(4.2 * len(names), 4 * len(sets)), squeeze=False)
    for j, n in enumerate(names):
        for i, (sname, (X, y)) in enumerate(sets.items()):
            cm = confusion_matrix(y, predict(n, X).argmax(1), labels=range(10))
            ax = axes[i][j]; ax.imshow(cm, cmap="Blues"); ax.set_title(f"{MODEL_TITLES[n]}\n{sname}", fontsize=8)
            ax.set_xticks(range(10)); ax.set_yticks(range(10))
            for (u, v), c in np.ndenumerate(cm):
                if c: ax.text(v, u, c, ha="center", va="center", fontsize=6)
    plt.tight_layout(); plt.savefig(res_dir / "confusion_matrices.png", dpi=130); plt.close()

    # ---- training curves
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for n in models:
        h = metas[n]["history"]
        ax[0].plot(h["train_loss"], label=f"{MODEL_TITLES[n]} train"); ax[0].plot(h["val_loss"], "--", label=f"{MODEL_TITLES[n]} val")
        ax[1].plot(h["train_acc"], label=f"{MODEL_TITLES[n]} train"); ax[1].plot(h["val_acc"], "--", label=f"{MODEL_TITLES[n]} val")
    ax[0].set_title("Loss"); ax[1].set_title("Accuracy %"); ax[0].set_xlabel("epoch"); ax[1].set_xlabel("epoch")
    ax[0].legend(fontsize=7); ax[1].legend(fontsize=7); plt.tight_layout()
    plt.savefig(res_dir / "training_curves.png", dpi=130); plt.close()

    # ---- complete-number accuracy + robustness (full OpenCV pipeline)
    test_X, test_y = D["mad_test"]
    settings = {"clean": {}, "tilt +8°": {"tilt": 8}, "tilt -8°": {"tilt": -8}, "blur": {"blur": 1.6},
                "noise": {"noise": 14}, "uneven light": {"shading": 0.45},
                "hard (tilt+noise+light)": {"tilt": 5, "noise": 10, "shading": 0.35}}
    rows = []
    for sname, cfg in settings.items():
        for n in names:
            num, dig, seg = number_level(lambda X, n=n: predict(n, X), test_X, test_y, a.numbers, cfg, a.seed)
            rows.append({"Setting": sname, "Model": MODEL_TITLES[n], "Full-number acc %": round(num, 1),
                         "Digit acc %": round(dig, 1), "Correct digit count %": round(seg, 1)})
    nd = pd.DataFrame(rows); nd.to_csv(res_dir / "number_level_results.csv", index=False)
    print("\n" + nd.pivot(index="Setting", columns="Model", values="Full-number acc %").to_string())
    piv = nd.pivot(index="Setting", columns="Model", values="Full-number acc %").loc[list(settings)]
    piv.plot(kind="bar", figsize=(10, 4)); plt.ylabel("complete-number accuracy %"); plt.xticks(rotation=30, ha="right")
    plt.tight_layout(); plt.savefig(res_dir / "robustness.png", dpi=130); plt.close()

    # ---- pipeline latency per complete number
    rng = np.random.RandomState(0)
    for n in names:
        ts = []
        for _ in range(30):
            idx = rng.randint(0, len(test_y), 6)
            img = render_number([test_X[i] / 255.0 for i in idx], rng)
            t = time.perf_counter(); s = segment_number(img); predict(n, s.digits); ts.append(time.perf_counter() - t)
        print(f"{MODEL_TITLES[n]}: full pipeline (6-digit number) median {np.median(ts) * 1000:.1f} ms")
    print(f"\nAll results saved to {res_dir}")


if __name__ == "__main__":
    main()
