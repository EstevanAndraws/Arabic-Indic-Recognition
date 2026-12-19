"""Train the Custom CNN or ResNet18.   python src/train.py --root <ROOT> --model cnn|resnet18 [--epochs N]
Mirror of notebook section 5."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import build_datasets
from models import MODEL_FILES, build_model, predict_probs, save_checkpoint
import argparse, copy, json, math, os, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F



def augment(x, rot=12.0, scale=0.15, shear=0.15, shift=0.12):
    """GPU batch augmentation for (B,1,28,28) in [0,1]: affine + stroke thickness + blur + gamma + noise."""
    B, dev = x.size(0), x.device
    r = lambda: torch.rand(B, device=dev) * 2 - 1
    a, sc, sh = r() * math.radians(rot), 1 + r() * scale, r() * shear
    tx, ty = r() * shift, r() * shift
    c, s = torch.cos(a), torch.sin(a)
    theta = torch.stack([c / sc, (c * sh - s) / sc, tx, s / sc, (s * sh + c) / sc, ty], 1).view(B, 2, 3)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

    p = torch.rand(B, 1, 1, 1, device=dev)                       # thicker / thinner strokes
    dil, ero = F.max_pool2d(x, 3, 1, 1), -F.max_pool2d(-x, 3, 1, 1)
    x = torch.where(p < 0.15, dil, torch.where(p > 0.85, ero, x))
    x = torch.where(torch.rand(B, 1, 1, 1, device=dev) < 0.15, F.avg_pool2d(x, 3, 1, 1), x)   # blur
    g = torch.exp((torch.rand(B, 1, 1, 1, device=dev) * 2 - 1) * 0.35)                          # gamma
    x = x.clamp(0, 1) ** g
    amp = torch.rand(B, 1, 1, 1, device=dev) * 0.5 + 0.5                                         # faint ink
    x = x * torch.where(torch.rand(B, 1, 1, 1, device=dev) < 0.3, amp, torch.ones_like(amp))
    x = x + torch.randn_like(x) * 0.04 * (torch.rand(B, 1, 1, 1, device=dev) < 0.3)             # noise
    return x.clamp(0, 1)


@torch.no_grad()
def evaluate(model, X, y, device):
    p = predict_probs(model, X, device)
    yt = torch.as_tensor(y)
    pt = torch.as_tensor(p)
    loss = F.nll_loss(torch.log(pt.clamp_min(1e-9)), yt).item()
    acc = (pt.argmax(1) == yt).float().mean().item() * 100
    return loss, acc


def train_main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/content/Arabic_Indic_Recognition")
    ap.add_argument("--model", choices=["cnn", "resnet18"], required=True)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--own_repeat", type=int, default=6, help="oversampling factor of our own digits")
    ap.add_argument("--resnet_size", type=int, default=96)
    ap.add_argument("--freeze_epochs", type=int, default=1, help="ResNet: epochs with frozen backbone")
    ap.add_argument("--no_pretrained", action="store_true")
    ap.add_argument("--no_cache", action="store_true")
    ap.add_argument("--no_renorm_madbase", action="store_true")
    a = ap.parse_args(argv)

    cpu = not torch.cuda.is_available()
    epochs = a.epochs or ((6 if cpu else 40) if a.model == "cnn" else (3 if cpu else 15))
    if cpu:
        print("[warning] No GPU found -> training on CPU with fewer epochs. "
              "Colab: Runtime > Change runtime type > T4 GPU (much faster).")
        if a.model == "resnet18" and a.resnet_size == 96:
            a.resnet_size = 64
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = Path(a.root)
    (root / "weights").mkdir(exist_ok=True, parents=True)
    (root / "results").mkdir(exist_ok=True, parents=True)

    D = build_datasets(root, a.seed, a.own_repeat, not a.no_cache, not a.no_renorm_madbase)
    Xtr, ytr = D["train"]; Xva, yva = D["val"]
    print(f"train={len(ytr)}  val={len(yva)}  own split: {D['own_split_mode']}  device={device}")

    Xt = torch.from_numpy(Xtr).unsqueeze(1).to(device)          # uint8 on GPU
    yt = torch.from_numpy(ytr).to(device)

    model = build_model(a.model, input_size=a.resnet_size, pretrained=not a.no_pretrained).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    steps = epochs * math.ceil(len(yt) / a.batch)
    if a.model == "cnn":
        lr = a.lr or 3e-3
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.2)
    else:
        lr = a.lr or 1e-3
        opt = torch.optim.AdamW([{"params": model.backbone_params(), "lr": lr / 3},
                                 {"params": model.head_params(), "lr": lr}], weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[lr / 3, lr], total_steps=steps, pct_start=0.2)
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    hist = {k: [] for k in ["train_loss", "train_acc", "val_loss", "val_acc", "epoch_time"]}
    best, best_state, t_start = (-1.0, 1e9), None, time.time()

    for ep in range(epochs):
        if a.model == "resnet18":
            model.freeze_backbone(ep < a.freeze_epochs)
        model.train(); t0 = time.time()
        perm = torch.randperm(len(yt), device=device)
        tl, tc, tn = 0.0, 0, 0
        for i in range(0, len(perm), a.batch):
            idx = perm[i:i + a.batch]
            if len(idx) < 2:
                continue
            xb = augment(Xt[idx].float() / 255.0); yb = yt[idx]
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                out = model(xb); loss = crit(out, yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tl += loss.item() * len(idx); tc += (out.argmax(1) == yb).sum().item(); tn += len(idx)
        vl, va = evaluate(model, Xva, yva, device)
        hist["train_loss"].append(tl / tn); hist["train_acc"].append(100 * tc / tn)
        hist["val_loss"].append(vl); hist["val_acc"].append(va); hist["epoch_time"].append(time.time() - t0)
        print(f"[{a.model}] epoch {ep + 1:02d}/{epochs}  train loss {tl / tn:.4f} acc {100 * tc / tn:.2f}%  |  "
              f"val loss {vl:.4f} acc {va:.2f}%  |  {time.time() - t0:.1f}s")
        if (va, -vl) > (best[0], -best[1]):
            best = (va, vl); best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})

    train_time = time.time() - t_start
    model.load_state_dict(best_state)
    path = root / "weights" / MODEL_FILES[a.model]
    meta = {"epochs": epochs, "train_time_sec": float(train_time), "params": int(n_params),
            "best_val_acc": float(best[0]), "best_val_loss": float(best[1]), "input_size": a.resnet_size,
            "history": {k: [float(v) for v in vs] for k, vs in hist.items()},
            "own_split_mode": D["own_split_mode"], "seed": a.seed}
    save_checkpoint(model, a.model, path, meta)
    (root / "results" / f"{a.model}_history.json").write_text(json.dumps(meta, indent=2))
    print(f"\nSaved {path}  ({path.stat().st_size / 1e6:.2f} MB)  train time {train_time / 60:.1f} min  "
          f"best val acc {best[0]:.2f}%")


if __name__ == "__main__":
    train_main()
