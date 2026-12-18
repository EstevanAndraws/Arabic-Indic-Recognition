"""Dataset loading: MADBase + our own collected digits, all passed through the SAME preprocessing."""
from __future__ import annotations
import re
from pathlib import Path

import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from tqdm.auto import tqdm

from preprocess import normalize_digit, IMG

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
_GROUP_RE = re.compile(r"^digit_\d+_([0-9a-fA-F]{6,})_\d+")
CACHE_VERSION = "v2"


def _list(d: Path):
    return sorted(p for p in d.iterdir() if p.suffix.lower() in IMG_EXT) if d.exists() else []


def _u8(a):
    return (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)


def load_madbase(mad_dir: Path, renorm: bool = True):
    """mad_dir/{train,test}/{0..9}/*.png (white digit on black, 28x28)."""
    out = {}
    for split in ("train", "test"):
        X, y = [], []
        for d in range(10):
            files = _list(mad_dir / split / str(d))
            for p in tqdm(files, desc=f"MADBase {split} {d}", leave=False):
                g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                if g is None:
                    continue
                if g.shape != (IMG, IMG):
                    g = cv2.resize(g, (IMG, IMG), interpolation=cv2.INTER_AREA)
                n = normalize_digit(g, flatten=False) if renorm else None
                if n is None:
                    n = g.astype(np.float32) / 255.0
                X.append(_u8(n)); y.append(d)
        out[split] = (np.stack(X), np.array(y, np.int64))
    return out


def load_own(own_dir: Path):
    """own_dir/{0..9}/*.png|jpg  (your own cropped digits, any background)."""
    X, y, groups, bad = [], [], [], 0
    for d in range(10):
        for p in _list(own_dir / str(d)):
            g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            n = normalize_digit(g, flatten=True) if g is not None else None
            if n is None:
                bad += 1
                continue
            m = _GROUP_RE.match(p.name)
            X.append(_u8(n)); y.append(d); groups.append(m.group(1) if m else "base")
    if bad:
        print(f"[data] {bad} own images could not be processed and were skipped")
    return np.stack(X), np.array(y, np.int64), np.array(groups)


def split_own(y, groups, seed=42):
    """Writer/session-independent test set when >=3 groups exist (digit_<d>_<sessionid>_NN.png),
    otherwise a random stratified split."""
    idx = np.arange(len(y))
    uniq = sorted(set(groups.tolist()))
    if len(uniq) >= 3:
        test_g = uniq[-1]
        test = idx[groups == test_g]
        rest = idx[groups != test_g]
        mode = f"group-held-out ('{test_g}')"
    else:
        rest, test = train_test_split(idx, test_size=0.2, stratify=y, random_state=seed)
        mode = "random stratified"
    train, val = train_test_split(rest, test_size=0.25, stratify=y[rest], random_state=seed)
    return train, val, test, mode


def build_datasets(root: Path, seed: int = 42, own_repeat: int = 6, use_cache: bool = True,
                   renorm_madbase: bool = True):
    root = Path(root)
    mad_dir = root / "data" / "external" / "MADBase"
    own_dir = root / "data" / "own" / "digits_own"
    cache = root / "data" / f"cache_{CACHE_VERSION}_{int(renorm_madbase)}.npz"

    if use_cache and cache.exists():
        z = np.load(cache, allow_pickle=False)
        mad = {"train": (z["mad_tr_x"], z["mad_tr_y"]), "test": (z["mad_te_x"], z["mad_te_y"])}
        ox, oy, og = z["own_x"], z["own_y"], z["own_g"]
    else:
        mad = load_madbase(mad_dir, renorm_madbase)
        ox, oy, og = load_own(own_dir) if own_dir.exists() else (
            np.zeros((0, IMG, IMG), np.uint8), np.zeros((0,), np.int64), np.array([]))
        np.savez_compressed(cache, mad_tr_x=mad["train"][0], mad_tr_y=mad["train"][1],
                            mad_te_x=mad["test"][0], mad_te_y=mad["test"][1],
                            own_x=ox, own_y=oy, own_g=og)

    mx, my = mad["train"]
    tr_i, va_i = train_test_split(np.arange(len(my)), test_size=0.1, stratify=my, random_state=seed)
    D = {
        "mad_train": (mx[tr_i], my[tr_i]), "mad_val": (mx[va_i], my[va_i]),
        "mad_test": mad["test"],
    }
    if len(oy):
        o_tr, o_va, o_te, mode = split_own(oy, og, seed)
        D["own_train"], D["own_val"], D["own_test"] = (ox[o_tr], oy[o_tr]), (ox[o_va], oy[o_va]), (ox[o_te], oy[o_te])
        D["own_all"] = (ox, oy)
        D["own_split_mode"] = mode
        Xtr = np.concatenate([D["mad_train"][0]] + [D["own_train"][0]] * own_repeat)
        ytr = np.concatenate([D["mad_train"][1]] + [D["own_train"][1]] * own_repeat)
        Xva = np.concatenate([D["mad_val"][0], D["own_val"][0]])
        yva = np.concatenate([D["mad_val"][1], D["own_val"][1]])
    else:
        Xtr, ytr = D["mad_train"]; Xva, yva = D["mad_val"]
        D["own_split_mode"] = "none"
    D["train"], D["val"] = (Xtr, ytr), (Xva, yva)
    return D
