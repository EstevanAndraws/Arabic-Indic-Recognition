"""Download MADBase (HuggingFace) and unpack digits_own.zip into <ROOT>/data/...
   python src/setup_data.py --root <ROOT> --own_zip path/to/digits_own.zip
Mirror of notebook section 8."""
import argparse
import os, sys
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import _list
from tqdm.auto import tqdm

def default_root():
    if Path("/content").exists():
        return "/content/Arabic_Indic_Recognition"
    if Path("/kaggle/working").exists():
        return "/kaggle/working/Arabic_Indic_Recognition"
    return str(Path.cwd() / "Arabic_Indic_Recognition")


def _find_digit_root(base: Path):
    """folder that directly contains the sub-folders 0..9"""
    for p in [base] + [q for q in base.rglob("*") if q.is_dir()]:
        if all((p / str(d)).is_dir() for d in range(10)):
            return p
    return None


def setup_data(root, own_zip=None, own_dir=None):
    import shutil, subprocess, zipfile, glob
    root = Path(root)
    mad = root / "data" / "external" / "MADBase"
    own = root / "data" / "own"
    own.mkdir(parents=True, exist_ok=True)

    # ---- MADBase
    if len(_list(mad / "train" / "9")) == 0:
        try:
            from datasets import load_dataset
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "datasets"])
            from datasets import load_dataset
        print("[setup] downloading MADBase from HuggingFace ...")
        ds = load_dataset("MagedSaeed/MADBase")
        for split in ("train", "test"):
            for d in range(10):
                (mad / split / str(d)).mkdir(parents=True, exist_ok=True)
            for i, s in enumerate(tqdm(ds[split], desc=f"MADBase {split}")):
                s["image"].convert("L").save(mad / split / str(s["label"]) / f"{split}_{i:06d}.png")
    else:
        print("[setup] MADBase already there")

    # ---- own digits
    target = own / "digits_own"
    if not (target / "0").is_dir():
        src = None
        if own_dir and Path(own_dir).exists():
            src = _find_digit_root(Path(own_dir))
        if src is None:
            here = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
            cands = [own_zip, here / "digits_own.zip", Path.cwd() / "digits_own.zip",
                     Path("/content/digits_own.zip"), own / "digits_own.zip"]
            cands += [Path(p) for p in glob.glob("/kaggle/input/**/digits_own*.zip", recursive=True)]
            cands += [Path(p) for p in glob.glob("/content/**/digits_own*.zip", recursive=True)]
            zp = next((Path(c) for c in cands if c and Path(c).exists()), None)
            if zp is None:
                raise FileNotFoundError("digits_own.zip not found. Put it next to this file, or pass --own_zip PATH")
            tmp = root / "data" / "_own_tmp"
            shutil.rmtree(tmp, ignore_errors=True)
            with zipfile.ZipFile(zp) as z:
                z.extractall(tmp)
            src = _find_digit_root(tmp)
            if src is None:
                raise RuntimeError("digits_own.zip does not contain folders 0..9")
        shutil.rmtree(target, ignore_errors=True)
        shutil.copytree(src, target)
        shutil.rmtree(root / "data" / "_own_tmp", ignore_errors=True)
    n_own = sum(len(_list(target / str(d))) for d in range(10))
    print(f"[setup] own digits: {n_own} images in {target}")
    return root


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=default_root())
    ap.add_argument("--own_zip", default=None)
    ap.add_argument("--own_dir", default=None)
    a = ap.parse_args()
    setup_data(a.root, a.own_zip, a.own_dir)
