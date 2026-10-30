"""Arrange raw Kaggle downloads into data/<name>/{train,val,test}/<class>/.

  python scripts/prepare_data.py --kind brain  --src raw/brain  --dst data/brain
  python scripts/prepare_data.py --kind breast --src raw/breast --dst data/breast

brain : --src contains Training/ and Testing/ (Brain Tumor MRI Dataset)
breast: --src contains benign/ malignant/ normal/ (BUSI; mask files are skipped)
"""
import argparse
import random
import shutil
from pathlib import Path

EXTS = {".jpg", ".jpeg", ".png"}
random.seed(42)


def images(folder: Path):
    return sorted(p for p in folder.iterdir()
                  if p.suffix.lower() in EXTS and "_mask" not in p.stem)


def copy(files, dst: Path):
    dst.mkdir(parents=True, exist_ok=True)
    for f in files:
        shutil.copy2(f, dst / f.name)


def split(files, fractions):
    files = list(files)
    random.shuffle(files)
    out, i = [], 0
    for fr in fractions[:-1]:
        n = round(len(files) * fr)
        out.append(files[i:i + n]); i += n
    out.append(files[i:])
    return out


def main(kind, src, dst):
    src, dst = Path(src), Path(dst)
    if kind == "brain":
        train_root, test_root = src / "Training", src / "Testing"
        assert train_root.is_dir() and test_root.is_dir(), "Expected Training/ and Testing/ in --src"
        for cls_dir in sorted(p for p in train_root.iterdir() if p.is_dir()):
            tr, va = split(images(cls_dir), [0.85, 0.15])
            copy(tr, dst / "train" / cls_dir.name)
            copy(va, dst / "val" / cls_dir.name)
            copy(images(test_root / cls_dir.name), dst / "test" / cls_dir.name)
    else:
        classes = [p for p in sorted(src.iterdir()) if p.is_dir()]
        assert classes, "Expected class folders (benign/malignant/normal) in --src"
        for cls_dir in classes:
            tr, va, te = split(images(cls_dir), [0.70, 0.15, 0.15])
            for name, files in (("train", tr), ("val", va), ("test", te)):
                copy(files, dst / name / cls_dir.name)
    for s in ("train", "val", "test"):
        print(s, {d.name: len(list(d.iterdir())) for d in sorted((dst / s).iterdir())})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["brain", "breast"], required=True)
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    a = ap.parse_args()
    main(a.kind, a.src, a.dst)