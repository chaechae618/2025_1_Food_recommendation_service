"""Re-split the labelled food images and evaluate on images the model never saw.

The training notebook wrote `val: images/train`, so every validation score it
printed (mAP50 0.993 at the selected epoch) was measured on training images.
This script builds a per-class split of the ~10,000 labelled images
(train 70 %, val 15 %, test 15 %), retrains from the pretrained YOLOv8s,
selects the checkpoint on val and reports mAP and per-class AP on test.

It expects the labelled dataset as the notebook used it: one folder per
class, each with image.jpg + image.txt (YOLO format) pairs.

    pip install ultralytics
    python vision/holdout_eval.py --src /path/to/classes --out runs/holdout
    python vision/holdout_eval.py --src /path/to/classes --out runs/holdout --weights backend/module/best.pt --skip-train

Not run in this repository: the images and training runs live on the team's
Google Drive. --skip-train still gives a leakage warning, because the
deployed best.pt was trained on every labelled image.
"""
from __future__ import annotations

import argparse
import csv
import random
import shutil
from pathlib import Path


def deepest(folder: Path) -> Path:
    while True:
        subs = [p for p in folder.iterdir() if p.is_dir() and not p.name.startswith(".")]
        if len(subs) != 1:
            return folder
        folder = subs[0]


def build_split(src: Path, out: Path, seed: int = 0) -> tuple[Path, list[str]]:
    rng = random.Random(seed)
    classes = sorted(p.name for p in src.iterdir() if p.is_dir())
    for split in ("train", "val", "test"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    for cls in classes:
        folder = deepest(src / cls)
        pairs = sorted(p for p in folder.glob("*.jpg") if p.with_suffix(".txt").exists())
        rng.shuffle(pairs)
        n = len(pairs)
        n_val = n_test = max(1, round(n * 0.15))
        parts = {"test": pairs[:n_test], "val": pairs[n_test:n_test + n_val], "train": pairs[n_test + n_val:]}
        for split, items in parts.items():
            for img in items:
                stem = f"{cls}_{img.stem}".replace(" ", "_")
                shutil.copy(img, out / "images" / split / f"{stem}.jpg")
                shutil.copy(img.with_suffix(".txt"), out / "labels" / split / f"{stem}.txt")
    yaml = out / "dataset.yaml"
    names = "\n".join(f"  {i}: {json_str(c)}" for i, c in enumerate(classes))
    yaml.write_text(f"path: {out.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n{names}\n", encoding="utf-8")
    return yaml, classes


def json_str(s: str) -> str:
    return '"' + s.replace('"', '\\"') + '"'


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("runs/holdout"))
    ap.add_argument("--weights", default="yolov8s.pt")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--skip-train", action="store_true")
    args = ap.parse_args()

    from ultralytics import YOLO

    yaml, classes = build_split(args.src, args.out / "data")
    model = YOLO(args.weights)
    if args.skip_train:
        print("warning: evaluating given weights; if they were trained on all labelled images, test is not held out")
    else:
        model.train(data=str(yaml), epochs=args.epochs, imgsz=640, batch=32, patience=30,
                    project=str(args.out), name="train", exist_ok=True)
        model = YOLO(str(args.out / "train" / "weights" / "best.pt"))  # selected on val, not train

    metrics = model.val(data=str(yaml), split="test", project=str(args.out), name="test", exist_ok=True)
    print(f"test mAP50 {metrics.box.map50:.3f}  mAP50-95 {metrics.box.map:.3f}")
    with open(args.out / "per_class_ap50.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["class", "ap50"])
        for i, ap50 in zip(metrics.box.ap_class_index, metrics.box.ap50):
            w.writerow([classes[int(i)], f"{ap50:.4f}"])


if __name__ == "__main__":
    main()
