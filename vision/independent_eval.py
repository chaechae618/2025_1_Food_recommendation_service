"""Evaluate the deployed detector on photos it was not trained on.

holdout_eval.py needs the exact labelled archive the model was trained on,
which lives on the team's Google Drive. This script uses what exists on the
project machine instead:

* the deployed checkpoint, backend/module/best.pt (98 classes);
* two photo sets the team collected and box-labelled in March 2025 for an
  earlier model (`train/train`, 31 folders with English names, and
  `train 0~50`, 50 folders with Korean names). They are separate photos from
  the 98-class archive the final model was trained on;
* the 98-class archive itself (`archive (30)` folder and zip), used for two
  things: an overlap check, and a comparison set of labelled archive images
  from the pool the model was trained on.

Three questions:

1. Independent photos of the 98 known dishes: does the top detection name
   the right dish? This is exactly what the app does (backend/module/model.py
   takes boxes[0] at the default confidence 0.25). Box mAP50 is also reported,
   with each image's boxes relabelled to its folder's dish.
2. The same measures on labelled archive images (the training pool), to show
   how far the notebook's training-set score sits from (1).
3. Independent photos of dishes that are NOT among the 98 classes
   (bibimbap, gimbap, bulgogi, ...): how often does the app still answer
   with some dish name?

Images whose label file holds more than one class id (several dishes in one
photo) are left out, so each image has one correct dish. Any independent
photo that is byte-identical (CRC32 and size) to an archive image, or a near
duplicate by 64-bit difference hash (Hamming distance <= 4), is dropped.

    pip install ultralytics
    python vision/independent_eval.py --data "/path/to/프로젝트8팀" --out runs/independent
"""
from __future__ import annotations

import argparse
import random
import re
import shutil
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from zlib import crc32

ROOT = Path(__file__).resolve().parents[1]

# Folder name -> accepted model class ids. Korean folders match the model's
# class names exactly unless marked; 닭볶음탕 (35) and 닭도리탕 (68) are two
# names for the same dish, so either id counts as correct for it.
SAME_DISH = {35: {35, 68}, 68: {35, 68}}
ENGLISH = {
    "BlackNoodles": 4, "Braised Hairtail": 6, "Braised Short Ribs": 12,
    "ColdNoodles": 16, "DicedRadishKimchi": 61, "GinsengChickenSoup": 26,
    "Jjambbong": 76, "Kimchi": 14, "KoreanBloodSausage": 91, "Pajeon": 52,
    "SoftTofuStew": 62, "SoySauceMarinatedCrab": 63, "SoybeanPasteStew": 67,
    "SpicyBraisedChicken": 68, "SpicyStir-friedPork": 77, "WhiteKimchi": 95,
}
# Same dish under a longer or regional name.
KOREAN_ALIAS = {"물냉면": "냉면", "양념갈치조림": "갈치조림", "할미추어탕": "추어탕"}
# Folders left out of both groups: the dish is ambiguous against the 98
# classes (boiled pork slices could be 편육 or 수육 쌈).
AMBIGUOUS = {"BoiledPorkSlices"}


def model_names(weights: Path) -> list[str]:
    sys.path.insert(0, str(ROOT / "vision"))
    from check_labels import model_class_names
    return model_class_names(weights)


def deepest(folder: Path) -> Path:
    while True:
        subs = [p for p in folder.iterdir() if p.is_dir() and not p.name.startswith(".")]
        if len(subs) != 1:
            return folder
        folder = subs[0]


def label_ids(txt: Path) -> set[str]:
    if not txt.exists():
        return set()
    lines = txt.read_text(encoding="utf-8", errors="ignore").splitlines()
    return {line.split()[0] for line in lines if line.strip()}


def dhash(path: Path) -> int | None:
    from PIL import Image
    try:
        with Image.open(path) as im:
            im.draft("L", (64, 64))
            im = im.convert("L").resize((9, 8))
            px = list(im.getdata())
    except Exception:
        return None
    bits = 0
    for row in range(8):
        for col in range(8):
            bits = (bits << 1) | (px[row * 9 + col] > px[row * 9 + col + 1])
    return bits


def independent_images(data: Path, names: list[str]):
    """Yield (path, folder, accepted ids or None for unknown dish)."""
    index = {n: i for i, n in enumerate(names)}
    for folder in sorted((data / "train" / "train").iterdir()):
        if not folder.is_dir() or folder.name in AMBIGUOUS:
            continue
        cid = ENGLISH.get(folder.name)
        accepted = SAME_DISH.get(cid, {cid}) if cid is not None else None
        for img in sorted(folder.glob("*.jpg")):
            yield img, f"train/{folder.name}", accepted
    for folder in sorted((data / "train 0~50").iterdir()):
        if not folder.is_dir():
            continue
        dish = re.sub(r"^\d+\.\s*", "", folder.name).strip()
        dish = KOREAN_ALIAS.get(dish, dish)
        cid = index.get(dish)
        accepted = SAME_DISH.get(cid, {cid}) if cid is not None else None
        for img in sorted(folder.glob("*.jpg")):
            yield img, f"train 0~50/{folder.name}", accepted


def archive_fingerprints(data: Path):
    crcs = set()
    for zname in ("archive (29).zip", "archive (30).zip"):
        zpath = data / zname
        if zpath.exists():
            with zipfile.ZipFile(zpath) as z:
                crcs |= {(i.CRC, i.file_size) for i in z.infolist() if i.filename.lower().endswith(".jpg")}
    hashes = []
    folder = data / "archive (30)"
    if folder.exists():
        for img in folder.rglob("*.jpg"):
            h = dhash(img)
            if h is not None:
                hashes.append(h)
    return crcs, hashes


def predict_top(model, paths: list[Path], conf: float):
    out = {}
    for i in range(0, len(paths), 32):
        batch = paths[i:i + 32]
        for path, res in zip(batch, model.predict([str(p) for p in batch], conf=conf, verbose=False)):
            boxes = res.boxes
            out[path] = (int(boxes.cls[0]), float(boxes.conf[0])) if len(boxes) else (None, 0.0)
    return out


def box_map50(model, items: list[tuple[Path, int, Path]], names: list[str], work: Path) -> float:
    """items: (image, class id to write, source label file)."""
    shutil.rmtree(work, ignore_errors=True)
    (work / "images" / "val").mkdir(parents=True)
    (work / "labels" / "val").mkdir(parents=True)
    for k, (img, cid, txt) in enumerate(items):
        shutil.copy(img, work / "images" / "val" / f"{k:05d}.jpg")
        rows = [line.split() for line in txt.read_text(encoding="utf-8", errors="ignore").splitlines() if line.strip()]
        (work / "labels" / "val" / f"{k:05d}.txt").write_text(
            "\n".join(" ".join([str(cid)] + r[1:5]) for r in rows) + "\n", encoding="utf-8")
    yaml = work / "data.yaml"
    yaml.write_text("path: " + work.resolve().as_posix() + "\ntrain: images/val\nval: images/val\nnames:\n"
                    + "\n".join(f"  {i}: '{n}'" for i, n in enumerate(names)) + "\n", encoding="utf-8")
    metrics = model.val(data=str(yaml), split="val", batch=16, conf=0.001, iou=0.6, plots=False, verbose=False,
                        project=str(work), name="val", exist_ok=True)
    return float(metrics.box.map50)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path, help="folder holding train/, 'train 0~50'/ and the archive")
    ap.add_argument("--weights", default=ROOT / "backend" / "module" / "best.pt", type=Path)
    ap.add_argument("--out", default=Path("runs/independent"), type=Path)
    ap.add_argument("--seen-per-class", type=int, default=20)
    ap.add_argument("--conf", type=float, default=0.25, help="the app's confidence threshold (ultralytics default)")
    args = ap.parse_args()

    from ultralytics import YOLO
    names = model_names(args.weights)
    model = YOLO(str(args.weights))
    rng = random.Random(0)
    report = []

    def say(line: str = "") -> None:
        print(line, flush=True)
        report.append(line)

    # independent photos, filtered for single-dish labels and archive overlap
    crcs, hashes = archive_fingerprints(args.data)
    known, unknown, dropped = [], [], Counter()
    seen_crc = set()
    for img, folder, accepted in independent_images(args.data, names):
        txt = img.with_suffix(".txt")
        if len(label_ids(txt)) > 1:
            dropped["several dishes in one photo"] += 1
            continue
        raw = img.read_bytes()
        key = (crc32(raw), len(raw))
        if key in seen_crc:
            dropped["duplicate inside the independent sets"] += 1
            continue
        seen_crc.add(key)
        if key in crcs:
            dropped["byte-identical to an archive image"] += 1
            continue
        h = dhash(img)
        if h is not None and any(bin(h ^ a).count("1") <= 4 for a in hashes):
            dropped["near-duplicate of an archive image"] += 1
            continue
        (known if accepted else unknown).append((img, folder, accepted, txt))

    say("Deployed detector on photos it was not trained on")
    say(f"weights: {args.weights.name}, {len(names)} classes, app threshold conf={args.conf}")
    say(f"archive images fingerprinted: {len(crcs)} by CRC32, {len(hashes)} by dHash")
    say("independent photos left out: " + (", ".join(f"{k} {v}" for k, v in dropped.items()) or "none"))
    say()

    # 1. known dishes
    top = predict_top(model, [k[0] for k in known], args.conf)
    by_dish = defaultdict(lambda: [0, 0])
    correct = none = 0
    confusions = Counter()
    for img, folder, accepted, _ in known:
        cid, _ = top[img]
        dish = names[min(accepted)]
        by_dish[dish][1] += 1
        if cid is None:
            none += 1
        elif cid in accepted:
            correct += 1
            by_dish[dish][0] += 1
        else:
            confusions[(dish, names[cid])] += 1
    n = len(known)
    say(f"1. Independent photos of known dishes: {n} images, {len(by_dish)} of the 98 dishes")
    say(f"   top-1 correct (what the app shows): {correct}/{n} = {correct / n:.1%}")
    say(f"   no detection at conf {args.conf}: {none}/{n} = {none / n:.1%}")
    say(f"   wrong dish: {n - correct - none}/{n} = {(n - correct - none) / n:.1%}")
    items = [(img, min(acc), txt) for img, _, acc, txt in known if txt.exists() and label_ids(txt)]
    m_ind = box_map50(model, items, names, args.out / "independent")
    say(f"   box mAP50 on the {len(items)} images with boxes: {m_ind:.3f}")
    say("   per dish (correct/images):")
    for dish, (c, t) in sorted(by_dish.items(), key=lambda kv: kv[1][0] / kv[1][1]):
        say(f"     {dish}: {c}/{t}")
    say("   most frequent mistakes (true -> predicted):")
    for (t, p), k in confusions.most_common(8):
        say(f"     {t} -> {p}: {k}")
    say()

    # 2. labelled archive images (training pool)
    seen = []
    eng = sorted(p for p in (args.data / "archive (30)").iterdir() if p.is_dir())
    for cid, folder in enumerate(eng):
        pairs = [p for p in sorted(deepest(folder).glob("*.jpg")) if label_ids(p.with_suffix(".txt")) == {str(cid)}]
        rng.shuffle(pairs)
        seen += [(p, cid, p.with_suffix(".txt")) for p in pairs[:args.seen_per_class]]
    top_seen = predict_top(model, [s[0] for s in seen], args.conf)
    c_seen = sum(top_seen[p][0] is not None and top_seen[p][0] in SAME_DISH.get(cid, {cid}) for p, cid, _ in seen)
    m_seen = box_map50(model, seen, names, args.out / "seen")
    say(f"2. Labelled archive images (the training pool): {len(seen)} images, up to {args.seen_per_class} per class")
    say(f"   top-1 correct: {c_seen}/{len(seen)} = {c_seen / len(seen):.1%}")
    say(f"   box mAP50: {m_seen:.3f}  (the notebook reported 0.993 on its training images)")
    say()

    # 3. dishes outside the 98 classes
    top_unk = predict_top(model, [u[0] for u in unknown], args.conf)
    answered = Counter()
    per_folder = defaultdict(lambda: [0, 0])
    for img, folder, _, _ in unknown:
        cid, _ = top_unk[img]
        dish = re.sub(r"^\d+\.\s*", "", folder.split("/", 1)[1])
        per_folder[dish][1] += 1
        if cid is not None:
            per_folder[dish][0] += 1
            answered[(dish, names[cid])] += 1
    k = sum(v[0] for v in per_folder.values())
    say(f"3. Independent photos of dishes outside the 98 classes: {len(unknown)} images, {len(per_folder)} dishes")
    say(f"   the app still names a dish: {k}/{len(unknown)} = {k / max(len(unknown), 1):.1%}")
    say("   examples (photo of -> app answers):")
    for (d, p), c in answered.most_common(8):
        say(f"     {d} -> {p}: {c}")

    out = ROOT / "vision" / "independent_eval_result.txt"
    out.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
