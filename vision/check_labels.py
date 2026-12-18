"""Check the deployed detector's labels against the nutrition database.

Reads the class names stored in backend/module/best.pt without loading
PyTorch (the names are plain strings inside the checkpoint's pickle) and
the food names in backend/module/filtered_db_add_cate.xlsx, then reports

1. class names used by more than one class, and
2. how many class names the recommendation step can find, given that
   get_nutrition_info() looks a food up by exact name.

    python vision/check_labels.py
"""
from __future__ import annotations

import html
import io
import pickletools
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "backend" / "module" / "best.pt"
NUTRITION_DB = ROOT / "backend" / "module" / "filtered_db_add_cate.xlsx"
HANGUL = re.compile("[가-힣]")


def model_class_names(path: Path) -> list[str]:
    with zipfile.ZipFile(path) as z:
        pkl = next(n for n in z.namelist() if n.endswith("data.pkl"))
        data = z.read(pkl)
    strings = [arg for _, arg, _ in pickletools.genops(io.BytesIO(data)) if isinstance(arg, str)]
    return [s for s in strings if HANGUL.search(s)]


def nutrition_names(path: Path) -> set[str]:
    with zipfile.ZipFile(path) as z:
        sheet = html.unescape(z.read("xl/worksheets/sheet1.xml").decode("utf-8", "ignore"))
    return set(re.findall(r"<t[^>]*>([^<]{1,40})</t>", sheet))


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    classes = model_class_names(MODEL)
    db = nutrition_names(NUTRITION_DB)
    print(f"classes in best.pt: {len(classes)}")

    dupes = {name: [i for i, n in enumerate(classes) if n == name] for name, c in Counter(classes).items() if c > 1}
    print(f"names used by more than one class: {dupes or 'none'}")

    exact = [c for c in classes if c in db]
    variant = [c for c in classes if c not in db and any(n.startswith(c + "_") or n.startswith(c) for n in db)]
    missing = [c for c in classes if c not in db and c not in variant]
    print(f"found by exact name in the nutrition DB: {len(exact)} / {len(classes)}")
    print(f"only as a variant (e.g. 김치찌개_돼지고기): {len(variant)} {variant}")
    print(f"not in the DB at all: {len(missing)} {missing}")


if __name__ == "__main__":
    main()
