"""Prepare Wheat Impurity (YOLO bbox detection) & WheatVision (deduped binary classifier).

Key hygiene rules:
- Wheat Impurity: standard 80/10/10 random split (unique 3072x2048 frames), downscaled
  to max 1280px during extraction so disk I/O & GPU training fly on RTX 3050 4 GB.
- WheatVision: groups Roboflow `.rf.<hash>` augmented copies by original filename stem
  so near-duplicates NEVER leak across train/val/test!
"""
import csv
import random
import shutil
import zipfile
from collections import Counter
from io import BytesIO
from pathlib import Path

from PIL import Image
from sklearn.model_selection import GroupShuffleSplit

REPO = Path(__file__).resolve().parents[1]
DATASETS = REPO / "datasets"
GRAIN_OUT = DATASETS / "prepared" / "grain"


def prepare_wheat_impurity(seed: int = 42):
    print("=== Preparing Wheat Impurity (YOLO detection) ===", flush=True)
    zip_path = DATASETS / "grain_wheat_impurity" / "dataset.zip"
    out_root = GRAIN_OUT / "wheat_impurity"
    if (out_root / "data.yaml").exists():
        print("Already prepared:", out_root / "data.yaml", flush=True)
        return

    with zipfile.ZipFile(zip_path) as zf:
        img_names = sorted(
            n for n in zf.namelist()
            if n.startswith("images/") and n.lower().endswith((".jpg", ".jpeg", ".png"))
        )
        lbl_set = set(zf.namelist())
        pairs = []
        for img_n in img_names:
            stem = Path(img_n).stem
            lbl_n = f"labels/{stem}.txt"
            if lbl_n in lbl_set:
                pairs.append((img_n, lbl_n, stem))

        rng = random.Random(seed)
        rng.shuffle(pairs)
        n = len(pairs)
        n_train = int(0.80 * n)
        n_val = int(0.10 * n)
        split_map = {
            "train": pairs[:n_train],
            "val": pairs[n_train:n_train + n_val],
            "test": pairs[n_train + n_val:],
        }

        for split_name, subset in split_map.items():
            img_dir = out_root / "images" / split_name
            lbl_dir = out_root / "labels" / split_name
            img_dir.mkdir(parents=True, exist_ok=True)
            lbl_dir.mkdir(parents=True, exist_ok=True)
            for img_n, lbl_n, stem in subset:
                # Downscale 3072x2048 -> max side 1280px (preserves YOLO normalized coords!)
                with zf.open(img_n) as src:
                    im = Image.open(BytesIO(src.read())).convert("RGB")
                    im.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
                    im.save(img_dir / f"{stem}.jpg", quality=92)
                with zf.open(lbl_n) as lsrc, open(lbl_dir / f"{stem}.txt", "wb") as ldst:
                    ldst.write(lsrc.read())
            print(f"  [wheat_impurity] {split_name}: {len(subset)} images", flush=True)

    yaml_text = (
        f"path: {out_root.as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"test: images/test\n"
        f"names:\n"
        f"  0: bark\n"
        f"  1: stone\n"
        f"  2: straw\n"
        f"  3: wheat husk\n"
    )
    (out_root / "data.yaml").write_text(yaml_text, encoding="utf-8")
    print(f"  Wrote {out_root / 'data.yaml'}", flush=True)


def _wv_binary_label(folder_name: str):
    low = folder_name.strip().lower()
    if low.startswith("healthy"):
        return "healthy"
    if low in {"damage", "insectdamage", "staindamage", "shriveledseed"}:
        return "damaged"
    return None


def prepare_wheatvision():
    print("\n=== Preparing WheatVision (grouped healthy vs damaged classifier) ===", flush=True)
    out_root = GRAIN_OUT / "wheatvision"
    csv_path = out_root / "split.csv"
    if csv_path.exists():
        print("Already prepared:", csv_path, flush=True)
        return

    img_out = out_root / "images"
    img_out.mkdir(parents=True, exist_ok=True)
    rows = []
    seen_groups = Counter()

    for zip_name in ["train.zip", "valid.zip", "test.zip"]:
        zp = DATASETS / "grain_wheatvision" / zip_name
        with zipfile.ZipFile(zp) as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                norm = info.filename.replace("\\", "/")
                if "/images/" not in norm or not norm.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue
                parts = norm.split("/")
                folder_cls = parts[-2]
                label = _wv_binary_label(folder_cls)
                if label is None:
                    continue
                fname = parts[-1]
                # Original photo group ID (strip Roboflow .rf.<hash> suffix!)
                group_id = fname.split(".rf.")[0]
                # Keep at most 1 copy per original photo to prevent aug bloat & leakage
                if seen_groups[(label, group_id)] >= 1:
                    continue
                seen_groups[(label, group_id)] += 1
                cls_dir = img_out / label
                cls_dir.mkdir(parents=True, exist_ok=True)
                dest = cls_dir / f"{Path(zip_name).stem}_{fname}"
                if not dest.exists():
                    with zf.open(info) as src, open(dest, "wb") as dst:
                        dst.write(src.read())
                rows.append({"path": str(dest.relative_to(REPO)), "label": label, "group": group_id})

    # Also enforce disjoint group IDs across splits via GroupShuffleSplit
    groups = [r["group"] for r in rows]
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    train_idx, temp_idx = next(gss1.split(rows, groups=groups))
    temp_rows = [rows[i] for i in temp_idx]
    temp_groups = [r["group"] for r in temp_rows]
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=42)
    val_rel, test_rel = next(gss2.split(temp_rows, groups=temp_groups))

    split_lists = {
        "train": [rows[i] for i in train_idx],
        "val": [temp_rows[i] for i in val_rel],
        "test": [temp_rows[i] for i in test_rel],
    }
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["split", "label", "path"])
        w.writeheader()
        for sp, subset in split_lists.items():
            for r in subset:
                w.writerow({"split": sp, "label": r["label"], "path": r["path"]})
    print(f"  [wheatvision] Unique original photos: {len(rows)} -> train={len(split_lists['train'])}, val={len(split_lists['val'])}, test={len(split_lists['test'])}", flush=True)
    print(f"  [wheatvision] Classes: {dict(Counter(r['label'] for r in rows))}", flush=True)


def main():
    GRAIN_OUT.mkdir(parents=True, exist_ok=True)
    prepare_wheat_impurity()
    prepare_wheatvision()
    print("\nDONE preparing grain datasets!", flush=True)


if __name__ == "__main__":
    main()
